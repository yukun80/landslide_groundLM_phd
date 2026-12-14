import base64
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from backend.core.raster_engine import observed, optical, png
from backend.schemas import Prompt, SampleRecord
from backend.settings import WORK, digest


class Segmentation:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.recent = OrderedDict()
        self.model = None
        self.device = "cpu"

    def release(self) -> None:
        with self.lock:
            self.recent.clear()
            self.model = None
            if self.device == "cuda":
                import torch

                torch.cuda.empty_cache()

    def encode(self, sample: SampleRecord, *, persist: bool = True) -> dict:
        with self.lock:
            start = time.perf_counter()
            path = Path(os.getenv("SAM2_CHECKPOINT", ""))
            if not path.is_file():
                raise ValueError("请配置 SAM2_CHECKPOINT，可继续使用手工绘制")
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            config = os.getenv("SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_b+.yaml")
            if self.model is None:
                self.device = (
                    "cuda"
                    if os.getenv("SAM2_DEVICE") != "cpu" and torch.cuda.is_available()
                    else "cpu"
                )
                if self.device == "cuda" and torch.cuda.mem_get_info()[0] < 3 * 1024**3:
                    raise ValueError(
                        "空闲显存不足 3 GiB，请先停止其他本地模型或使用 CPU"
                    )
                self.model = build_sam2(
                    config, str(path), device=self.device, mode="eval"
                )
            key = digest(
                f"{sample.optical_sha256}:{path}:{path.stat().st_mtime_ns}:{config}:{self.device}"
            )
            file = WORK / "cache" / f"sam-{key}.pt"
            predictor = self.recent.pop(key, None)
            with torch.inference_mode():
                if predictor is not None:
                    source = "memory"
                else:
                    while len(self.recent) >= 2:
                        self.recent.popitem(last=False)
                    predictor = SAM2ImagePredictor(self.model)
                    if file.exists():
                        predictor._features = torch.load(
                            file, map_location=self.device, weights_only=True
                        )
                        predictor._orig_hw = [(sample.height, sample.width)]
                        predictor._is_image_set = True
                        source = "disk"
                    else:
                        predictor.set_image(optical(sample))
                        if persist:
                            temp = file.with_suffix(".tmp")
                            torch.save(predictor._features, temp)
                            temp.replace(file)
                        source = "new"
                self.recent[key] = predictor
                if self.device == "cuda":
                    torch.cuda.synchronize()
            return {
                "cache": source,
                "device": self.device,
                "encode_ms": round(1000 * (time.perf_counter() - start), 2),
            }

    def predict(
        self,
        sample: SampleRecord,
        prompt: Prompt,
        *,
        for_refinement: bool = False,
        prior: np.ndarray | None = None,
    ) -> dict:
        if not prompt.points and not prompt.box:
            raise ValueError("请先点选或框选")
        if any(
            label not in (0, 1)
            or not (0 <= x < sample.width and 0 <= y < sample.height)
            for x, y, label in prompt.points
        ):
            raise ValueError("点超出影像或类型错误")
        if prompt.box:
            x, y, u, v = prompt.box
            if not (0 <= x < u <= sample.width and 0 <= y < v <= sample.height):
                raise ValueError("框选范围无效")
        with self.lock:
            meta = (
                self.encode(sample, persist=False)
                if for_refinement
                else self.encode(sample)
            )
            import torch

            start = time.perf_counter()
            predictor = next(reversed(self.recent.values()))
            points = np.array(prompt.points, np.float32)
            with torch.inference_mode():
                masks, scores, _ = predictor.predict(
                    point_coords=points[:, :2] if points.size else None,
                    point_labels=points[:, 2].astype(int) if points.size else None,
                    box=np.asarray(prompt.box) if prompt.box else None,
                    mask_input=prior,
                    multimask_output=True,
                )
            if for_refinement:
                return {"masks": (masks > 0), "scores": scores}
            i = int(scores.argmax())
            duration = round(1000 * (time.perf_counter() - start), 2)
            binary = ((masks[i] > 0) & observed(sample)).astype(np.uint8) * 255
            contours = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            return dict(
                meta,
                predict_ms=duration,
                score=float(np.clip(scores[i], 0, 1)),
                polygons=[c[:, 0, :].tolist() for c in contours],
                mask=base64.b64encode(png(binary)).decode(),
            )


sam = Segmentation()
