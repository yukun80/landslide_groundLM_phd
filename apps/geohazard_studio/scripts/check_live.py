"""只对首轮 12 例执行固定中心点的在线连通性检查。"""

import base64
import io
import json
import os
import statistics
import time

import httpx
import numpy as np
from PIL import Image

from backend.settings import WORK, profile, write_json


def check() -> None:
    if not profile or not os.environ.get("STUDIO_PORT"):
        raise ValueError("请指定独立测试区 STUDIO_TEST_PROFILE 和该区的 STUDIO_PORT")
    port = int(os.environ["STUDIO_PORT"])
    live = []
    manifest = WORK / "logs/demo-samples.json"
    if not manifest.is_file():
        raise ValueError("请先在同一测试区运行 scripts.check_demo")
    expected = json.loads(manifest.read_text())["ids"]
    if len(expected) != 12 or len(set(expected)) != 12:
        raise ValueError("测试样本清单不完整")
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False
    ) as client:
        assert client.get("/").status_code == client.get("/docs").status_code == 200
        config = client.get("/api/settings").raise_for_status().json()
        if not config.get("test_profile") or config.get("test_profile_id") != profile:
            raise ValueError("服务与所选测试区不一致，未调用分割服务")

        def details():
            return [
                client.get(f"/api/samples/{sid}").raise_for_status().json()
                for sid in expected
            ]

        before = details()
        if any(
            s["triage_status"] in ("excluded_invalid", "quarantined") for s in before
        ):
            raise ValueError("示例有待分流或排除项，未调用模型")
        for sample in before:
            sid = sample["id"]
            width, height = sample["width"], sample["height"]
            prepared = (
                client.post("/api/sam2/encode", json={"id": sid})
                .raise_for_status()
                .json()
            )
            start = time.perf_counter()
            result = (
                client.post(
                    "/api/sam2/predict",
                    json={"id": sid, "points": [[width // 2, height // 2, 1]]},
                )
                .raise_for_status()
                .json()
            )
            duration = round((time.perf_counter() - start) * 1000, 2)
            pixels = np.asarray(
                Image.open(io.BytesIO(base64.b64decode(result["mask"])))
            )
            assert pixels.shape == (height, width) and set(np.unique(pixels)) <= {
                0,
                255,
            }
            record = {
                "sample": sample["key"],
                "encode": prepared,
                "cache": result["cache"],
                "decode_ms": result["predict_ms"],
                "request_ms": duration,
                "pixels": int((pixels > 0).sum()),
            }
            print(record, flush=True)
            live.append(record)
        assert len(live) == 12 and details() == before
        report = {
            "count": len(live),
            "memory_hits": sum(i["cache"] == "memory" for i in live),
            "median_ms": statistics.median(i["request_ms"] for i in live),
            "unchanged": True,
        }
        print(report, flush=True)
        write_json(
            WORK / "logs/live-sam.json", {"summary": report, "observations": live}
        )


if __name__ == "__main__":
    check()
