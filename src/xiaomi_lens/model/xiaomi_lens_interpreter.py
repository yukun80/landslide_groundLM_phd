"""过渡底座封装：复用 domain_runtime 的 load/predict/compose_rag_prompt，保持与 best.pt 数值一致。"""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image

from .base_interpreter import (
    BaseLandslideInterpreter,
    ImageInput,
    InterpreterPrediction,
    JsonValue,
    RagContextInput,
    load_rgb_array,
    load_single_channel_array,
    normalize_rag_context,
)

logger = logging.getLogger(__name__)

PredictRuntimeFn = Callable[
    [object, object, dict[str, object], Path, bool, int | None, str | None, int | None],
    tuple[np.ndarray, dict[str, object]],
]


def save_auxiliary_preview_png(array: np.ndarray, destination: Path) -> Path:
    """将单通道或三通道物理数组保存为三通道显示 PNG，供 domain_runtime 图像接口读取。"""
    if array.ndim == 3 and array.shape[-1] == 3 and array.dtype == np.uint8:
        Image.fromarray(array).save(destination)
        return destination
    else:
        pass
    single = load_single_channel_array(array)
    assert single is not None
    finite = np.isfinite(single)
    if finite.any():
        values = single[finite]
        low_val = float(np.percentile(values, 2))
        high_val = float(np.percentile(values, 98))
        span = max(high_val - low_val, 1e-6)
        normalized = np.clip((single - low_val) / span, 0.0, 1.0)
        normalized = np.where(finite, normalized, 0.0)
        gray = (normalized * 255.0).astype(np.uint8)
    else:
        gray = np.zeros(single.shape, dtype=np.uint8)
    stacked = np.stack([gray, gray, gray], axis=-1)
    Image.fromarray(stacked).save(destination)
    return destination


def materialize_image_path(
    image_input: ImageInput,
    temp_dir: Path,
    stem: str,
    is_rgb: bool,
) -> Path:
    """路径输入直接复用原文件，内存图像则写入临时目录以精确复用 domain_runtime。"""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"输入图像文件不存在: {path}")
        else:
            return path.resolve()
    else:
        destination = temp_dir / f"{stem}.png"
        if is_rgb:
            rgb_array = load_rgb_array(image_input)
            Image.fromarray(rgb_array).save(destination)
            return destination
        elif isinstance(image_input, Image.Image):
            image_input.convert("RGB").save(destination)
            return destination
        else:
            return save_auxiliary_preview_png(image_input, destination)


class XiaomiLensInterpreter(BaseLandslideInterpreter):
    """封装原有 Xiaomi-Lens-0 + best.pt 底座，与原 domain_runtime 推理结果数值完全一致。"""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        rgb_only: bool = False,
        max_new_tokens: int = 320,
        max_seq_len: int = 4096,
        lazy_load: bool = True,
        output_dir: str | Path | None = None,
        model_name: str = "xiaomi_lens",
        preloaded_model: object | None = None,
        preloaded_processor: object | None = None,
        predict_fn: PredictRuntimeFn | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.rgb_only = bool(rgb_only)
        self.max_new_tokens = int(max_new_tokens)
        self.max_seq_len = int(max_seq_len)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.model_name = model_name
        self.model: object | None = preloaded_model
        self.processor: object | None = preloaded_processor
        self.predict_fn: PredictRuntimeFn | None = predict_fn
        if not lazy_load and self.model is None:
            self.load_model()
        else:
            pass

    def load_model(self) -> tuple[object, object]:
        """按需加载 Xiaomi-Lens-0 底座与权重，避免导入模块时初始化 CUDA。"""
        if self.model is not None and self.processor is not None:
            return self.model, self.processor
        else:
            from .. import domain_runtime

            checkpoint_str = str(self.checkpoint) if self.checkpoint is not None else None
            logger.info(f"加载 Xiaomi-Lens 底座权重: checkpoint={checkpoint_str}")
            model, processor = domain_runtime.load(checkpoint=checkpoint_str, training=False)
            self.model = model
            self.processor = processor
            return model, processor

    def compose_prompt_with_runtime(
        self,
        rag_context: RagContextInput,
        prompt: str,
    ) -> tuple[str, dict[str, JsonValue]]:
        """直接复用 domain_runtime.compose_rag_prompt 组装统一提示词。"""
        from .. import domain_runtime

        payload, raw_context_text = normalize_rag_context(rag_context)
        if payload is None:
            if prompt.strip():
                base_prompt = prompt.strip()
            else:
                base_prompt = domain_runtime.PROMPT
            if raw_context_text:
                composed = f"{base_prompt}\n\n{raw_context_text}"
                return composed, {
                    "structured_output": False,
                    "sections": ["explicit_prompt", "raw_rag_context"],
                    "n_rules": 0,
                    "n_cases": 0,
                }
            else:
                return base_prompt, {
                    "structured_output": False,
                    "sections": ["explicit_prompt"],
                    "n_rules": 0,
                    "n_cases": 0,
                }
        else:
            composed_text, raw_meta = domain_runtime.compose_rag_prompt(
                physical_summary=payload.get("physical_summary", ""),
                retrieved_rules=payload.get("retrieved_rules", []),
                retrieved_cases=payload.get("retrieved_cases", []),
                use_phys_summary=bool(payload.get("use_phys_summary", False)),
                use_rule_rag=bool(payload.get("use_rule_rag", False)),
                use_case_rag=bool(payload.get("use_case_rag", False)),
                structured_output=bool(payload.get("structured_output", True)),
            )
            if prompt.strip():
                composed_text = f"{prompt.strip()}\n\n{composed_text}"
            else:
                pass
            prompt_meta: dict[str, JsonValue] = {
                "structured_output": bool(raw_meta.get("structured_output", True)),
                "sections": [str(item) for item in raw_meta.get("sections", [])],
                "n_rules": int(raw_meta.get("n_rules", 0)),
                "n_cases": int(raw_meta.get("n_cases", 0)),
                "abstention_gated": bool(payload.get("abstention_gated", False)),
            }
            return composed_text, prompt_meta

    def predict(
        self,
        rgb: ImageInput,
        dem: ImageInput | None = None,
        insar: ImageInput | None = None,
        rag_context: RagContextInput = None,
        prompt: str = "",
        *,
        aux_modalities: dict | None = None,
    ) -> InterpreterPrediction:
        """执行过渡底座推理并返回与 domain_runtime.predict 数值一致的掩码及连续概率图。"""
        start_seconds = time.monotonic()
        if self.predict_fn is None:
            model, processor = self.load_model()
            from .. import domain_runtime

            runtime_predict: PredictRuntimeFn = domain_runtime.predict
        else:
            model = self.model
            processor = self.processor
            runtime_predict = self.predict_fn

        composed_prompt, prompt_meta = self.compose_prompt_with_runtime(rag_context, prompt)

        captured_logits: list[object] = []
        hook_handle: object | None = None
        register_hook = getattr(model, "register_forward_hook", None)
        if callable(register_hook):
            def capture_pred_masks_hook(
                _module: object,
                _inputs: tuple[object, ...],
                output: object,
            ) -> None:
                pred_masks = getattr(output, "pred_masks", None)
                if pred_masks is not None:
                    captured_logits.append(pred_masks.detach())
                else:
                    pass

            hook_handle = register_hook(capture_pred_masks_hook)
        else:
            pass

        try:
            with tempfile.TemporaryDirectory(prefix="xiaomi_lens_interp_") as temp_root:
                temp_path = Path(temp_root)
                image_paths: list[str] = []
                if not self.rgb_only:
                    if insar is not None:
                        image_paths.append(str(materialize_image_path(insar, temp_path, "insar", is_rgb=False)))
                    else:
                        pass
                    if dem is not None:
                        image_paths.append(str(materialize_image_path(dem, temp_path, "dem", is_rgb=False)))
                    else:
                        pass
                else:
                    pass
                rgb_path = materialize_image_path(rgb, temp_path, "rgb", is_rgb=True)
                image_paths.append(str(rgb_path))

                row: dict[str, object] = {
                    "id": rgb_path.stem,
                    "images": image_paths,
                }
                target_out = self.output_dir if self.output_dir is not None else (temp_path / "out")
                union_mask, result = runtime_predict(
                    model,
                    processor,
                    row,
                    target_out,
                    self.rgb_only,
                    self.max_new_tokens,
                    composed_prompt,
                    self.max_seq_len,
                )
        finally:
            if hook_handle is not None and hasattr(hook_handle, "remove"):
                hook_handle.remove()  # type: ignore[union-attr]
            else:
                pass

        mask_bool = np.asarray(union_mask, dtype=np.bool_)
        prob_map = self.reconstruct_prob_map(mask_bool, captured_logits)
        elapsed_seconds = float(result.get("seconds", time.monotonic() - start_seconds))
        extra: dict[str, JsonValue] = {
            "ignored_modalities": sorted(aux_modalities or {}),
            "limitations": "历史底座不支持按名称接入新图层或可靠性门控",
            "prompt_meta": prompt_meta,
            "rgb_only": self.rgb_only,
            "prob_map_source": "captured_mask_logits" if captured_logits else "binary_fallback",
            "truncated": bool(result.get("truncated", False)),
            "prediction_positive": bool(mask_bool.any()),
            "text_mask_conflict": bool(result.get("text_mask_conflict", False)),
        }
        return InterpreterPrediction(
            mask=mask_bool,
            prob_map=prob_map,
            answer=str(result.get("answer", "")),
            raw_answer=str(result.get("raw_answer", "")),
            mask_count=int(result.get("mask_count", 0)),
            prompt_tokens=int(result.get("prompt_tokens", 0)),
            generated_tokens=int(result.get("generated_tokens", 0)),
            seconds=max(0.0, elapsed_seconds),
            model_name=self.model_name,
            extra=extra,
        )

    @staticmethod
    def reconstruct_prob_map(
        mask_bool: np.ndarray,
        captured_logits: list[object],
    ) -> np.ndarray:
        """使用与 domain_runtime._predict_impl 完全一致的插值逻辑还原连续概率图。"""
        if not captured_logits:
            return mask_bool.astype(np.float32)
        else:
            import torch

            last_logits = captured_logits[-1]
            assert isinstance(last_logits, torch.Tensor)
            # 沿用 domain_runtime 的 sigmoid + 逐像素取最大值 + 双线性上采样路径。
            pred_probs = last_logits[0].sigmoid().amax(dim=0)
            resized = torch.nn.functional.interpolate(
                pred_probs[None, None].float(),
                size=mask_bool.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            return np.clip(resized.cpu().numpy().astype(np.float32), 0.0, 1.0)
