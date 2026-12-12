"""多源遥感滑坡解译统一模型基类、预测结果契约与解释器工厂（纯 CPU 按需导入）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
ImageInput = np.ndarray | Image.Image | Path | str

NATIVE_LANDSLIDE_PROMPT = (
    "请识别最后一张光学遥感图片中的滑坡区域，用中文简短说明位置、面积比例以及看得清的颜色、形状或纹理，"
    "并输出区域标记。前面的图片如有则是同一区域的辅助观测，仅补充能可靠对应目标或邻近区域的局部差异；"
    "看不清时不要推测。没有滑坡时请明确回答未检测到滑坡区域。不要推测灾害成因、风险、活动性或位移速度，"
    "不把亮度直接解释为形变大小。"
)

STRUCTURED_LANDSLIDE_PROMPT = (
    "请结合前面的辅助观测图（InSAR编码相对图、DEM地形图）与最后一张光学遥感图，完成滑坡识别、规范表述与周边环境研判。"
    "注意：低海拔区域的全局拉伸DEM灰度图偏暗属正常现象，不等于图像无效；仅当最后一张光学遥感图出现大面积缺失/厚云遮挡且辅助观测严重失相干导致证据不足时，"
    "才在[判断状态]写“无法判断（证据不足）”。"
    "严禁编造降雨/地震成因、风险等级或具体mm/yr形变速率。"
    "请先完整填写前四项文字内容，最后再输出[定位区域]：\n"
    "[形态部位] 用1～2句简短说明滑坡在光学图中的位置（九宫格）、连续或多块分布、可见色调或地形形态；无滑坡或无法判断时如实说明。\n"
    "[周边环境] 仅描述光学图中清晰可见的道路、房屋、水系或农田邻近关系；看不清时写“周边未见明显人工设施或无法辨认”。\n"
    "[证据依据] 简述光学、DEM、InSAR各自提供的可见依据或局限。\n"
    "[判断状态] 从以下三项中严格选一：可判断：检测到滑坡 / 可判断：未检测到滑坡 / 无法判断（证据不足）\n"
    "[定位区域] 仅当存在滑坡时输出 <bbox>[x1, y1, x2, y2]</bbox><|mask|>，无滑坡或无法判断时写“无”。"
)


class RagRuleItem(TypedDict, total=False):
    rule_id: str
    title: str
    rule_text: str


class RagCaseItem(TypedDict, total=False):
    case_id: str
    case_type: str
    summary_text: str


class RagContextPayload(TypedDict, total=False):
    physical_summary: str
    retrieved_rules: list[RagRuleItem]
    retrieved_cases: list[RagCaseItem]
    use_phys_summary: bool
    use_rule_rag: bool
    use_case_rag: bool
    structured_output: bool
    abstention_gated: bool


class RetrievalResultProtocol(Protocol):
    use_rule_rag: bool
    use_case_rag: bool
    rules: Sequence[Mapping[str, object]]
    cases: Sequence[Mapping[str, object]]


RagContextInput = RagContextPayload | RetrievalResultProtocol | str | None


@dataclass(kw_only=True)
class InterpreterPrediction:
    """统一解译输出结构，屏蔽底层模型差异，供大尺幅管线与统一评测直接消费。"""

    mask: np.ndarray
    prob_map: np.ndarray
    answer: str
    raw_answer: str
    mask_count: int
    prompt_tokens: int
    generated_tokens: int
    seconds: float
    model_name: str
    extra: dict[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mask.ndim != 2 or self.mask.dtype != np.bool_:
            raise ValueError(
                f"mask 必须为二维 bool 数组，实际 shape={self.mask.shape} dtype={self.mask.dtype}"
            )
        else:
            pass
        if self.prob_map.ndim != 2 or self.prob_map.dtype != np.float32:
            raise ValueError(
                f"prob_map 必须为二维 float32 数组，实际 shape={self.prob_map.shape} dtype={self.prob_map.dtype}"
            )
        else:
            pass
        if self.mask.shape != self.prob_map.shape:
            raise ValueError(
                f"mask 尺寸 {self.mask.shape} 与 prob_map 尺寸 {self.prob_map.shape} 不一致"
            )
        else:
            pass
        if self.prob_map.size > 0:
            min_prob = float(np.nanmin(self.prob_map))
            max_prob = float(np.nanmax(self.prob_map))
            if not np.isfinite(min_prob) or not np.isfinite(max_prob) or min_prob < -1e-4 or max_prob > 1.0001:
                raise ValueError(f"prob_map 数值越界: min={min_prob}, max={max_prob}")
            else:
                pass
        else:
            pass
        if self.mask_count < 0 or self.prompt_tokens < 0 or self.generated_tokens < 0 or self.seconds < 0.0:
            raise ValueError("计数与耗时字段不可为负数")
        else:
            pass


def normalize_rag_context(
    rag_context: RagContextInput,
) -> tuple[RagContextPayload | None, str]:
    """将纯文本、字典或 RetrievalResult 对象规整为标准 RAG 上下文，不导入 RAG 包。"""
    if rag_context is None:
        return None, ""
    elif isinstance(rag_context, str):
        return None, rag_context.strip()
    elif isinstance(rag_context, Mapping):
        raw_rules = rag_context.get("retrieved_rules")
        if raw_rules is None:
            raw_rules = rag_context.get("rules")
        else:
            pass
        raw_cases = rag_context.get("retrieved_cases")
        if raw_cases is None:
            raw_cases = rag_context.get("cases")
        else:
            pass
        rules_list: list[RagRuleItem] = []
        if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, str):
            for entry in raw_rules:
                if isinstance(entry, Mapping):
                    rules_list.append(
                        {
                            "rule_id": str(entry.get("rule_id", "RULE")),
                            "title": str(entry.get("title", "")),
                            "rule_text": str(entry.get("rule_text", "")),
                        }
                    )
                else:
                    pass
        else:
            pass
        cases_list: list[RagCaseItem] = []
        if isinstance(raw_cases, Sequence) and not isinstance(raw_cases, str):
            for entry in raw_cases:
                if isinstance(entry, Mapping):
                    cases_list.append(
                        {
                            "case_id": str(entry.get("case_id", "CASE")),
                            "case_type": str(entry.get("case_type", "")),
                            "summary_text": str(entry.get("summary_text", "")),
                        }
                    )
                else:
                    pass
        else:
            pass
        physical_summary = str(rag_context.get("physical_summary", "") or "")
        use_phys = bool(rag_context.get("use_phys_summary", bool(physical_summary)))
        use_rules = bool(rag_context.get("use_rule_rag", bool(rules_list)))
        use_cases = bool(rag_context.get("use_case_rag", bool(cases_list)))
        structured_output = bool(rag_context.get("structured_output", True))
        abstention_gated = bool(rag_context.get("abstention_gated", False))
        payload: RagContextPayload = {
            "physical_summary": physical_summary,
            "retrieved_rules": rules_list,
            "retrieved_cases": cases_list,
            "use_phys_summary": use_phys,
            "use_rule_rag": use_rules,
            "use_case_rag": use_cases,
            "structured_output": structured_output,
            "abstention_gated": abstention_gated,
        }
        return payload, ""
    else:
        rules_attr = getattr(rag_context, "rules", ())
        cases_attr = getattr(rag_context, "cases", ())
        rules_list = [
            {
                "rule_id": str(entry.get("rule_id", "RULE")),
                "title": str(entry.get("title", "")),
                "rule_text": str(entry.get("rule_text", "")),
            }
            for entry in rules_attr
            if isinstance(entry, Mapping)
        ]
        cases_list = [
            {
                "case_id": str(entry.get("case_id", "CASE")),
                "case_type": str(entry.get("case_type", "")),
                "summary_text": str(entry.get("summary_text", "")),
            }
            for entry in cases_attr
            if isinstance(entry, Mapping)
        ]
        payload = {
            "physical_summary": str(getattr(rag_context, "physical_summary", "") or ""),
            "retrieved_rules": rules_list,
            "retrieved_cases": cases_list,
            "use_phys_summary": bool(getattr(rag_context, "physical_summary", "")),
            "use_rule_rag": bool(getattr(rag_context, "use_rule_rag", bool(rules_list))),
            "use_case_rag": bool(getattr(rag_context, "use_case_rag", bool(cases_list))),
            "structured_output": True,
            "abstention_gated": bool(getattr(rag_context, "abstention_gated", False)),
        }
        return payload, ""


def format_rag_prompt(
    rag_context: RagContextInput,
    prompt: str = "",
    seg_token: str = "<|mask|>",
) -> tuple[str, dict[str, JsonValue]]:
    """纯 CPU 组装结构化提示词，与 domain_runtime.compose_rag_prompt 文本口径一致。"""
    payload, raw_context_text = normalize_rag_context(rag_context)
    if payload is None:
        if prompt.strip():
            base_text = prompt.strip()
        else:
            base_text = STRUCTURED_LANDSLIDE_PROMPT.replace("<|mask|>", seg_token)
        if raw_context_text:
            combined = f"{base_text}\n\n{raw_context_text}"
            sections: list[JsonValue] = ["base_prompt", "raw_rag_context"]
        else:
            combined = base_text
            sections = ["base_prompt"]
        return combined, {
            "structured_output": True,
            "sections": sections,
            "n_rules": 0,
            "n_cases": 0,
        }
    else:
        structured_output = bool(payload.get("structured_output", True))
        if not structured_output:
            native = prompt.strip() if prompt.strip() else NATIVE_LANDSLIDE_PROMPT
            return native, {
                "structured_output": False,
                "sections": ["native_prompt"],
                "n_rules": 0,
                "n_cases": 0,
            }
        else:
            base_prompt = (
                prompt.strip()
                if prompt.strip()
                else STRUCTURED_LANDSLIDE_PROMPT.replace("<|mask|>", seg_token)
            )
            blocks: list[str] = [base_prompt]
            sections_list: list[JsonValue] = ["structured_base"]
            physical_summary = payload.get("physical_summary", "")
            use_phys = bool(payload.get("use_phys_summary", False))
            if use_phys and physical_summary:
                blocks.append(f"【显式物理统计摘要】\n{physical_summary}")
                sections_list.append("physical_summary")
            else:
                pass
            rules = payload.get("retrieved_rules", [])
            use_rules = bool(payload.get("use_rule_rag", False))
            if use_rules and rules:
                rule_lines = [
                    f"- [{item.get('rule_id', 'RULE')}] {item.get('title', '')}：{item.get('rule_text', '')}"
                    for item in rules
                ]
                blocks.append("【检索到的地学解译规则】\n" + "\n".join(rule_lines))
                sections_list.append("rule_rag")
            else:
                pass
            cases = payload.get("retrieved_cases", [])
            use_cases = bool(payload.get("use_case_rag", False))
            if use_cases and cases:
                case_lines = [
                    f"- [{item.get('case_id', 'CASE')} | {item.get('case_type', '')}] {item.get('summary_text', '')}"
                    for item in cases
                ]
                blocks.append("【相似典型案例原型（仅作方法参考，须以当前图像为准）】\n" + "\n".join(case_lines))
                sections_list.append("case_rag")
            else:
                pass
            return "\n\n".join(blocks), {
                "structured_output": True,
                "sections": sections_list,
                "n_rules": len(rules) if (use_rules and rules) else 0,
                "n_cases": len(cases) if (use_cases and cases) else 0,
                "abstention_gated": bool(payload.get("abstention_gated", False)),
            }


def load_rgb_array(image_input: ImageInput) -> np.ndarray:
    """将路径、PIL 图像或数组统一为 uint8 的 (H, W, 3) 光学图像数组。"""
    if isinstance(image_input, (str, Path)):
        with Image.open(Path(image_input)) as opened:
            return np.asarray(opened.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        return np.asarray(image_input.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.moveaxis(arr, 0, -1)
        else:
            pass
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"RGB 输入必须为三通道图像，实际 shape={arr.shape}")
        else:
            pass
        if arr.dtype == np.uint8:
            return arr.copy()
        else:
            arr_float = arr.astype(np.float32)
            max_val = float(np.nanmax(arr_float)) if arr_float.size > 0 else 0.0
            if max_val <= 1.0:
                scaled = np.clip(arr_float * 255.0, 0.0, 255.0)
            else:
                scaled = np.clip(arr_float, 0.0, 255.0)
            return np.nan_to_num(scaled, nan=0.0).astype(np.uint8)
    else:
        raise TypeError(f"不支持的 RGB 输入类型: {type(image_input).__name__}")


def load_single_channel_array(image_input: ImageInput | None) -> np.ndarray | None:
    """将 DEM 或 InSAR 输入统一为 float32 二维数组 (H, W)，保留原始数值量纲。"""
    if image_input is None:
        return None
    elif isinstance(image_input, (str, Path)):
        with Image.open(Path(image_input)) as opened:
            arr = np.asarray(opened, dtype=np.float32)
        if arr.ndim == 3:
            return arr[..., 0].astype(np.float32)
        else:
            return arr.astype(np.float32)
    elif isinstance(image_input, Image.Image):
        arr = np.asarray(image_input, dtype=np.float32)
        if arr.ndim == 3:
            return arr[..., 0].astype(np.float32)
        else:
            return arr.astype(np.float32)
    elif isinstance(image_input, np.ndarray):
        arr = image_input.astype(np.float32)
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
                return arr[0].astype(np.float32)
            else:
                return arr[..., 0].astype(np.float32)
        elif arr.ndim == 2:
            return arr
        else:
            raise ValueError(f"单波段物理栅格维度异常: shape={arr.shape}")
    else:
        raise TypeError(f"不支持的物理栅格输入类型: {type(image_input).__name__}")


class BaseLandslideInterpreter(ABC):
    """多源遥感滑坡解译统一抽象基类，支持不同底座热切换。"""

    model_name: str = "base_landslide_interpreter"

    @abstractmethod
    def predict(
        self,
        rgb: ImageInput,
        dem: ImageInput | None = None,
        insar: ImageInput | None = None,
        rag_context: RagContextInput = None,
        prompt: str = "",
    ) -> InterpreterPrediction:
        """执行单景或切片级滑坡分割与结构化地学解译。"""


def build_interpreter(backend: str, **kwargs: object) -> BaseLandslideInterpreter:
    """按后端名称按需构造解译器，避免在导入阶段提前初始化 CUDA。"""
    normalized_backend = backend.strip().lower()
    if normalized_backend == "xiaomi_lens":
        from .xiaomi_lens_interpreter import XiaomiLensInterpreter

        logger.info(f"构造过渡底座解译器: backend={normalized_backend}")
        return XiaomiLensInterpreter(**kwargs)  # type: ignore[arg-type]
    elif normalized_backend == "qwen35_sam2":
        from .qwen35_sam2_interpreter import Qwen35Sam2Interpreter

        logger.info(f"构造自研多源解译器: backend={normalized_backend}")
        return Qwen35Sam2Interpreter(**kwargs)  # type: ignore[arg-type]
    else:
        raise ValueError(
            f"未知解释器后端: {backend!r}，可选值为 'xiaomi_lens' 或 'qwen35_sam2'"
        )
