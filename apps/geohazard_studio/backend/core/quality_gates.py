"""v5 自动化质量门禁（4-Gate）：区分硬拦截重跑与软告警人工分流。"""

import re

from pydantic import ValidationError

from backend.core.evidence_schema import VisualEvidence
from backend.schemas import AtomicFacts

# Gate 2A：VLM 原始输出禁止出现的界面词、工程日志词与像素词。
VLM_UI_FORBIDDEN_RE = re.compile(
    r"左图|右图|上图|下图|拼图|编号图|提示图|红框|绿框|蓝框|黄框|轮廓线|网格|"
    r"掩膜|掩码|有效像素|像素数|像素化|待核验|待人工|未标定|未锁定|暂不生成|"
    r"规范条款|判读意见|模型|双方|分歧|疑似重复"
)

# Gate 2B：中低分辨率（128x128 / 10m 级）严禁出现的微地貌越权词。
LOW_RES_OVERREACH_RE = re.compile(
    r"拉张裂缝|剪切裂缝|微裂缝|裂缝|后缘陡坎|错坎|陡坎|孤石|碎石粒径|滚石|剪出口"
)

# Gate 3A：纯光学 VLM 原始输出禁止出现的物理/跨模态/定量距离越界词。
# 注意：严禁匹配单字“度”（避免误杀“对比度/亮度/清晰度/覆盖度”），仅匹配“坡度”或“数字+度/°”。
VLM_PHYSICS_OVERREACH_RE = re.compile(
    r"坡度|坡角|高差|海拔|高程|\d+(?:\.\d+)?\s*度|\d+(?:\.\d+)?°|"
    r"形变|沉降|抬升|位移|活动性|年速率|insar|dem|mm\s*/\s*yr|毫米/年|毫米每年|"
    r"距.{0,6}\d+\s*(?:米|m|公里|km)|最近(?:道路|公路|建筑|水系|设施)|缓冲区|\bosm\b|矢量",
    re.IGNORECASE,
)

# Gate 2C：最终渲染监督文本禁止混入的工程审计日志、拼图词与无意义像素计数。
# 与 VLM 原始表分离，避免合法诚实拒答表述（如“缺少物理单位定标”）自相冲突。
RENDERED_AUDIT_FORBIDDEN_RE = re.compile(
    r"左图|右图|上图|下图|拼图|编号图|提示图|红框|绿框|网格|"
    r"有效像素|像素数|待核验|待人工复核|待人工核对|未锁定|暂不生成|"
    r"规范条款|判读意见为|模型分歧|双方意见|第\s*\d+\s*版"
)

# 绝对年速率红线（仅当 InSAR 非 calibrated_physical 时禁止）。
ANNUAL_RATE_RE = re.compile(
    r"[-+]?\d+(?:\.\d+)?\s*(?:mm|毫米|米|m)\s*(?:/|每)\s*(?:年|yr|a|year)|"
    r"(?:年速率|形变速率|沉降速率).{0,6}\d",
    re.IGNORECASE,
)

QUANT_SLOPE_RE = re.compile(
    r"(?:坡度|坡角|高差|海拔|(?<![a-z_])slope).{0,10}\d|\d+(?:\.\d+)?[°度]",
    re.IGNORECASE,
)

INSAR_CLAIM_RE = re.compile(
    r"(?:存在|显示|发现|可见|显著|明显|持续|活跃|无(?!法)|未见|未发现).{0,4}(?:形变|沉降|抬升|位移)|"
    r"(?:形变|沉降|抬升|位移|insar).{0,6}(?:明显|活跃|显著|稳定|异常|加速|[0-9])",
    re.IGNORECASE,
)


def validate_vlm_visual(
    raw_visual: dict[str, object], resolution_tier: str
) -> tuple[VisualEvidence | None, list[str]]:
    """执行 Gate 1 + Gate 2 + Gate 3A（针对 VLM 原始填槽结果的硬拦截检查）。"""
    errors: list[str] = []
    try:
        visual = VisualEvidence.model_validate(raw_visual)
    except ValidationError as exc:
        compact = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}:{e['msg']}" for e in exc.errors()[:4]
        )
        return None, [f"Gate1_schema:{compact}"]
    summary = visual.visual_summary.strip()
    if len(summary) < 18 or len(summary) > 78:
        errors.append(f"Gate1_length:visual_summary 长度 {len(summary)} 超出 18-78 字范围")
    else:
        pass
    if resolution_tier == "mid_low_res" and visual.micro_features:
        errors.append("Gate1_low_res_micro:中低分辨率样本 micro_features 必须为空列表")
    else:
        pass
    ui_hits = sorted(set(VLM_UI_FORBIDDEN_RE.findall(summary)))
    if ui_hits:
        errors.append(f"Gate2_ui_forbidden:{','.join(ui_hits)}")
    else:
        pass
    if resolution_tier == "mid_low_res":
        low_hits = sorted(set(LOW_RES_OVERREACH_RE.findall(summary)))
        if low_hits:
            errors.append(f"Gate2_low_res_overreach:{','.join(low_hits)}")
        else:
            pass
    else:
        pass
    phys_hits = sorted(set(VLM_PHYSICS_OVERREACH_RE.findall(summary)))
    if phys_hits:
        errors.append(f"Gate3_vlm_physics_overreach:{','.join(phys_hits)}")
    else:
        pass
    if errors:
        return None, errors
    else:
        return visual, []


def validate_rendered_answers(
    answers: dict[str, str], facts: AtomicFacts
) -> list[str]:
    """执行 Gate 2C + Gate 3B（针对最终渲染文本的审计词、分辨率与跨模态一致硬检查）。"""
    errors: list[str] = []
    modalities = facts.available_modalities
    physical = facts.physical
    calibration_modes = facts.calibration_modes
    res_tier = str(facts.spatial.get("resolution_tier") or "high_res")
    insar_mode = calibration_modes.get("InSAR", "none")
    has_quant_dem = bool(physical.get("DEM", {}).get("slope_deg", {}).get("count"))
    has_quant_insar = bool(physical.get("InSAR", {}).get("count"))
    for key, text in answers.items():
        if not text:
            continue
        else:
            pass
        audit_hits = sorted(set(RENDERED_AUDIT_FORBIDDEN_RE.findall(text)))
        if audit_hits:
            errors.append(f"Gate2_rendered_audit[{key}]:{','.join(audit_hits)}")
        else:
            pass
        if res_tier == "mid_low_res":
            low_hits = sorted(set(LOW_RES_OVERREACH_RE.findall(text)))
            if low_hits:
                errors.append(f"Gate2_rendered_low_res[{key}]:{','.join(low_hits)}")
            else:
                pass
        else:
            pass
        compact = re.sub(r"\s+", "", text.lower())
        if insar_mode != "calibrated_physical" and ANNUAL_RATE_RE.search(compact):
            errors.append(f"Gate3_annual_rate[{key}]:未定标形变禁止输出年速率数值")
        else:
            pass
        if ("DEM" not in modalities or not has_quant_dem) and QUANT_SLOPE_RE.search(
            compact
        ):
            errors.append(f"Gate3_dem_overreach[{key}]:缺少定量 DEM 禁止输出坡度或高差数值")
        else:
            pass
        if ("InSAR" not in modalities or not has_quant_insar) and INSAR_CLAIM_RE.search(
            compact
        ):
            errors.append(f"Gate3_insar_overreach[{key}]:缺少有效 InSAR 禁止判断形变活动性")
        else:
            pass
        for layer, word in (
            ("road", "道路|公路"),
            ("water", "水系|河流"),
            ("building", "建筑|房屋"),
            ("facility", "设施"),
        ):
            if layer not in facts.geo.get("relationships", {}) and re.search(
                rf"(?:距|最近).{{0,6}}(?:{word}).{{0,6}}\d+|(?:{word}).{{0,6}}(?:\d+\s*米|受威胁|相交)",
                text,
            ):
                errors.append(f"Gate3_geo_overreach[{key}]:缺少 {layer} 矢量禁止输出定量距离或威胁")
            else:
                pass
    return errors


def evaluate_gate4(
    visual: VisualEvidence | None,
    facts: AtomicFacts,
    hard_errors: list[str],
    attempts: int,
) -> dict[str, object]:
    """执行 Gate 4 异常与高价值样本分流（仅打标分流，绝不触发重跑）。"""
    soft_flags: list[str] = []
    diagnostic_tags: list[str] = []
    insar_contrast = (facts.physical.get("InSAR") or {}).get("contrast") or {}
    contrast_level = str(insar_contrast.get("contrast_level") or "none")
    anomaly_trigger = str(insar_contrast.get("anomaly_trigger") or "none")
    relative_sign = str(insar_contrast.get("relative_sign") or "neutral")
    if contrast_level in ("significant_anomaly", "moderate_anomaly"):
        diagnostic_tags.append(f"insar_{contrast_level}")
        diagnostic_tags.append(f"insar_sign_{relative_sign}")
        if anomaly_trigger == "local_high_percentile":
            diagnostic_tags.append("local_reactivation_signal")
        else:
            pass
    elif contrast_level == "insufficient_background":
        soft_flags.append("insar_insufficient_background")
    else:
        pass
    is_hidden_conflict = False
    if visual is not None:
        if visual.surface_cover == "dense_vegetation":
            diagnostic_tags.append("dense_vegetation_cover")
        else:
            pass
        if visual.optical_visibility in ("visually_concealed", "weak_or_subtle_signature"):
            diagnostic_tags.append("weak_or_concealed_optical")
        else:
            pass
        if (
            visual.optical_visibility in ("visually_concealed", "weak_or_subtle_signature")
            or visual.surface_cover == "dense_vegetation"
        ) and contrast_level in ("significant_anomaly", "moderate_anomaly"):
            is_hidden_conflict = True
            diagnostic_tags.append("optical_insar_conflict")
            soft_flags.append("hidden_conflict_candidate")
        else:
            pass
        if visual.surface_cover == "occluded_or_unclear":
            soft_flags.append("optical_occlusion_warning")
        else:
            pass
        if visual.confusion_risk == "shadow_or_cloud":
            soft_flags.append("confusion_shadow_or_cloud")
            diagnostic_tags.append("confusion_shadow_or_cloud")
        elif visual.confusion_risk not in ("none_obvious", "low_res_ambiguity"):
            # 常规地貌鉴别项保留在诊断标签中，避免把山地滑坡半数样本推入人工复核队列。
            diagnostic_tags.append(f"confusion_{visual.confusion_risk}")
        else:
            pass
    else:
        pass
    if hard_errors:
        review_queue = "gate_failed"
    elif is_hidden_conflict:
        review_queue = "high_value_conflict"
    elif soft_flags:
        review_queue = "soft_flagged"
    else:
        review_queue = "auto_pass_spotcheck"
    scene_hint = "hidden_conflict" if is_hidden_conflict else "regular"
    return {
        "passed": not hard_errors,
        "attempts": attempts,
        "hard_errors": hard_errors,
        "soft_flags": sorted(set(soft_flags)),
        "diagnostic_tags": sorted(set(diagnostic_tags)),
        "review_queue": review_queue,
        "scene_hint": scene_hint,
    }
