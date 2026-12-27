"""单一事实源双轨确定性渲染器：输出洁净三段式报告（T5 / report_3layer）与 T1-T4 投影。"""

import hashlib

from backend.core.evidence_schema import (
    BOUNDARY_CLARITY_ZH,
    CONFUSION_RISK_ZH,
    MICRO_FEATURE_ZH,
    OPTICAL_VISIBILITY_ZH,
    PLAN_SHAPE_ZH,
    SURFACE_COVER_ZH,
    TONE_CONTRAST_ZH,
    AtomicEvidence,
    VisualEvidence,
)
from backend.schemas import AtomicFacts


def stable_pick(seed_key: str, options: tuple[str, ...]) -> str:
    idx = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16) % len(
        options
    )
    return options[idx]


def refusal_tests(
    modalities: list[str],
    calibration_modes: dict[str, str],
    physical: dict[str, dict],
    hazard_name: str = "滑坡",
) -> list[dict[str, str]]:
    """按定标模式与观测有效性生成分层拒答测试题（严格区分缺模态/未定标与质量损坏）。"""
    missing: list[dict[str, str]] = []
    insar_mode = calibration_modes.get("InSAR", "none")
    if "InSAR" not in modalities or insar_mode == "none":
        missing.append(
            {
                "question": f"能否判定{hazard_name}形变活动性和年速率？",
                "answer": "缺少 InSAR 观测，无法判定形变活动性及年速率。",
                "abstention_type": "modality_overreach",
            }
        )
    elif insar_mode == "display_only":
        missing.append(
            {
                "question": f"能否给出{hazard_name}精确年形变速率？",
                "answer": "当前仅具备目视形变参考图，缺少定量标定数据，无法给出年形变速率。",
                "abstention_type": "modality_overreach",
            }
        )
    elif not physical.get("InSAR", {}).get("count"):
        missing.append(
            {
                "question": f"能否判定{hazard_name}形变活动性和年速率？",
                "answer": "InSAR 图层在目标区缺少有效观测，无法判定形变活动性。",
                "abstention_type": "quality_occlusion",
            }
        )
    elif insar_mode in ("uncalibrated_signed_float", "relative_stretched"):
        missing.append(
            {
                "question": f"能否给出{hazard_name}的绝对年形变速率（mm/yr）？",
                "answer": "当前 InSAR 图层缺少物理单位定标，无法给出绝对年形变速率，仅可评估相对空间对比度。",
                "abstention_type": "modality_overreach",
            }
        )
    else:
        pass

    dem_mode = calibration_modes.get("DEM", "none")
    if "DEM" not in modalities or dem_mode == "none":
        missing.append(
            {
                "question": f"{hazard_name}体精确坡度是多少？",
                "answer": "缺少 DEM 观测，无法量算精确坡度。",
                "abstention_type": "modality_overreach",
            }
        )
    elif dem_mode == "display_only":
        missing.append(
            {
                "question": f"{hazard_name}体精确坡度是多少？",
                "answer": "当前地形图为非定量目视参考图且无地理坐标，无法量算精确坡度。",
                "abstention_type": "modality_overreach",
            }
        )
    elif not physical.get("DEM", {}).get("slope_deg", {}).get("count"):
        if physical.get("DEM", {}).get("count"):
            missing.append(
                {
                    "question": f"{hazard_name}体精确坡度是多少？",
                    "answer": "缺少地理投影坐标尺度，无法由高程数据换算精确坡度。",
                    "abstention_type": "modality_overreach",
                }
            )
        else:
            missing.append(
                {
                    "question": f"{hazard_name}体精确坡度是多少？",
                    "answer": "DEM 图层在目标区缺少有效高程观测，无法量算坡度。",
                    "abstention_type": "quality_occlusion",
                }
            )
    else:
        pass
    return missing


def _location_phrase(facts: AtomicFacts) -> str:
    spatial = facts.spatial
    count = int(spatial.get("instance_count", len(facts.instances)))
    primary = str(spatial.get("primary_grid_position") or "画面内部")
    covered = spatial.get("covered_grid_positions") or []
    area_label = str(spatial.get("area_grade_label") or "局部范围")
    if count <= 0:
        return "画面内未标注目标区域"
    elif count == 1:
        return f"目标位于画面{primary}区域，占幅面属{area_label}"
    else:
        zones = "、".join(str(z) for z in covered[:3]) if covered else primary
        return f"共识别 {count} 处连通目标，主要分布于画面{zones}区域，整体占幅面属{area_label}"


def _perception_section(
    facts: AtomicFacts,
    visual: VisualEvidence | None,
    hazard_name: str,
    seed_key: str,
) -> str:
    loc = _location_phrase(facts)
    if visual is None:
        return f"{loc}，呈现{hazard_name}疑似目标轮廓。"
    else:
        pass
    res_tier = str(facts.spatial.get("resolution_tier") or "high_res")
    shape_zh = PLAN_SHAPE_ZH[visual.plan_shape]
    boundary_zh = BOUNDARY_CLARITY_ZH[visual.boundary_clarity]
    parts: list[str] = [
        f"{loc}，整体呈{shape_zh}，{boundary_zh}。",
        visual.visual_summary.rstrip("。") + "。",
    ]
    if res_tier == "high_res" and visual.micro_features:
        micro_zh = "、".join(MICRO_FEATURE_ZH[m] for m in visual.micro_features)
        prefix = stable_pick(
            seed_key + ":micro",
            ("细部可辨识", "局部可见", "高分细节显示"),
        )
        parts.append(f"{prefix}{micro_zh}。")
    else:
        pass
    return "".join(parts)


def _terrain_clause(facts: AtomicFacts, seed_key: str) -> str:
    modalities = facts.available_modalities
    dem_mode = facts.calibration_modes.get("DEM", "none")
    dem = facts.physical.get("DEM") or {}
    slope = dem.get("slope_deg") or {}
    if "DEM" not in modalities or dem_mode == "none":
        return stable_pick(
            seed_key + ":nodem",
            (
                "未提供定量高程数据，无法量算坡度与高差",
                "缺少 DEM 观测，不推断精确坡度与高程起伏",
            ),
        )
    elif dem_mode == "display_only":
        return "配备非定量目视参考地形图，仅可辅助判读宏观地形起伏，无法量算精确坡度与高差"
    elif slope.get("count"):
        relief = float(dem.get("relief_m", 0.0))
        mean_s = float(slope["mean"])
        p90_s = float(slope["p90"] if "p90" in slope else slope.get("max", mean_s))
        steep_pct = float(slope.get("steep_ratio_gt25", 0.0)) * 100.0
        grade = str(slope.get("slope_grade") or "中等坡度")
        return (
            f"定量高程统计表明目标区高程起伏约 {relief:.0f} 米，"
            f"平均坡度 {mean_s:.1f}°（P90 约 {p90_s:.1f}°，"
            f"大于 25° 陡坡占比 {steep_pct:.0f}%，属{grade}）"
        )
    elif dem.get("count"):
        relief = float(dem.get("relief_m", 0.0))
        return f"高程起伏约 {relief:.0f} 米，但缺少地理投影尺度，无法量算精确坡度"
    else:
        return "目标区 DEM 缺少有效高程像元，无法量算坡度"


def _insar_clause(facts: AtomicFacts, seed_key: str) -> str:
    modalities = facts.available_modalities
    insar_mode = facts.calibration_modes.get("InSAR", "none")
    insar = facts.physical.get("InSAR") or {}
    if "InSAR" not in modalities or insar_mode == "none":
        return stable_pick(
            seed_key + ":noinsar",
            (
                "缺少 InSAR 形变观测，无法判定地表形变活动性及年速率",
                "未提供 InSAR 观测，不评估形变活动性或年形变速率",
            ),
        )
    elif insar_mode == "display_only":
        return "形变图仅为目视参考图，不支持定量活动性与年速率判读"
    elif not insar.get("count"):
        return "目标区 InSAR 缺少有效观测像元，无法判定形变活动性"
    elif insar_mode == "calibrated_physical":
        mean_v = float(insar.get("velocity_mm_yr_mean", 0.0))
        p90_v = float(insar.get("velocity_mm_yr_p90_abs", 0.0))
        return (
            f"定标 InSAR 观测显示目标区平均视线向形变速率约 {mean_v:+.1f} mm/yr"
            f"（P90 幅值约 {p90_v:.1f} mm/yr）"
        )
    else:
        contrast = insar.get("contrast") or {}
        level = str(contrast.get("contrast_level") or "insufficient_background")
        sign = str(contrast.get("relative_sign") or "neutral")
        trigger = str(contrast.get("anomaly_trigger") or "none")
        sign_zh = "负向" if sign == "negative" else "正向" if sign == "positive" else "中性"
        if level == "significant_anomaly":
            detail = (
                "且局部高分位异常突出"
                if trigger == "local_high_percentile"
                else "且整体中位偏移显著"
            )
            motion_desc = (
                f"InSAR 相对形变对比显示目标区较周边背景呈显著形变异常"
                f"（相对符号偏{sign_zh}，{detail}）"
            )
        elif level == "moderate_anomaly":
            motion_desc = (
                f"InSAR 相对形变对比显示目标区较周边背景呈中等形变异常（相对符号偏{sign_zh}）"
            )
        elif level == "no_significant_difference":
            motion_desc = "InSAR 相对形变对比显示目标区与周边背景无显著形变差异"
        else:
            motion_desc = "当前像幅有效背景像元偏少，无法计算可靠的相对形变对比"
        return f"{motion_desc}；因该形变图层缺少物理单位定标，不输出绝对年速率"


def _vector_clause(facts: AtomicFacts) -> str:
    rels = facts.geo.get("relationships") or {}
    if not rels:
        return ""
    else:
        pass
    name_map = {
        "road": "道路",
        "building": "建筑",
        "water": "水系",
        "facility": "关键设施",
    }
    pieces: list[str] = []
    for key in ("road", "building", "water", "facility"):
        if key in rels:
            dist = float(rels[key]["distance_m"])
            pieces.append(f"距最近{name_map[key]}约 {dist:.1f} 米")
        else:
            pass
    if not pieces:
        return ""
    else:
        return "周边矢量空间分析显示" + "、".join(pieces)


def _physics_section(facts: AtomicFacts, seed_key: str) -> str:
    modalities = facts.available_modalities
    dem_mode = facts.calibration_modes.get("DEM", "none")
    insar_mode = facts.calibration_modes.get("InSAR", "none")
    if (
        ("DEM" not in modalities or dem_mode == "none")
        and ("InSAR" not in modalities or insar_mode == "none")
    ):
        base = stable_pick(
            seed_key + ":rgbonly",
            (
                "当前仅具备光学观测，缺少 DEM 定量高程与 InSAR 形变数据，无法量算坡度、高差或判定地表形变活动性。",
                "本次观测仅含光学影像，缺少 DEM 高程与 InSAR 形变图层，不推断精确坡度及形变年速率。",
            ),
        )
    else:
        base = f"{_terrain_clause(facts, seed_key)}；{_insar_clause(facts, seed_key)}。"
    vec = _vector_clause(facts)
    if vec:
        return f"{base}{vec}。"
    else:
        return base


def _fusion_section(
    facts: AtomicFacts,
    visual: VisualEvidence | None,
    hazard_name: str,
    scene_hint: str,
    triage_status: str,
    seed_key: str,
) -> str:
    if triage_status == "abstain_quality":
        return "光学影像有效信息不足或严重遮挡，当前证据不足以支撑可靠地质解译，建议更换清晰影像复查。"
    elif triage_status == "valid_negative":
        return f"综合可见影像表征与空间上下文，目标区未见明确{hazard_name}证据，属非灾害混淆地物。"
    else:
        pass
    insar = facts.physical.get("InSAR") or {}
    contrast = insar.get("contrast") or {}
    contrast_level = str(contrast.get("contrast_level") or "none")
    dem = facts.physical.get("DEM") or {}
    slope = dem.get("slope_deg") or {}
    has_slope = bool(slope.get("count"))
    effective_hidden = (
        scene_hint == "hidden_conflict"
        and "InSAR" in facts.available_modalities
        and contrast_level in ("significant_anomaly", "moderate_anomaly")
    )
    if effective_hidden:
        return (
            f"光学影像上目标区植被覆盖较密或表征较弱，但 InSAR 相对对比检出"
            f"{'显著' if contrast_level == 'significant_anomaly' else '中等'}形变异常，"
            f"呈现典型光学—形变特征冲突，提示存在植被覆盖下的隐蔽活动性{hazard_name}风险，建议结合时序形变重点核查。"
        )
    else:
        pass
    parts: list[str] = []
    if visual is not None:
        vis_zh = OPTICAL_VISIBILITY_ZH[visual.optical_visibility]
        cover_zh = SURFACE_COVER_ZH[visual.surface_cover]
        tone_zh = TONE_CONTRAST_ZH[visual.tone_contrast]
        if has_slope and contrast_level in ("significant_anomaly", "moderate_anomaly"):
            slope_grade = str(slope.get("slope_grade") or "斜坡")
            parts.append(
                f"综合{vis_zh}（{cover_zh}）、{slope_grade}地形条件及 InSAR 相对形变异常，多源证据相互印证，支持{hazard_name}解译。"
            )
        elif has_slope:
            slope_grade = str(slope.get("slope_grade") or "斜坡")
            parts.append(
                f"光学表征显示目标区{cover_zh}、{tone_zh}，并位于{slope_grade}地形段，与{hazard_name}空间分布特征相符。"
            )
        else:
            lead = stable_pick(
                seed_key + ":fuse",
                ("基于当前可见光学表征，", "结合光学形态与色调特征，"),
            )
            parts.append(f"{lead}目标区{cover_zh}、{tone_zh}，支持{hazard_name}识别。")
        if visual.confusion_risk != "none_obvious":
            parts.append(CONFUSION_RISK_ZH[visual.confusion_risk] + "。")
        else:
            pass
    else:
        parts.append(f"依据当前已核实观测，支持{hazard_name}目标定位，细部光学表征可结合高清影像补充。")
    return "".join(parts)


def build_atomic_qa(
    facts: AtomicFacts, hazard_name: str = "滑坡"
) -> list[dict[str, object]]:
    """构造严格遵循模态白名单的 T4 原子问答集合。"""
    qa: list[dict[str, object]] = []
    spatial = facts.spatial
    if spatial:
        qa.append(
            {
                "question": f"图中标注的{hazard_name}目标主要位于哪个空间方位，占幅面规模如何？",
                "answer": _location_phrase(facts),
                "evidence": "spatial",
            }
        )
    else:
        pass
    dem = facts.physical.get("DEM") or {}
    if dem.get("count"):
        qa.append(
            {
                "question": f"{hazard_name}目标区高程起伏是多少米？",
                "answer": round(float(dem.get("relief_m", 0.0)), 1),
                "unit": dem.get("unit") or "m",
                "evidence": "physical.DEM.relief_m",
            }
        )
        slope = dem.get("slope_deg") or {}
        if slope.get("count"):
            qa.append(
                {
                    "question": f"{hazard_name}目标区平均坡度及坡度分级是什么？",
                    "answer": f"{float(slope['mean']):.1f}°（{slope.get('slope_grade', '')}）",
                    "unit": "deg",
                    "evidence": "physical.DEM.slope_deg.mean",
                }
            )
        else:
            pass
    else:
        pass
    insar = facts.physical.get("InSAR") or {}
    if insar.get("count"):
        contrast = insar.get("contrast") or {}
        level_map = {
            "significant_anomaly": "显著形变异常",
            "moderate_anomaly": "中等形变异常",
            "no_significant_difference": "与周边无显著差异",
            "insufficient_background": "背景有效像元不足",
        }
        level_zh = level_map.get(
            str(contrast.get("contrast_level") or ""), "相对对比未定"
        )
        qa.append(
            {
                "question": f"{hazard_name}目标区相对周边背景的 InSAR 形变对比等级是什么？",
                "answer": level_zh,
                "relative_sign": contrast.get("relative_sign", "neutral"),
                "evidence": "physical.InSAR.contrast.contrast_level",
            }
        )
        if facts.calibration_modes.get("InSAR") == "calibrated_physical":
            qa.append(
                {
                    "question": f"{hazard_name}目标区平均视线向形变速率是多少？",
                    "answer": round(float(insar.get("velocity_mm_yr_mean", 0.0)), 2),
                    "unit": "mm/yr",
                    "evidence": "physical.InSAR.velocity_mm_yr_mean",
                }
            )
        else:
            pass
    else:
        pass
    for layer, rel in (facts.geo.get("relationships") or {}).items():
        qa.append(
            {
                "question": f"最近的 {layer} 距离多少米？",
                "answer": round(float(rel["distance_m"]), 1),
                "within_m": rel["within_m"],
                "evidence": f"geo.relationships.{layer}",
            }
        )
    for item in refusal_tests(
        facts.available_modalities, facts.calibration_modes, facts.physical, hazard_name
    ):
        qa.append(
            {
                "question": item["question"],
                "answer": item["answer"],
                "abstention_type": item["abstention_type"],
                "evidence": "abstention_manifest",
            }
        )
    return qa


def render_v5(
    *,
    facts: AtomicFacts,
    evidence: AtomicEvidence | None,
    hazard_name: str = "滑坡",
    triage_status: str = "active",
) -> dict[str, object]:
    """从单一事实源确定性渲染三段式报告（report_3layer / T5）与洁净 T1-T4 投影。"""
    seed_key = f"{facts.sample_id}:{','.join(sorted(facts.available_modalities))}"
    visual = evidence.visual if evidence is not None else None
    scene_hint = evidence.scene_hint if evidence is not None else "regular"
    if triage_status == "abstain_quality" or facts.quality_flags:
        msg = "光学影像有效信息不足或存在重度遮挡，无法可靠判别。"
        report = (
            f"【感知与形态】{msg}\n"
            f"【物理事实与观测边界】{_physics_section(facts, seed_key)}\n"
            f"【跨模态综合研判】图像质量不满足判读要求，执行质量遮挡拒答。"
        )
        return {
            "report_3layer": report,
            "t3_applicable": False,
            "answers": {
                "T1": msg,
                "T2": msg,
                "T3": "",
                "T4": msg,
                "T5": report,
            },
            "qa": build_atomic_qa(facts, hazard_name),
            "refusal_tests": refusal_tests(
                facts.available_modalities,
                facts.calibration_modes,
                facts.physical,
                hazard_name,
            ),
        }
    elif triage_status == "valid_negative":
        neg_t1 = f"经核实，画面内未发现{hazard_name}目标。"
        report = (
            f"【感知与形态】画面内未发现{hazard_name}目标，可见区域属非灾害地物。\n"
            f"【物理事实与观测边界】{_physics_section(facts, seed_key)}\n"
            f"【跨模态综合研判】结合影像特征排除{hazard_name}可能。"
        )
        return {
            "report_3layer": report,
            "t3_applicable": False,
            "answers": {
                "T1": neg_t1,
                "T2": f"画面内无{hazard_name}分割目标。",
                "T3": "",
                "T4": _physics_section(facts, seed_key),
                "T5": report,
            },
            "qa": build_atomic_qa(facts, hazard_name),
            "refusal_tests": refusal_tests(
                facts.available_modalities,
                facts.calibration_modes,
                facts.physical,
                hazard_name,
            ),
        }
    else:
        pass

    insar_contrast = (facts.physical.get("InSAR") or {}).get("contrast") or {}
    insar_contrast_level = str(insar_contrast.get("contrast_level") or "none")
    effective_scene_hint = (
        "hidden_conflict"
        if (
            scene_hint == "hidden_conflict"
            and "InSAR" in facts.available_modalities
            and insar_contrast_level in ("significant_anomaly", "moderate_anomaly")
        )
        else "regular"
    )
    perception = _perception_section(facts, visual, hazard_name, seed_key)
    physics = _physics_section(facts, seed_key)
    fusion = _fusion_section(
        facts, visual, hazard_name, effective_scene_hint, triage_status, seed_key
    )
    report_3layer = (
        f"【感知与形态】{perception}\n"
        f"【物理事实与观测边界】{physics}\n"
        f"【跨模态综合研判】{fusion}"
    )
    count = int(facts.spatial.get("instance_count", len(facts.instances)))
    primary = str(facts.spatial.get("primary_grid_position") or "画面内部")
    if effective_scene_hint == "hidden_conflict":
        t1_text = (
            f"检测到隐蔽活动性{hazard_name}（共 {count} 处，位于{primary}），"
            "光学表征较弱但多源形变信号呈显著对比。"
        )
    elif count > 0:
        vis_tag = (
            OPTICAL_VISIBILITY_ZH[visual.optical_visibility]
            if visual is not None
            else "目标区域已定位"
        )
        t1_text = f"检测到{hazard_name}（共 {count} 处，主要位于{primary}），{vis_tag}。"
    else:
        t1_text = f"画面内未发现{hazard_name}目标。"

    t2_text = perception
    has_road = "road" in (facts.geo.get("relationships") or {})
    t3_applicable = has_road
    t3_text = f"分割距道路 100 米以内的{hazard_name}目标。" if has_road else ""
    t4_text = physics

    return {
        "report_3layer": report_3layer,
        "t3_applicable": t3_applicable,
        "answers": {
            "T1": t1_text,
            "T2": t2_text,
            "T3": t3_text,
            "T4": t4_text,
            "T5": report_3layer,
        },
        "qa": build_atomic_qa(facts, hazard_name),
        "refusal_tests": refusal_tests(
            facts.available_modalities,
            facts.calibration_modes,
            facts.physical,
            hazard_name,
        ),
    }
