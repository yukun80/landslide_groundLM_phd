"""v5 文本标注生成引擎：纯光学受限视觉填槽 + 4-Gate 硬校验重试 + 确定性双轨渲染。"""

import json
import os
import re

from backend.core import numbering
from backend.core import prompt_templates as prompts
from backend.core import provider_profiles as profiles
from backend.core import quality_gates as gates
from backend.core import text_renderer as renderer
from backend.core.evidence_schema import (
    SCHEMA_VERSION,
    AtomicEvidence,
    build_visual_slot_prompt,
)
from backend.core.hazard_taxonomy import require
from backend.core.model_requests import OpenAICompatibleClient
from backend.core.som_renderer import clean_optical_overlay, panel
from backend.schemas import AtomicFacts, SampleRecord
from backend.settings import digest

TASKS: list[str] = ["T1", "T2", "T3", "T4", "T5"]
MAX_GATE_RETRIES: int = 2


def require_provider(provider: str) -> None:
    if not profiles.is_valid_draft_provider(provider):
        raise ValueError(
            f"模型通道 {provider} 已停用或未配置，请改用 local 或已配置的 OpenAI-Compatible 配置"
        )
    else:
        pass


def validate_answers(
    answers: dict[str, str],
    modalities: list[str],
    physical: dict[str, dict],
    calibration_modes: dict[str, str] | None = None,
) -> None:
    """保持与既有评测及导出契约一致的物理红线硬拦截。"""
    insar_mode = (calibration_modes or {}).get("InSAR", "none")
    for text in answers.values():
        if not text:
            continue
        else:
            pass
        normalized = re.sub(r"\s+", "", text.lower())
        if insar_mode != "calibrated_physical" and gates.ANNUAL_RATE_RE.search(
            normalized
        ):
            raise ValueError("报告禁止写入未经标定的年形变速率")
        else:
            pass
        if (
            "DEM" not in modalities
            or not physical.get("DEM", {}).get("slope_deg", {}).get("count")
        ) and gates.QUANT_SLOPE_RE.search(normalized):
            raise ValueError("缺少可靠地形证据，不能给出精确坡度或高差")
        else:
            pass
        lacks_motion = "InSAR" not in modalities or not physical.get("InSAR", {}).get(
            "count"
        )
        if lacks_motion and gates.INSAR_CLAIM_RE.search(normalized):
            raise ValueError("缺少有效 InSAR，不能判断形变活动性")
        else:
            pass


def questions(
    modalities: list[str],
    physical: dict[str, dict],
    hazard_name: str = "滑坡",
    calibration_modes: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    inferred = calibration_modes or {
        "DEM": "calibrated_physical"
        if physical.get("DEM", {}).get("slope_deg", {}).get("count")
        else ("none" if "DEM" not in modalities else "uncalibrated_signed_float"),
        "InSAR": "calibrated_physical"
        if physical.get("InSAR", {}).get("unit") in ("mm/yr", "m/yr")
        else ("none" if "InSAR" not in modalities else "uncalibrated_signed_float"),
    }
    return renderer.refusal_tests(modalities, inferred, physical, hazard_name)


def template(
    f: AtomicFacts,
    hazard_name: str = "滑坡",
    triage_status: str = "active",
) -> dict[str, str]:
    """零 VLM 调用时的确定性洁净三段式模板（无工程审计日志、无像素计数）。"""
    rendered = renderer.render_v5(
        facts=f,
        evidence=None,
        hazard_name=hazard_name,
        triage_status=triage_status,
    )
    return dict(rendered["answers"])


def check_grounding(answers: dict[str, str], f: AtomicFacts) -> None:
    validate_answers(answers, f.available_modalities, f.physical, f.calibration_modes)
    for text in answers.values():
        if not text:
            continue
        else:
            pass
        for layer, word in (
            ("road", "道路|公路"),
            ("water", "水系|河流"),
            ("building", "建筑|房屋"),
            ("facility", "设施"),
        ):
            if layer not in f.geo.get("relationships", {}) and re.search(
                rf"(?:距|最近).{{0,5}}(?:{word}).{{0,6}}\d+|(?:{word}).{{0,6}}(?:\d+\s*米|受威胁|相交)",
                text,
            ):
                raise ValueError("缺少地图证据，禁止编造设施定量距离或威胁")
            else:
                pass
        if f.geo.get("status") == "geo_context_unavailable" and re.search(
            r"(经度|纬度|东经|北纬|经纬度).{0,8}\d", text
        ):
            raise ValueError("缺少地理坐标")
        else:
            pass
        numbering.check_references(text, {o["id"] for o in f.instances})


def evidence(
    sample: SampleRecord, f: AtomicFacts, rule_ids: list[str] | None = None
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """保留只读事实摘要接口供编号与历史脚本检查（不绑定 RAG 规则）。"""
    del rule_ids
    name = require(sample.hazard_type)["name"]
    info: dict[str, object] = {
        "ids": [o["id"] for o in f.instances],
        "mask_pixels": f.mask_pixels,
        "modalities": f.available_modalities,
        "physical": f.physical,
        "geo": f.geo.get("relationships", {}),
        "refusals": [
            row["answer"]
            for row in questions(
                f.available_modalities, f.physical, name, f.calibration_modes
            )
        ],
        "rules": [],
        "hazard_name": name,
    }
    return info, []


def model_recipe(provider: str) -> dict[str, object]:
    if provider == "local":
        return {"provider": "local", "schema_version": SCHEMA_VERSION}
    else:
        cfg = profiles.get_profile(provider)
        return {
            "provider": cfg.name,
            "model": cfg.model,
            "base_url": cfg.base_url,
            "max_image_edge": cfg.max_image_edge,
            "temperature": cfg.temperature,
            "extra_body": cfg.extra_body,
            "schema_version": SCHEMA_VERSION,
        }


def call_profile_json(
    provider: str,
    prompt: str,
    image_bytes_list: list[bytes],
    *,
    simulated: bool,
    job: str = "",
    maximum: int = 0,
    context: str = "",
    schema_version: str = SCHEMA_VERSION,
) -> tuple[dict[str, object], str, bool, dict[str, int]]:
    client = OpenAICompatibleClient(provider)
    return client.call_json(
        prompt,
        image_bytes_list,
        prompt_hash=digest(prompt),
        schema_version=schema_version,
        simulated=simulated,
        job=job,
        maximum=maximum,
        context=context,
    )


def draft(
    sample: SampleRecord,
    f: AtomicFacts,
    provider: str,
    simulated: bool = False,
    job: str = "",
    maximum: int | None = None,
    rule_ids: list[str] | None = None,
) -> dict[str, object]:
    del rule_ids  # v5 彻底解耦 RAG 切片与监督事实生成
    require_provider(provider)
    hazard_name = require(sample.hazard_type)["name"]
    res_tier = str(f.spatial.get("resolution_tier") or "high_res")
    policy_role = str(f.spatial.get("policy_role") or "dev_and_train")
    if provider == "local" or sample.triage_status in {
        "valid_negative",
        "abstain_quality",
    }:
        scene_hint = (
            "negative_confusion"
            if sample.triage_status == "valid_negative"
            else (
                "evidence_insufficient"
                if sample.triage_status == "abstain_quality"
                else "regular"
            )
        )
        atomic_ev = AtomicEvidence(
            schema_version=SCHEMA_VERSION,
            hazard_type=sample.hazard_type,
            resolution_tier=res_tier,
            policy_role=policy_role,
            visual=None,
            scene_hint=scene_hint,
            diagnostic_tags=[],
        )
        rendered = renderer.render_v5(
            facts=f,
            evidence=atomic_ev,
            hazard_name=hazard_name,
            triage_status=sample.triage_status,
        )
        answers = dict(rendered["answers"])
        gate_report = gates.evaluate_gate4(None, f, [], 0)
        return {
            **prompts.provenance(
                {"facts": 1},
                [sample.unit_id, SCHEMA_VERSION, f.model_dump_json(), json.dumps(answers)],
            ),
            "answers": answers,
            "report_3layer": rendered["report_3layer"],
            "t3_applicable": rendered["t3_applicable"],
            "atomic_evidence": atomic_ev.model_dump(),
            "gate_report": gate_report,
            "schema_version": SCHEMA_VERSION,
            "provider": "local",
            "mode": "template",
            "cached": False,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "rules": {},
            "notice": "本地确定性模板（未调用视觉模型）",
        }
    else:
        pass

    if maximum is None:
        maximum = int(os.getenv("STUDIO_INTERACTIVE_LIMIT") or 0)
    else:
        pass
    cfg = profiles.get_profile(provider)
    guide, components = prompts.visual_guide(
        sample.hazard_type, {"ids": [o["id"] for o in f.instances]}
    )
    overlay_bytes = clean_optical_overlay(sample)
    instance_count = int(f.spatial.get("instance_count", len(f.instances)))
    primary_grid = str(f.spatial.get("primary_grid_position") or "中心")
    area_grade_label = str(f.spatial.get("area_grade_label") or "局部范围")

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    retry_feedback = ""
    last_errors: list[str] = []
    last_key = ""
    any_cached = False
    prompts_used: list[str] = []

    for attempt in range(1, MAX_GATE_RETRIES + 2):
        prompt = build_visual_slot_prompt(
            hazard_name=hazard_name,
            resolution_tier=res_tier,
            instance_count=instance_count,
            primary_grid=primary_grid,
            area_grade_label=area_grade_label,
            business_guide=guide,
            retry_feedback=retry_feedback,
        )
        prompts_used.append(prompt)
        raw_visual, key, cached, usage = call_profile_json(
            cfg.name,
            prompt,
            [overlay_bytes],
            simulated=simulated,
            job=job,
            maximum=maximum,
            context=f"{sample.mask_revision_hash}:a{attempt}",
            schema_version=SCHEMA_VERSION,
        )
        last_key = key
        any_cached = any_cached or cached
        for token_field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total_usage[token_field] += int(usage.get(token_field, 0))
        visual, vlm_errors = gates.validate_vlm_visual(raw_visual, res_tier)
        if vlm_errors or visual is None:
            last_errors = vlm_errors
            retry_feedback = "；".join(vlm_errors)
            continue
        else:
            pass
        gate_pre = gates.evaluate_gate4(visual, f, [], attempt)
        atomic_ev = AtomicEvidence(
            schema_version=SCHEMA_VERSION,
            hazard_type=sample.hazard_type,
            resolution_tier=res_tier,
            policy_role=policy_role,
            visual=visual,
            scene_hint=str(gate_pre["scene_hint"]),
            diagnostic_tags=list(gate_pre["diagnostic_tags"]),
        )
        rendered = renderer.render_v5(
            facts=f,
            evidence=atomic_ev,
            hazard_name=hazard_name,
            triage_status=sample.triage_status,
        )
        answers = dict(rendered["answers"])
        render_errors = gates.validate_rendered_answers(answers, f)
        if render_errors:
            last_errors = render_errors
            retry_feedback = "；".join(render_errors)
            continue
        else:
            pass
        check_grounding(answers, f)
        return {
            **prompts.provenance(components, prompts_used),
            "answers": answers,
            "report_3layer": rendered["report_3layer"],
            "t3_applicable": rendered["t3_applicable"],
            "atomic_evidence": atomic_ev.model_dump(),
            "gate_report": gate_pre,
            "schema_version": SCHEMA_VERSION,
            "cached": any_cached and attempt == 1,
            "provider": cfg.name,
            "key": last_key,
            "mode": "openai_v5" if cfg.is_paid else "local_openai_v5",
            "simulated": simulated,
            "usage": total_usage,
            "rules": {},
        }

    # 3 次尝试均未通过硬门禁：自动落盘 gate_failed 并回退确定性安全骨架，供 Gate 4 重点人工复核。
    fallback_ev = AtomicEvidence(
        schema_version=SCHEMA_VERSION,
        hazard_type=sample.hazard_type,
        resolution_tier=res_tier,
        policy_role=policy_role,
        visual=None,
        scene_hint="regular",
        diagnostic_tags=["gate_failed_fallback"],
    )
    rendered = renderer.render_v5(
        facts=f,
        evidence=fallback_ev,
        hazard_name=hazard_name,
        triage_status=sample.triage_status,
    )
    gate_failed = gates.evaluate_gate4(None, f, last_errors, MAX_GATE_RETRIES + 1)
    return {
        **prompts.provenance(components, prompts_used),
        "answers": dict(rendered["answers"]),
        "report_3layer": rendered["report_3layer"],
        "t3_applicable": rendered["t3_applicable"],
        "atomic_evidence": fallback_ev.model_dump(),
        "gate_report": gate_failed,
        "schema_version": SCHEMA_VERSION,
        "cached": False,
        "provider": cfg.name,
        "key": last_key,
        "mode": "openai_v5" if cfg.is_paid else "local_openai_v5",
        "simulated": simulated,
        "usage": total_usage,
        "rules": {},
    }


__all__ = [
    "TASKS",
    "call_profile_json",
    "check_grounding",
    "draft",
    "evidence",
    "model_recipe",
    "panel",
    "questions",
    "require_provider",
    "template",
    "validate_answers",
]
