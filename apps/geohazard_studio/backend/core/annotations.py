"""单张标注观测、v5 原子证据槽位编辑、起草保护与人工审核闭环。"""

import json

from backend import db
from backend.core import (
    numbering,
    prompt_templates,
    quality_gates,
    text_renderer,
)
from backend.core import llm_providers as llm
from backend.core import osm_gis_engine as gis
from backend.core import provider_profiles as profiles
from backend.core.evidence_schema import SCHEMA_VERSION, AtomicEvidence, VisualEvidence
from backend.core.hazard_taxonomy import require
from backend.core.instance_engine import (
    invalidate_all,
    protected_hazards,
    source_signature,
)
from backend.core.leakage_audit import audit_scope
from backend.core.llm_providers import TASKS, check_grounding, draft, model_recipe
from backend.core.quality_triage import eligible
from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, Derived, Review, SampleRecord, operator_name
from backend.settings import WORK, digest, profile, write_json


def ref(s: SampleRecord, key: str = "") -> Derived:
    return Derived(
        based_on_mask_hash=s.mask_revision_hash, revision=s.basis_revision, key=key
    )


def current(s: SampleRecord, name: str) -> bool:
    record = s.derived.get(name)
    return bool(
        record
        and not record.stale
        and record.based_on_mask_hash == s.mask_revision_hash
        and record.revision == s.basis_revision
    )


def observe(s: SampleRecord, *, rebuild: bool = False) -> AtomicFacts:
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件发生改变，请核对后重新导入")
    else:
        pass
    s.numbering_mode = "legacy" if numbering.legacy(s, s.hazard_type) else "sequential"
    f = gis.facts(s)
    key = digest(f.model_dump_json())
    write_json(WORK / "cache" / f"facts-{key}.json", f.model_dump())
    s.derived["atomic_facts"] = ref(s, key)
    s.derived["som_preview"] = ref(
        s, digest(panel(s, rebuild=True) if rebuild else panel(s))
    )
    return f


def update_observations(
    s: SampleRecord,
    *,
    version: int,
    revision: int,
    hazard_type: str,
    mask_revision_hash: str,
    renumber: bool = False,
) -> dict[str, object]:
    if (version, revision, hazard_type, mask_revision_hash) != (
        s.version,
        s.revision,
        s.hazard_type,
        s.mask_revision_hash,
    ):
        raise ValueError("样本、灾种或掩膜已改变，请重新加载")
    else:
        pass
    check_access(s)
    if s.candidate:
        raise ValueError("请先采用或取消候选")
    else:
        pass
    if db.running(s.id):
        raise ValueError("该图正在处理，请稍后重试")
    else:
        pass
    if renumber:
        if not numbering.legacy(s, s.hazard_type) or not numbering.has_gaps(s):
            raise ValueError("当前图已按连续编号显示，请重新加载")
        else:
            pass
        numbering.bind_answers(s)
        s.manual_text = manual(s)
        s.numbering_mode = "sequential"
        s.assessment = {}
    else:
        pass
    keys = ("atomic_facts", "som_preview")
    previous = {k: s.derived.get(k) for k in keys}
    was_valid = all(current(s, k) for k in keys)
    facts = observe(s, rebuild=True)
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件已变化，观测结果未保存")
    else:
        pass
    if renumber or not was_valid or any(previous[k] != s.derived[k] for k in keys):
        for name in ("annotations", "rag_case_sync"):
            if name in s.derived:
                s.derived[name].stale = True
            else:
                pass
        s.assessment.pop("proposal", None)
        db.save(
            s,
            "observe",
            {
                "revision": s.revision,
                "based_on_mask_hash": s.mask_revision_hash,
                "editor": operator_name(),
                "renumber": renumber,
                "numbering": numbering.mapping(s),
                **({"previous_numbering": s.answer_numbers} if renumber else {}),
            },
        )
    else:
        pass
    saved = db.get(s.id)
    if saved.version != s.version or any(
        not current(saved, k) or saved.derived[k] != s.derived[k] for k in keys
    ):
        raise ValueError("记录已变化，请刷新核对")
    else:
        pass
    return {
        "sample": presentation(saved),
        "facts": facts.model_dump(),
    }


def manual(s: SampleRecord) -> bool:
    if s.manual_text is not None:
        return s.manual_text
    else:
        pass
    if not s.review.answers:
        return False
    else:
        pass
    with db.connect() as con:
        last = con.execute(
            """select action,detail from audit where id=? and action in ('draft','review')
        and coalesce(json_extract(detail,'$.hazard_type'),'landslide')=? order by rowid desc limit 1""",
            (s.id, s.hazard_type),
        ).fetchone()
    return (
        not last
        or last[0] == "review"
        or json.loads(last[1]).get("answers") != s.review.answers
    )


def presentation(s: SampleRecord) -> dict[str, object]:
    return {
        **numbering.presentation(s),
        "manual_text": manual(s),
        "mask_state": db.mask_state(s),
        "protected_hazards": sorted(protected_hazards(s)),
        "running": db.running(s.id),
    }


def basis(s: SampleRecord, f: AtomicFacts, rule_ids: list[str] | None = None) -> str:
    del rule_ids
    return digest(
        json.dumps(
            [
                SCHEMA_VERSION,
                s.mask_revision_hash,
                s.basis_revision,
                s.triage_status,
                s.source_signature,
                f.model_dump(),
                prompt_templates.library()[s.hazard_type],
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def blocked(s: SampleRecord) -> bool:
    if not eligible(s) or s.review.status == "Rejected":
        return True
    else:
        return "疑似重复" in s.quality_flags and s.id in audit_scope({s.id})["leaks"]


def access(s: SampleRecord) -> str:
    if blocked(s):
        return "blocked"
    elif s.reviewed_hash or s.review.status in ("Approved", "Abstain"):
        return "verified"
    else:
        return "protect" if manual(s) else "draft"


def check_access(s: SampleRecord) -> str:
    action = access(s)
    if action == "blocked":
        raise ValueError("请先完成隔离审核或确认缺失的掩码、重复及拒绝状态")
    elif action == "verified":
        raise ValueError("已核验，请先显式改为修订中")
    elif db.get(s.id).version != s.version:
        raise ValueError("记录已更新，请刷新")
    else:
        return action


def refresh(
    s: SampleRecord,
    provider: str = "local",
    simulated: bool = False,
    job: str = "",
    maximum: int | None = None,
    rule_ids: list[str] | None = None,
    *,
    confirm_upload: bool = False,
) -> dict[str, object]:
    llm.require_provider(provider)
    if provider != "local" and not simulated:
        cfg = profiles.get_profile(provider)
        if cfg.is_paid and not confirm_upload:
            raise ValueError("请先确认向外部 OpenAI-Compatible 服务发送光学图与提示词")
        else:
            pass
    else:
        pass
    action = check_access(s)
    f = observe(s)
    key = basis(s, f, rule_ids)
    try:
        response = draft(s, f, provider, simulated, job, maximum, rule_ids)
    except ValueError as error:
        if action != "protect":
            s.text_warning = str(error)
            db.save(s, "draft_error", {"message": s.text_warning})
        else:
            pass
        raise
    outcome = finish(s, response, job, key, rule_ids)
    return {**response, "outcome": outcome}


def finish(
    s: SampleRecord,
    response: dict[str, object],
    job: str,
    expected_basis: str,
    rule_ids: list[str] | None,
) -> str:
    action = check_access(s)
    facts = gis.facts(s)
    if (
        source_signature(s) != s.source_signature
        or basis(s, facts, rule_ids) != expected_basis
    ):
        raise ValueError("研判依据已变化，结果未写入")
    else:
        pass
    check_grounding(response["answers"], facts)
    if action == "protect":
        s.manual_text = True
        s.assessment = {
            **s.assessment,
            "proposal": response,
            "basis": expected_basis,
            "rule_ids": rule_ids,
            "job": job,
        }
        db.save(
            s,
            "suggestion",
            {"provider": response["provider"], "job": job, "response": response},
        )
        return "suggested"
    else:
        _write_answers(s, response, job)
        gate_report = response.get("gate_report") or {}
        if isinstance(gate_report, dict) and gate_report.get("review_queue") == "gate_failed":
            return "disputed"
        else:
            return "processed"


def adopt(s: SampleRecord, version: int) -> dict[str, object]:
    item = s.assessment
    if s.version != version or not item.get("proposal") or check_access(s) != "protect":
        raise ValueError("记录已变化或没有可采用的建议")
    else:
        pass
    facts = observe(s)
    if basis(s, facts, item.get("rule_ids")) != item.get("basis"):
        raise ValueError("研判依据已变化，请重新生成")
    else:
        pass
    check_grounding(item["proposal"]["answers"], facts)
    return _write_answers(s, item["proposal"], item["job"], adopted=True)


def update_visual_evidence(
    s: SampleRecord,
    *,
    version: int,
    revision: int,
    visual: VisualEvidence,
    scene: str | None = None,
) -> SampleRecord:
    """人工核对/修正原子视觉槽位后，即时通过门禁并重渲染三段式与 T1-T5 文本。"""
    if (version, revision) != (s.version, s.revision):
        raise ValueError("记录已更新，请刷新后再修改槽位")
    else:
        pass
    check_access(s)
    facts = observe(s)
    res_tier = str(facts.spatial.get("resolution_tier") or "high_res")
    policy_role = str(facts.spatial.get("policy_role") or "dev_and_train")
    validated, vlm_errors = quality_gates.validate_vlm_visual(
        visual.model_dump(), res_tier
    )
    if vlm_errors or validated is None:
        raise ValueError("视觉槽位未通过质量门禁：" + "；".join(vlm_errors))
    else:
        pass
    gate_report = quality_gates.evaluate_gate4(validated, facts, [], 1)
    chosen_scene = scene or str(gate_report["scene_hint"])
    atomic_ev = AtomicEvidence(
        schema_version=SCHEMA_VERSION,
        hazard_type=s.hazard_type,
        resolution_tier=res_tier,
        policy_role=policy_role,
        visual=validated,
        scene_hint=chosen_scene,
        diagnostic_tags=list(gate_report["diagnostic_tags"]),
    )
    hazard_name = require(s.hazard_type)["name"]
    rendered = text_renderer.render_v5(
        facts=facts,
        evidence=atomic_ev,
        hazard_name=hazard_name,
        triage_status=s.triage_status,
    )
    answers = dict(rendered["answers"])
    render_errors = quality_gates.validate_rendered_answers(answers, facts)
    if render_errors:
        raise ValueError("渲染文本未通过门禁：" + "；".join(render_errors))
    else:
        pass
    check_grounding(answers, facts)
    numbering.bind_answers(s)
    s.atomic_evidence = atomic_ev.model_dump()
    s.gate_report = gate_report
    s.text_schema_version = SCHEMA_VERSION
    s.manual_text = True
    s.text_warning = ""
    s.review = s.review.model_copy(
        update={
            "answers": answers,
            "scene": chosen_scene,
            "status": "Edit",
            "abstention_type": None,
        }
    )
    s.derived["annotations"] = ref(s, digest(json.dumps(answers, sort_keys=True)))
    if "rag_case_sync" in s.derived:
        s.derived["rag_case_sync"].stale = True
    else:
        pass
    db.save(
        s,
        "evidence_edit",
        {
            "revision": s.basis_revision,
            "based_on_mask_hash": s.mask_revision_hash,
            "editor": operator_name(),
            "atomic_evidence": s.atomic_evidence,
            "answers": answers,
        },
    )
    return s


def recheck(
    s: SampleRecord, version: int, *, confirmed_numbers: bool = False
) -> SampleRecord:
    if (
        s.version != version
        or check_access(s) != "protect"
        or current(s, "annotations")
    ):
        raise ValueError("仅可重新校对当前版本中过期的人工文字")
    else:
        pass
    required_keys = (
        ("T1", "T2", "T4", "T5") if s.text_schema_version else tuple(TASKS)
    )
    if not all(s.review.answers.get(k, "").strip() for k in required_keys):
        raise ValueError("请先补齐必填任务文本并保存")
    else:
        pass
    if not confirmed_numbers and any(
        numbering.REFERENCE.search(t) for t in s.review.answers.values()
    ):
        raise ValueError("请先逐项核对旧文字引用的实例编号")
    else:
        pass
    facts = observe(s)
    check_grounding(s.review.answers, facts)
    numbering.bind_answers(s)
    s.assessment = {}
    s.manual_text = True
    s.text_warning = ""
    s.review.status = "Edit"
    s.derived["annotations"] = ref(
        s, digest(json.dumps(s.review.answers, sort_keys=True))
    )
    if "rag_case_sync" in s.derived:
        s.derived["rag_case_sync"].stale = True
    else:
        pass
    db.save(
        s,
        "recheck",
        {
            "revision": s.basis_revision,
            "based_on_mask_hash": s.mask_revision_hash,
            "editor": operator_name(),
        },
    )
    return s


def _write_answers(
    s: SampleRecord, response: dict[str, object], job: str, *, adopted: bool = False
) -> dict[str, object]:
    old = s.review.model_dump()
    numbering.bind_answers(s)
    s.manual_text = adopted
    key_val = response.get("key")
    s.assessment = {"key": key_val} if key_val else {}
    if adopted:
        s.assessment["adopted"] = True
    else:
        pass
    gate_report = response.get("gate_report")
    if isinstance(gate_report, dict):
        s.gate_report = gate_report
        if gate_report.get("hard_errors"):
            s.assessment["differences"] = list(gate_report["hard_errors"])
        else:
            pass
    else:
        s.gate_report = None
    atomic_ev = response.get("atomic_evidence")
    if isinstance(atomic_ev, dict):
        s.atomic_evidence = atomic_ev
        scene_hint = atomic_ev.get("scene_hint")
    else:
        s.atomic_evidence = None
        scene_hint = None
    s.text_schema_version = str(response.get("schema_version") or "")
    review_patch: dict[str, object] = {
        "answers": response["answers"],
        "status": "Edit",
        "abstention_type": None,
    }
    if isinstance(scene_hint, str) and scene_hint in (
        "regular",
        "hidden_conflict",
        "negative_confusion",
        "evidence_insufficient",
    ):
        review_patch["scene"] = scene_hint
    else:
        pass
    s.review = s.review.model_copy(update=review_patch)
    s.reviewed_hash = ""
    s.derived["annotations"] = ref(s, str(response.get("key", "")))
    if "rag_case_sync" in s.derived:
        s.derived["rag_case_sync"].stale = True
    else:
        pass
    s.text_pipeline_mode = str(response["mode"])
    s.simulated = s.simulated or bool(response.get("simulated"))
    for field in (
        "prompt_template_id",
        "prompt_template_version",
        "prompt_hash",
        "prompt_components",
    ):
        setattr(s, field, response[field])
    s.generation_job = job
    s.provider = str(response["provider"])
    s.model_recipe = model_recipe(s.provider)
    s.model_recipe["mode"] = s.text_pipeline_mode
    s.cited_rules = {}
    s.text_warning = ""
    db.save(
        s,
        "adopt" if adopted else "draft",
        {
            "revision": s.revision,
            "based_on_mask_hash": s.mask_revision_hash,
            "previous": old,
            "numbering": s.answer_numbers,
            **response,
            **({"editor": operator_name()} if adopted else {}),
        },
    )
    return response


def review(s: SampleRecord, r: Review) -> None:
    r = r.model_copy(update={"reviewer": operator_name(r.reviewer)})
    approved = r.status in ("Approved", "Abstain")
    if approved:
        if not eligible(s):
            raise ValueError("请先完成隔离审核或确认缺失的掩码")
        else:
            pass
        if s.triage_status == "abstain_quality" and (
            r.status != "Abstain" or r.abstention_type != "quality_occlusion"
        ):
            raise ValueError("质量拒答样本必须按质量遮挡拒答")
        else:
            pass
        if s.triage_status == "valid_negative" and r.scene != "negative_confusion":
            raise ValueError("请保留负样本场景")
        else:
            pass
        if s.source_signature != source_signature(s):
            raise ValueError("源文件发生改变，请核对后重新导入")
        else:
            pass
        if s.simulated and not profile:
            raise ValueError("模拟结果仅可在独立测试工作区核验")
        else:
            pass
        required_keys = (
            ("T1", "T2", "T4", "T5") if s.text_schema_version else tuple(TASKS)
        )
        if not all(r.answers.get(k, "").strip() for k in required_keys):
            raise ValueError("请逐项核验必填任务文本")
        else:
            pass
        if any(
            not current(s, k) for k in ("atomic_facts", "som_preview", "annotations")
        ):
            raise ValueError("标注或事实已过期，请先刷新")
        else:
            pass
        numbering.verify_answers(s)
    else:
        pass
    facts = gis.facts(s)
    check_grounding(r.answers, facts)
    if approved and digest(facts.model_dump_json()) != s.derived["atomic_facts"].key:
        raise ValueError("空间事实已改变，请刷新后重新审核")
    else:
        pass
    if approved and digest(panel(s)) != s.derived["som_preview"].key:
        raise ValueError("编号图已改变，请刷新后重新审核")
    else:
        pass
    if "rag_case_sync" in s.derived and (
        r.model_dump(exclude={"reviewer"}) != s.review.model_dump(exclude={"reviewer"})
        or not approved
    ):
        s.derived["rag_case_sync"].stale = True
    else:
        pass
    if approved or r.answers != s.review.answers:
        s.manual_text = True
        s.assessment.pop("proposal", None)
        s.assessment.pop("adopted", None)
    else:
        pass
    if current(s, "annotations") and r.answers:
        numbering.bind_answers(s)
    else:
        pass
    s.review = r
    s.reviewed_hash = s.mask_revision_hash if approved else ""
    if approved:
        s.text_warning = ""
    else:
        pass
    db.save(
        s,
        "review",
        dict(
            r.model_dump(),
            revision=s.basis_revision,
            numbering=s.answer_numbers,
            human_reviewed=approved and not profile,
            test_review=approved and bool(profile),
            based_on_mask_hash=s.mask_revision_hash,
        ),
    )


def set_osm(s: SampleRecord, enabled: bool) -> dict[str, object]:
    if not s.footprint:
        result: dict[str, object] = {"status": "skipped_no_crs"}
    elif not enabled:
        result = {"status": "disabled_by_config"}
    else:
        result = gis.fetch(s)
    if result["status"] != s.osm_status:
        invalidate_all(s, True)
        s.osm_status = str(result["status"])
    else:
        pass
    return result
