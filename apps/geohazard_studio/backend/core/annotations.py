import json

from backend import db
from backend.core import (
    joint_vision,
    local_runtime,
    numbering,
    prompt_templates,
    rag_workshop,
)
from backend.core import llm_providers as llm
from backend.core import osm_gis_engine as gis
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
    s, *, version, revision, hazard_type, mask_revision_hash, renumber=False
):
    if (version, revision, hazard_type, mask_revision_hash) != (
        s.version,
        s.revision,
        s.hazard_type,
        s.mask_revision_hash,
    ):
        raise ValueError("样本、灾种或掩膜已改变，请重新加载")
    check_access(s)
    if s.candidate:
        raise ValueError("请先采用或取消候选")
    if db.running(s.id):
        raise ValueError("该图正在处理，请稍后重试")
    if renumber:
        if not numbering.legacy(s, s.hazard_type) or not numbering.has_gaps(s):
            raise ValueError("当前图已按连续编号显示，请重新加载")
        numbering.bind_answers(s)
        s.manual_text = manual(s)
        s.numbering_mode = "sequential"
        s.assessment = {}
    keys = ("atomic_facts", "som_preview")
    previous = {k: s.derived.get(k) for k in keys}
    was_valid = all(current(s, k) for k in keys)
    facts = observe(s, rebuild=True)
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件已变化，观测结果未保存")
    if renumber or not was_valid or any(previous[k] != s.derived[k] for k in keys):
        for name in ("annotations", "rag_case_sync"):
            if name in s.derived:
                s.derived[name].stale = True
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
    saved = db.get(s.id)
    if saved.version != s.version or any(
        not current(saved, k) or saved.derived[k] != s.derived[k] for k in keys
    ):
        raise ValueError("记录已变化，请刷新核对")
    return {
        "sample": presentation(saved),
        "facts": facts.model_dump(),
    }


def manual(s):
    if s.manual_text is not None:
        return s.manual_text
    if not s.review.answers:
        return False
    # 旧库保守处理。仅当有证据表明当前文字由机器写入且之后没有人工保存，才自动覆盖。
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


def presentation(s: SampleRecord) -> dict:
    """工作台读取、切换灾种和操作后的详情一致，旧记录只读推断人工状态。"""
    return {
        **numbering.presentation(s),
        "manual_text": manual(s),
        "mask_state": db.mask_state(s),
        "protected_hazards": sorted(protected_hazards(s)),
        "running": db.running(s.id),
    }


def basis(s, f, rule_ids):
    info, selected = llm.evidence(s, f, rule_ids)
    return digest(
        json.dumps(
            [
                s.mask_revision_hash,
                s.basis_revision,
                s.triage_status,
                s.source_signature,
                f.model_dump(),
                info,
                [rag_workshop.rule_digest(r) for r in selected],
                prompt_templates.library()[s.hazard_type],
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def blocked(s):
    if not eligible(s) or s.review.status == "Rejected":
        return True
    # 对照图可能已被人工排除，历史标记不能永久冻结有效样本。
    return "疑似重复" in s.quality_flags and s.id in audit_scope({s.id})["leaks"]


def access(s):
    if blocked(s):
        return "blocked"
    if s.reviewed_hash or s.review.status in ("Approved", "Abstain"):
        return "verified"
    return "protect" if manual(s) else "draft"


def check_access(s):
    action = access(s)
    if action == "blocked":
        raise ValueError("请先完成隔离审核或确认缺失的掩码、重复及拒绝状态")
    if action == "verified":
        raise ValueError("已核验，请先显式改为修订中")
    if db.get(s.id).version != s.version:
        raise ValueError("记录已更新，请刷新")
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
) -> dict:
    llm.require_provider(provider)
    if provider == "deepseek_vision" and not simulated and not confirm_upload:
        raise ValueError("请先确认发送图片和提示词")
    action = check_access(s)
    f = observe(s)
    key = basis(s, f, rule_ids)
    try:
        with local_runtime.session():
            if provider == "dual_local" and s.triage_status == "active":
                views = {
                    kind: joint_vision.independent(s, f, kind, simulated, rule_ids)
                    for kind in ("xiaomi", "qwen")
                }
                response = joint_vision.combine(s, f, views, simulated, rule_ids)
            else:
                response = draft(s, f, provider, simulated, job, maximum, rule_ids)
    except ValueError as error:
        if action != "protect":
            s.text_warning = str(error)
            db.save(s, "draft_error", {"message": s.text_warning})
        raise
    outcome = finish(s, response, job, key, rule_ids)
    return {**response, "outcome": outcome}


def finish(s, response, job, expected_basis, rule_ids):
    action = check_access(s)
    facts = gis.facts(s)
    if (
        source_signature(s) != s.source_signature
        or basis(s, facts, rule_ids) != expected_basis
    ):
        raise ValueError("研判依据已变化，结果未写入")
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
    _write_answers(s, response, job)
    return "disputed" if response.get("differences") else "processed"


def adopt(s, version):
    item = s.assessment
    if s.version != version or not item.get("proposal") or check_access(s) != "protect":
        raise ValueError("记录已变化或没有可采用的建议")
    facts = observe(s)
    if basis(s, facts, item.get("rule_ids")) != item.get("basis"):
        raise ValueError("研判依据已变化，请重新生成")
    check_grounding(item["proposal"]["answers"], facts)
    return _write_answers(s, item["proposal"], item["job"], adopted=True)


def recheck(s, version, *, confirmed_numbers=False):
    if (
        s.version != version
        or check_access(s) != "protect"
        or current(s, "annotations")
    ):
        raise ValueError("仅可重新校对当前版本中过期的人工文字")
    if not all(s.review.answers.get(k, "").strip() for k in TASKS):
        raise ValueError("请先补齐 T1～T5 并保存")
    if not confirmed_numbers and any(
        numbering.REFERENCE.search(t) for t in s.review.answers.values()
    ):
        raise ValueError("请先逐项核对旧文字引用的实例编号")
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


def _write_answers(s: SampleRecord, response: dict, job: str, *, adopted=False) -> dict:
    old = s.review.model_dump()
    numbering.bind_answers(s)
    s.manual_text = adopted
    s.assessment = (
        {
            "views": response.get("views", {}),
            "differences": response.get("differences", []),
            "key": response.get("key", ""),
        }
        if response.get("views")
        else {}
    )
    if adopted:
        s.assessment["adopted"] = True
    s.review = s.review.model_copy(
        update={
            "answers": response["answers"],
            "status": "Edit",
            "abstention_type": None,
        }
    )
    s.reviewed_hash = ""
    s.derived["annotations"] = ref(s, response.get("key", ""))
    if "rag_case_sync" in s.derived:
        s.derived["rag_case_sync"].stale = True
    s.text_pipeline_mode = response["mode"]
    s.simulated = s.simulated or bool(response.get("simulated"))
    for field in (
        "prompt_template_id",
        "prompt_template_version",
        "prompt_hash",
        "prompt_components",
    ):
        setattr(s, field, response[field])
    s.generation_job = job
    s.provider = response["provider"]
    s.model_recipe = model_recipe(s.provider)
    s.model_recipe["mode"] = s.text_pipeline_mode
    if response.get("views"):
        s.model_recipe["models"] = {k: v["model"] for k, v in response["views"].items()}
        s.model_recipe["disputed"] = bool(response["differences"])
    s.cited_rules = response.get("rules", {})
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
        if s.triage_status == "abstain_quality" and (
            r.status != "Abstain" or r.abstention_type != "quality_occlusion"
        ):
            raise ValueError("质量拒答样本必须按质量遮挡拒答")
        if s.triage_status == "valid_negative" and r.scene != "negative_confusion":
            raise ValueError("请保留负样本场景")
        if s.source_signature != source_signature(s):
            raise ValueError("源文件发生改变，请核对后重新导入")
        if s.simulated and not profile:
            raise ValueError("模拟结果仅可在独立测试工作区核验")
        if not all(r.answers.get(k, "").strip() for k in TASKS):
            raise ValueError("请逐项核验 T1～T5")
        if any(
            not current(s, k) for k in ("atomic_facts", "som_preview", "annotations")
        ):
            raise ValueError("标注或事实已过期，请先刷新")
        numbering.verify_answers(s)
    facts = gis.facts(s)
    check_grounding(r.answers, facts)
    if approved and digest(facts.model_dump_json()) != s.derived["atomic_facts"].key:
        raise ValueError("空间事实已改变，请刷新后重新审核")
    if approved and digest(panel(s)) != s.derived["som_preview"].key:
        raise ValueError("编号图已改变，请刷新后重新审核")
    if "rag_case_sync" in s.derived and (
        r.model_dump(exclude={"reviewer"}) != s.review.model_dump(exclude={"reviewer"})
        or not approved
    ):
        s.derived["rag_case_sync"].stale = True
    if approved or r.answers != s.review.answers:
        s.manual_text = True
        s.assessment.pop("proposal", None)
        s.assessment.pop("adopted", None)
    if current(s, "annotations") and r.answers:
        numbering.bind_answers(s)
    s.review = r
    s.reviewed_hash = s.mask_revision_hash if approved else ""
    if approved:
        s.text_warning = ""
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


def set_osm(s: SampleRecord, enabled: bool) -> dict:
    if not s.footprint:
        result = {"status": "skipped_no_crs"}
    elif not enabled:
        result = {"status": "disabled_by_config"}
    else:
        result = gis.fetch(s)
    if result["status"] != s.osm_status:
        invalidate_all(s, True)
        s.osm_status = result["status"]
    return result
