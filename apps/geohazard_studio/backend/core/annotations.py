from backend import db
from backend.core import local_runtime
from backend.core import osm_gis_engine as gis
from backend.core.instance_engine import invalidate_all, source_signature
from backend.core.llm_providers import TASKS, check_grounding, draft, model_recipe
from backend.core.quality_triage import eligible
from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, Derived, Review, SampleRecord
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


def observe(s: SampleRecord) -> AtomicFacts:
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件发生改变，请核对后重新导入")
    f = gis.facts(s)
    key = digest(f.model_dump_json())
    write_json(WORK / "cache" / f"facts-{key}.json", f.model_dump())
    s.derived["atomic_facts"] = ref(s, key)
    s.derived["som_preview"] = ref(s, digest(panel(s)))
    return f


def refresh(
    s: SampleRecord,
    provider: str = "local",
    simulated: bool = False,
    job: str = "",
    maximum: int | None = None,
    rule_ids: list[str] | None = None,
) -> dict:
    if not eligible(s):
        raise ValueError("请先完成隔离审核或确认缺失的掩码")
    f = observe(s)
    try:
        with local_runtime.session():
            response = draft(s, f, provider, simulated, job, maximum, rule_ids)
    except ValueError as error:
        s.text_warning = str(error)
        db.save(s, "draft_error", {"message": s.text_warning})
        raise
    return apply_draft(s, response, job)


def apply_draft(s: SampleRecord, response: dict, job: str = "") -> dict:
    check_grounding(response["answers"], gis.facts(s))
    old = s.review.model_dump()
    s.manual_text = False
    s.assessment = (
        {
            "views": response.get("views", {}),
            "differences": response.get("differences", []),
            "key": response.get("key", ""),
        }
        if response.get("views")
        else {}
    )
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
        "draft",
        {
            "revision": s.revision,
            "based_on_mask_hash": s.mask_revision_hash,
            "previous": old,
            **response,
        },
    )
    return response


def review(s: SampleRecord, r: Review) -> None:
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
    facts = gis.facts(s)
    check_grounding(r.answers, facts)
    if approved and digest(facts.model_dump_json()) != s.derived["atomic_facts"].key:
        raise ValueError("空间事实已改变，请刷新后重新审核")
    if "rag_case_sync" in s.derived and (r != s.review or not approved):
        s.derived["rag_case_sync"].stale = True
    if approved or r.answers != s.review.answers:
        s.manual_text = True
    if approved:
        s.assessment.pop("proposal", None)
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
