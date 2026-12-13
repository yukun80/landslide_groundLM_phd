import json

from backend import db
from backend.core.annotations import current
from backend.core.instance_engine import source_signature
from backend.core.leakage_audit import audit_scope
from backend.core.llm_providers import check_grounding
from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, SampleRecord
from backend.settings import WORK, digest, file_hash, profile


def checked_snapshot(job: str, parent: str) -> dict:
    with db.connect() as con:
        row = con.execute(
            "select manifest_hash from releases where id=? and job=?", (parent, job)
        ).fetchone()
    if not row:
        raise ValueError("请选择同一批次的 v1 快照")
    folder = WORK / "exports" / parent
    path = folder / "manifest.json"
    if file_hash(path) != row[0]:
        raise ValueError("v1 清单被修改")
    manifest = json.loads(path.read_text())
    snapshot = folder / "lineage.json"
    if file_hash(snapshot) != manifest["sha256"]["lineage.json"]:
        raise ValueError("v1 样本快照被修改")
    return json.loads(snapshot.read_text())


def selection(
    samples: list[SampleRecord],
    mode: str,
    rules: list[dict],
    cases: list[dict],
    baseline: dict,
) -> tuple:
    gold = mode == "benchmark_v2"
    if gold:
        samples = [s for s in samples if s.review.status in ("Approved", "Abstain")]
        if not samples:
            raise ValueError("尚无已核验样本，导出已拦截")
    report = audit_scope({s.id for s in samples}, cases)
    if gold and (not report["reference_samples"] or report["unavailable"]):
        raise ValueError("缺少对照清单，请检查配置")
    if gold and not report["review_gate_passed"]:
        raise ValueError("存在疑似重复或缺少来源证明，金标导出已拦截")
    if not gold and report["leaks"]:
        rejected = report["leaks"]
        samples = [s for s in samples if s.id not in rejected]
        report = audit_scope({s.id for s in samples}, cases)
        report["quarantined"] = rejected
    if not samples:
        raise ValueError("本批全部触发隔离，请查看排查清单")
    rule_map = {r["rule_id"]: r for r in rules}
    case_map = {r["case_id"]: r for r in cases}
    selected_rules = set()
    selected_cases = set()
    for s in samples:
        if gold and (
            s.unit_id not in baseline
            or s.reviewed_hash != s.mask_revision_hash
            or (s.simulated and not profile)
        ):
            raise ValueError("缺少对应 v1 记录或当前版本的人工审核")
        if s.source_signature != source_signature(s) or not all(
            current(s, k)
            for k in ("atomic_facts", "som_preview", "annotations", *s.derived)
        ):
            raise ValueError(f"{s.key} 有过期或缺失内容，请先刷新并核验")
        if s.text_warning:
            raise ValueError(f"{s.key} 文字存在越界警告")
        for key, value in s.cited_rules.items():
            rule = rule_map.get(key)
            if (
                not rule
                or not rule.get("route_reviewed")
                or digest(json.dumps(rule, sort_keys=True)) != value
            ):
                raise ValueError("引用的规则已改变，请重新生成文字并核验")
            selected_rules.add(key)
        if "rag_case_sync" in s.derived:
            key = s.derived["rag_case_sync"].key
            card = case_map.get(key)
            if (
                not card
                or not card.get("route_reviewed")
                or card.get("based_on_mask_hash") != s.mask_revision_hash
                or card.get("revision") != s.basis_revision
            ):
                raise ValueError("案例同步已过期")
            selected_cases.add(key)
    return (
        samples,
        report,
        [rule_map[k] for k in sorted(selected_rules)],
        [case_map[k] for k in sorted(selected_cases)],
    )


def verify_derived(s: SampleRecord, f: AtomicFacts) -> None:
    if s.derived["atomic_facts"].key != digest(f.model_dump_json()) or s.derived[
        "som_preview"
    ].key != digest(panel(s)):
        raise ValueError(f"{s.key} 统计或编号图与审核时不符")
    check_grounding(s.review.answers, f)


def metadata(s: SampleRecord, gold: bool) -> dict:
    tier = (
        "gold"
        if gold
        else (
            "bronze"
            if s.mask_quality_score < 0.6
            or s.needs_review_priority < 4
            or not s.footprint
            else "silver"
        )
    )
    return {
        "sample_id": s.unit_id,
        "image_id": s.id,
        "hazard_type": s.hazard_type,
        "footprint": s.footprint,
        "optical_sha256": s.optical_sha256,
        "source": s.source,
        "source_id": s.source_id,
        "triage_status": s.triage_status,
        "quality_metrics": s.quality_metrics,
        "prompt_template_id": s.prompt_template_id,
        "prompt_template_version": s.prompt_template_version,
        "prompt_hash": s.prompt_hash,
        "prompt_components": s.prompt_components,
        "annotation_tier": tier,
        "mask_source": sorted({o.source for o in s.target_instances}) or ["empty"],
        "replaced_from_raw": s.replaced_from_raw,
        "mask_quality_score": s.mask_quality_score,
        "quality_flags": s.quality_flags,
        "osm_status": s.osm_status,
        "text_pipeline_mode": s.text_pipeline_mode,
        "provider": s.provider,
        "mask_revision_hash": s.mask_revision_hash,
        "derived": {k: v.model_dump() for k, v in s.derived.items()},
        "phash": s.phash,
        "isolation_basis": "coordinates"
        if s.footprint
        else ("source_review" if s.declaration else "pending"),
        "declaration": s.declaration.model_dump() if s.declaration else None,
        "simulation": s.simulated,
        "test_only": bool(profile or s.simulated),
        "confidence_tier": "high" if tier in ("gold", "silver") else "low",
        "source_mask_path": s.source_mask_path,
    }


def capture(s: SampleRecord, history: list[dict]) -> dict:
    return {
        "hash": s.mask_revision_hash,
        "version": s.version,
        "revision": s.basis_revision,
        "answers": s.review.answers,
        "reason": s.review.abstention_type,
        "events": len(history),
        "status": s.review.status,
        "source": s.source,
        "split": s.split,
        "key": s.key,
    }


def diff(baseline: dict, versions: dict, parent: str) -> dict:
    changes = {}
    for sid, version in versions.items():
        old = baseline[sid]
        actions = [
            event["detail"]["action"]
            for event in db.audit(sid.split("--")[0])[old["events"] :]
            if event["action"] == "mask" and "action" in event["detail"]
        ]
        changes[sid] = {
            "mask_deleted": any(a in ("delete", "clear") for a in actions),
            "mask_replaced": "replace" in actions,
            "text_revised": old["answers"] != version["answers"],
            "abstention_corrected": old["reason"] != version["reason"],
            "old_hash": old["hash"],
            "new_hash": version["hash"],
            "actions": actions,
        }
    return {
        "parent": parent,
        "paired_samples": len(changes),
        "not_promoted": sorted(set(baseline) - set(versions)),
        "rates": {
            k: sum(r[k] for r in changes.values()) / len(changes)
            for k in (
                "mask_deleted",
                "mask_replaced",
                "text_revised",
                "abstention_corrected",
            )
        },
        "samples": changes,
        "test_only": bool(profile),
    }
