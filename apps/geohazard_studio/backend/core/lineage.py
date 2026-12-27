import json

from backend import db
from backend.core import numbering
from backend.core.annotations import current
from backend.core.instance_engine import source_signature
from backend.core.leakage_audit import audit_scope
from backend.core.llm_providers import check_grounding
from backend.core.rag_workshop import rule_digest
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
    return {
        key: dict(data, release_id=parent, job=job)
        for key, data in json.loads(snapshot.read_text()).items()
    }


def selection(
    samples: list[SampleRecord],
    mode: str,
    rules: list[dict],
    cases: list[dict],
    baseline: dict,
    strict_training: bool = False,
) -> tuple:
    gold = mode == "benchmark_v2"
    if gold:
        samples = [s for s in samples if s.review.status in ("Approved", "Abstain")]
        if not samples:
            raise ValueError("尚无已核验样本，导出已拦截")
    report = audit_scope(
        {s.id for s in samples}, cases, strict_training=strict_training
    )
    if gold and (not report["reference_samples"] or report["unavailable"]):
        raise ValueError("缺少对照清单，请检查配置")
    if gold and not report["review_gate_passed"]:
        raise ValueError("存在疑似重复或缺少来源证明，金标导出已拦截")
    if not gold and report["leaks"]:
        rejected = report["leaks"]
        samples = [s for s in samples if s.id not in rejected]
        report = audit_scope(
            {s.id for s in samples}, cases, strict_training=strict_training
        )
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
            or baseline[s.unit_id].get("split") != s.split
            or baseline[s.unit_id].get("optical_sha256", s.optical_sha256)
            != s.optical_sha256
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
            if not rule or not rule.get("route_reviewed") or rule_digest(rule) != value:
                raise ValueError("引用的规则已改变，请重新生成文字并核验")
            selected_rules.add(key)
        if "rag_case_sync" in s.derived:
            key = s.derived["rag_case_sync"].key
            card = case_map.get(key)
            if (
                not card
                or not card.get("route_reviewed")
                or card.get("based_on_mask_hash") != s.mask_revision_hash
                or not numbering.case_matches(s, card)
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
    numbering.verify_answers(s)
    if [obj["id"] for obj in f.instances] != list(numbering.mapping(s)):
        raise ValueError("导出实例与图上编号不一致")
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
        "mask_confirmation": {
            **s.mask_confirmation,
            "instances": [
                n
                for n, internal in numbering.mapping(s).items()
                if internal in s.mask_confirmation.get("instances", [])
            ],
        }
        if s.mask_confirmation
        else {},
        "mask_quality_score": s.mask_quality_score,
        "quality_flags": s.quality_flags,
        "osm_status": s.osm_status,
        "text_pipeline_mode": s.text_pipeline_mode,
        "text_schema_version": s.text_schema_version,
        "provider": s.provider,
        "model_recipe": s.model_recipe,
        "generation_job": s.generation_job,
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
        "instance_numbering": numbering.mapping(s),
        "image_id": s.id,
        "optical_sha256": s.optical_sha256,
        "hazard_type": s.hazard_type,
        "provider": s.provider,
        "model_recipe": s.model_recipe,
        "generation_job": s.generation_job,
        "text_pipeline_mode": s.text_pipeline_mode,
        "text_schema_version": s.text_schema_version,
        "atomic_evidence": s.atomic_evidence,
        "prompt_template_id": s.prompt_template_id,
        "prompt_template_version": s.prompt_template_version,
        "prompt_components": s.prompt_components,
        "prompt_hash": s.prompt_hash,
        "mask_source": sorted({item.source for item in s.target_instances}),
        "replaced_from_raw": s.replaced_from_raw,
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
        code = version.get("hazard_type", "landslide")
        actions = [
            event["detail"]["action"]
            for event in db.audit(sid.split("--")[0])[old["events"] :]
            if event["action"] == "mask"
            and "action" in event["detail"]
            and code
            in event["detail"].get(
                "affected_hazards", [event["detail"].get("hazard_type", code)]
            )
        ]
        changes[sid] = {
            "mask_deleted": any(a in ("delete", "clear") for a in actions),
            "mask_replaced": "replace" in actions,
            "text_revised": old["answers"] != version["answers"],
            "abstention_corrected": old["reason"] != version["reason"],
            "silver_release": old.get("release_id", parent),
            "silver_batch": old.get("job") or old.get("release_id", parent),
            "generation_job": old.get("generation_job", ""),
            "silver_prompt_hash": old.get("prompt_hash", ""),
            "old_hash": old["hash"],
            "new_hash": version["hash"],
            "actions": actions,
        }
    return {
        "parent": parent,
        "paired_samples": len(changes),
        **group_stats(baseline, changes),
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


def register_silver(con, summary: dict, versions: dict, manifest_hash: str) -> None:
    """首次可信记录不可被重复导出覆盖。测试库与真实发布分开。"""
    if (
        summary.get("mode") != "benchmark_v1"
        or summary.get("release") != "auto_generated_v1"
    ):
        return
    test = int(bool(summary.get("test_only")))
    for unit, record in versions.items():
        payload = json.dumps(
            dict(
                record,
                manifest_hash=manifest_hash,
                release_id=summary["id"],
                job=summary.get("job", ""),
                cohort_id=summary.get("cohort_id", ""),
            ),
            sort_keys=True,
            ensure_ascii=False,
        )
        con.execute(
            "INSERT OR IGNORE INTO silver_lineage VALUES (?,?,?,?,?,?,?)",
            (
                unit,
                test,
                summary["id"],
                summary.get("job", ""),
                summary.get("issued", summary["id"]),
                payload,
                digest(json.dumps([unit, test, payload])),
            ),
        )


def migrate_releases(con) -> None:
    for stamp, job, checksum in con.execute(
        "SELECT id,job,manifest_hash FROM releases ORDER BY rowid"
    ):
        folder = WORK / "exports" / stamp
        try:
            if (
                not folder.resolve().is_relative_to((WORK / "exports").resolve())
                or file_hash(folder / "manifest.json") != checksum
            ):
                continue
            summary = json.loads((folder / "manifest.json").read_text())
            if (
                summary["id"] != stamp
                or summary["job"] != job
                or summary.get("test_only") != bool(profile)
            ):
                continue
            if any(
                file_hash(folder / name) != summary["sha256"][name]
                for name in ("lineage.json", "benchmark.jsonl")
            ):
                continue
            versions = json.loads((folder / "lineage.json").read_text())
            with (folder / "benchmark.jsonl").open() as stream:
                for line in stream:
                    row = json.loads(line)
                    sid = row["sample_id"]
                    if row.get("som"):
                        versions[sid].update(
                            {
                                k: row.get(k)
                                for k in (
                                    "hazard_type",
                                    "provider",
                                    "text_pipeline_mode",
                                    "prompt_template_id",
                                    "prompt_template_version",
                                    "prompt_components",
                                    "prompt_hash",
                                    "image_id",
                                    "optical_sha256",
                                )
                            }
                        )
            register_silver(con, summary, versions, checksum)
        except (OSError, KeyError, ValueError, TypeError):
            # 无法核实的旧版本只能另行补发。
            continue


def first_silver(units: set[str], images: set[str] | None = None) -> dict:
    result = {}
    with db.connect() as con:
        for row in con.execute(
            "SELECT * FROM silver_lineage WHERE test_only=?", (int(bool(profile)),)
        ):
            unit = row["unit_id"]
            if unit not in units and (
                not images or unit.split("--", 1)[0] not in images
            ):
                continue
            if row["checksum"] != digest(
                json.dumps([unit, row["test_only"], row["snapshot"]])
            ):
                raise ValueError(f"银标摘要已被修改 {unit}")
            result[unit] = json.loads(row["snapshot"])
    return result


def group_stats(baseline: dict, changes: dict) -> dict:
    groups = {
        k: {}
        for k in (
            "by_release",
            "by_batch",
            "by_prompt",
            "by_model",
            "by_batch_prompt_model",
        )
    }
    for key, entry in baseline.items():
        batch = entry.get("job") or entry.get("release_id") or "unknown"
        model = json.dumps(
            entry.get("model_recipe")
            or {
                "provider": entry.get("provider", "unknown"),
                "mode": entry.get("text_pipeline_mode", "unknown"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        prompt = json.dumps(
            entry.get("prompt_components")
            or {
                entry.get("prompt_template_id") or "unknown": entry.get(
                    "prompt_template_version"
                )
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for grouping, label in zip(
            groups,
            (
                entry.get("release_id") or "unknown",
                batch,
                prompt,
                model,
                json.dumps([batch, prompt, model], ensure_ascii=False),
            ),
        ):
            item = groups[grouping].setdefault(
                label,
                {"total": 0, "paired_samples": 0, "not_promoted": 0, "counts": {}},
            )
            item["total"] += 1
            if key not in changes:
                item["not_promoted"] += 1
                continue
            item["paired_samples"] += 1
            for field in (
                "mask_deleted",
                "mask_replaced",
                "text_revised",
                "abstention_corrected",
            ):
                item["counts"][field] = item["counts"].get(field, 0) + int(
                    changes[key][field]
                )
    for group in groups.values():
        for item in group.values():
            item["rates"] = {
                k: n / item["paired_samples"] for k, n in item["counts"].items()
            }
    return groups
