import json
import shutil
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict

from backend import db
from backend.core import cohort_planner as cohorts
from backend.core import lineage, numbering, text_renderer
from backend.core import quality_triage as qc
from backend.core.evidence_schema import AtomicEvidence
from backend.core.hazard_taxonomy import require
from backend.core.instance_engine import targets, variants
from backend.core.knowledge_pack import bundle_rules
from backend.core.llm_providers import questions, template, validate_answers
from backend.core.osm_gis_engine import (
    build_abstention_manifest,
    facts,
    infer_policy_role,
)
from backend.core.rag_workshop import audit, check_card, load
from backend.core.raster_engine import (
    instance_pixels,
    mask,
    observed,
    png,
    read,
    render,
)
from backend.schemas import AtomicFacts, BenchmarkExport, SampleRecord
from backend.settings import WORK, digest, file_hash, profile, write_json


def subsets(sample: SampleRecord) -> list[list[str]]:
    all_layers = sample.available_modalities
    groups = [["RGB"]]
    if "DEM" in all_layers:
        groups.append(["RGB", "DEM"])
    if "DEM" in all_layers and "InSAR" in all_layers:
        groups.append(["RGB", "DEM", "InSAR"])
    if set(groups[-1]) != set(all_layers):
        groups.append(all_layers)
    return groups


def filtered(f: AtomicFacts, modalities: list[str]) -> AtomicFacts:
    view = f.model_copy(deep=True)
    view.available_modalities = modalities
    view.physical = {k: v for k, v in view.physical.items() if k in modalities}
    view.calibration_modes = {
        layer: (
            view.calibration_modes.get(layer, "none")
            if layer in modalities
            else "none"
        )
        for layer in ("DEM", "InSAR")
    }
    res_tier = str(view.spatial.get("resolution_tier") or "high_res")
    view.abstention_manifest = build_abstention_manifest(
        modalities, view.calibration_modes, view.physical, view.geo, res_tier
    )
    if "InSAR" not in modalities:
        for instance in view.instances:
            instance.pop("insar_mean", None)
    else:
        pass
    return view


def make_tasks(
    f: AtomicFacts, sample: SampleRecord, mask_name: str, folder: Path, full: bool
) -> dict:
    review = sample.review
    name = require(sample.hazard_type)["name"]
    atomic_ev = (
        AtomicEvidence.model_validate(sample.atomic_evidence)
        if sample.atomic_evidence
        else None
    )
    rendered_v5 = text_renderer.render_v5(
        facts=f,
        evidence=atomic_ev,
        hazard_name=name,
        triage_status=sample.triage_status,
    )
    answers = dict(rendered_v5["answers"])
    report_3layer = str(rendered_v5["report_3layer"])
    t3_applicable = bool(rendered_v5["t3_applicable"])
    if full and review.answers and (sample.manual_text or not atomic_ev):
        if sample.mask_revision_hash and any(
            numbering.REFERENCE.search(t) for t in review.answers.values()
        ):
            if not lineage.current(sample, "annotations"):
                raise ValueError("文字中的实例编号待核对，请刷新后再导出")
            numbering.verify_answers(sample)
            for value in review.answers.values():
                numbering.check_references(value, {o["id"] for o in f.instances})
        answers.update(review.answers)
        if answers.get("T5"):
            report_3layer = answers["T5"]
    if sample.triage_status == "abstain_quality":
        msg = "光学影像有效信息不足或存在重度遮挡，无法可靠判别。"
        answers = {k: ("" if k == "T3" else msg) for k in answers}
        t3_applicable = False
    elif sample.triage_status == "valid_negative":
        answers["T1"] = f"经核实，画面内未发现{name}目标。"
        answers["T3"] = ""
        t3_applicable = False
    validate_answers(answers, f.available_modalities, f.physical, f.calibration_modes)
    targets = []
    for row in f.instances:
        road = row.get("relationships", {}).get("road")
        if road and road["distance_m"] < 100:
            targets.append(row["id"])
    condition = None
    conditions = []
    if "road" in f.geo.get("relationships", {}):
        labels = (
            None
            if sample.mask_revision_hash
            else cv2.connectedComponents(mask(sample).astype(np.uint8))[1]
        )
        for distance_m in (50, 100):
            eligible = [
                r
                for r in f.instances
                if r.get("relationships", {})
                .get("road", {})
                .get("distance_m", float("inf"))
                < distance_m
            ]
            variants = [("road", f"距道路小于 {distance_m} 米", eligible)]
            if f.physical.get("InSAR", {}).get("count"):
                variants.append(
                    (
                        "negative",
                        f"距道路小于 {distance_m} 米且有效形变原值均值小于零",
                        [r for r in eligible if r.get("insar_mean", 0) < 0],
                    )
                )
            for prefix, description, objects in variants:
                ids = [r["id"] for r in objects]
                cond_name = f"{sample.unit_id}/{prefix}{distance_m}.png"
                (folder / cond_name).write_bytes(
                    png(
                        (
                            instance_pixels(
                                sample,
                                [
                                    o
                                    for o in numbering.targets(sample)
                                    if o.instance_id in ids
                                ],
                            )
                            if labels is None
                            else np.isin(labels, ids)
                        ).astype(np.uint8)
                        * 255
                    )
                )
                conditions.append(
                    {
                        "prompt": f"分割{description}的标注区域。",
                        "target_ids": ids,
                        "mask": cond_name,
                    }
                )
        condition = sample.unit_id + "/road100.png"
    qa = list(rendered_v5["qa"])
    refusals = list(rendered_v5["refusal_tests"])
    scene_value = (
        review.scene
        if full
        else (
            atomic_ev.scene_hint
            if atomic_ev is not None and "InSAR" in f.available_modalities
            else "regular"
        )
    )
    return {
        "T1": {
            "text": answers["T1"],
            "abstention_type": "quality_occlusion"
            if sample.triage_status == "abstain_quality"
            else review.abstention_type
            if full
            else None,
            "negative": sample.triage_status != "abstain_quality"
            and review.scene == "negative_confusion",
            "refusal_tests": refusals,
        },
        "T2": {
            "evaluate": sample.triage_status != "abstain_quality",
            "text": answers["T2"],
            "mask": mask_name,
            "scene": scene_value,
        },
        "T3": {
            "applicable": t3_applicable,
            "evaluate": sample.triage_status != "abstain_quality" and t3_applicable,
            "text": answers["T3"],
            "target_ids": targets,
            "conditional_mask": condition,
            "conditions": conditions,
        },
        "T4": {"text": answers["T4"], "qa": qa},
        "T5": {"text": answers["T5"], "evidence": f.sample_id},
        "T6": {
            "window": sample.window,
            "bbox": sample.footprint,
            "scene": sample.key,
            "modalities": f.available_modalities,
        },
    }


def export_package(
    samples: list[SampleRecord],
    mode: str,
    job: str = "",
    parent: str = "",
    *,
    temporary: Path | None = None,
    scope: dict | None = None,
    unit_ids: set[str] | None = None,
    enable_modality_dropout: bool | None = None,
    exclude_cross_domain: bool = False,
) -> dict:
    if job:
        with db.connect() as con:
            if con.execute(
                "select 1 from batch_jobs where id=? and json_extract(recipe,'$.refinement_only')=1",
                (job,),
            ).fetchone():
                raise ValueError("精修批次只有掩膜建议，请核对后从工作集或文字批次导出")
    if not samples:
        raise ValueError("无样本可供导出")
    if scope is None:
        for s in samples:
            db.check_quality(s)
    exclusions = qc.report(samples)
    requested = {s.id for s in samples}
    samples = [
        view
        for s in samples
        if qc.eligible(s)
        and (scope is None or s.quality_checked)
        and (
            not exclude_cross_domain
            or infer_policy_role(s) != "cross_domain_eval_only"
        )
        for view in variants(s)
        if unit_ids is None or view.unit_id in unit_ids
    ]
    if not samples:
        raise ValueError("没有可导出的样本，请先处理隔离记录或缺失掩码")
    rules, cases = load("rules"), load("cases")
    if mode == "reviewed":
        samples = [s for s in samples if s.review.status in ("Approved", "Abstain")]
        if not samples:
            raise ValueError("未找到人工核验记录，正式导出已拦截")
    versioned = mode in ("benchmark_v1", "benchmark_v2")
    gold = mode == "benchmark_v2"
    baseline = {}
    if gold:
        baseline = (
            lineage.first_silver({s.unit_id for s in samples}, requested)
            if scope or not parent
            else lineage.checked_snapshot(job, parent)
        )
    versions = {}
    if versioned:
        samples, report, rules, cases = lineage.selection(
            samples,
            mode,
            rules,
            cases,
            baseline,
            strict_training=bool(
                ((scope or {}).get("sampling_plan") or {}).get("guard_training")
            ),
        )
    elif mode == "preview" and all(s.mask_revision_hash for s in samples):
        report = lineage.audit_scope({s.id for s in samples}, cases)
    else:
        report = audit(samples, cases)
    for kind, rows in [("rules", rules), ("cases", cases)]:
        for item in rows:
            check_card(kind, item)
    if mode == "reviewed":
        if not report["spatial_isolation_verified"]:
            raise ValueError("检测到重叠或缺少空间证据，正式导出已拦截")
        if any(not item.get("route_reviewed") for item in rules + cases):
            raise ValueError("知识卡片尚有适用条件待复核")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    target = (temporary or WORK / "exports") / stamp
    target.mkdir()
    dropout_enabled = (
        (not gold) if enable_modality_dropout is None else enable_modality_dropout
    )
    group_splits: dict[str, set[str]] = {}
    optical_splits: dict[str, set[str]] = {}
    views = reviewed_views = 0
    with (
        (target / "benchmark.jsonl").open("w") as stream,
        (target / "benchmark.json").open("w") as collection,
        (target / "sft_training_views.jsonl").open("w") as sft_stream,
    ):
        collection.write('{"samples":[')
        for sample in samples:
            approved = sample.review.status in ("Approved", "Abstain")
            group_splits.setdefault(sample.id, set()).add(sample.split)
            if sample.optical_sha256:
                optical_splits.setdefault(sample.optical_sha256, set()).add(
                    sample.split
                )
            sub = target / sample.unit_id
            sub.mkdir()
            full_facts = facts(sample)
            if versioned:
                lineage.verify_derived(sample, full_facts)
                write_json(
                    sub / "instances.json",
                    [o.model_dump() for o in numbering.targets(sample)],
                )
                (sub / "som.png").write_bytes(lineage.panel(sample))
            (sub / "mask.png").write_bytes(png(mask(sample).astype(np.uint8) * 255))
            (sub / "valid.png").write_bytes(
                png(observed(sample).astype(np.uint8) * 255)
            )
            for m in sample.available_modalities:
                shutil.copyfile(render(sample, m), sub / f"{m}.png")
                valid = read(sample, m)[1] & observed(sample)
                (sub / f"{m}-valid.png").write_bytes(png(valid.astype(np.uint8) * 255))
            history = db.audit(sample.id)
            write_json(sub / "audit.json", history)
            versions[sample.unit_id] = lineage.capture(sample, history)
            policy_role = infer_policy_role(sample)
            diagnostic_tags = list((sample.atomic_evidence or {}).get("diagnostic_tags") or [])
            review_queue = str((sample.gate_report or {}).get("review_queue") or "")
            modality_sets = (
                subsets(sample) if dropout_enabled else [sample.available_modalities]
            )
            for mods in modality_sets:
                full = set(mods) == set(sample.available_modalities)
                view = filtered(full_facts, mods)
                mask_name = sample.unit_id + "/mask.png"
                task_bundle = make_tasks(view, sample, mask_name, target, full)
                report_3layer = str(task_bundle["T5"]["text"])
                row = BenchmarkExport(
                    id=sample.unit_id + "-" + "-".join(mods),
                    source_sample_id=sample.key,
                    split=sample.split,
                    available_modalities=mods,
                    raw={k: sample.paths[k] for k in mods},
                    valid_mask=sample.unit_id + "/valid.png",
                    mask=mask_name,
                    atomic_facts=view,
                    tasks=task_bundle,
                    human_reviewed=full and approved and not (versioned and profile),
                    audit_trail=history
                    if full
                    else [{"action": "derived", "revision": sample.basis_revision}],
                ).model_dump(mode="json")
                row.update(
                    group_id=sample.id,
                    view_type="full" if full else "counterfactual_dropout",
                    policy_role=policy_role,
                    report_3layer=report_3layer,
                    diagnostic_tags=diagnostic_tags,
                    review_queue=review_queue,
                    text_schema_version=sample.text_schema_version,
                    atomic_evidence=sample.atomic_evidence,
                    layers={
                        m: dict(
                            sample.layers[m],
                            valid_mask=f"{sample.unit_id}/{m}-valid.png",
                            view=f"{sample.unit_id}/{m}.png",
                        )
                        for m in mods
                    },
                    crs=sample.crs,
                    transform=sample.affine,
                    source_flip_y=sample.flip_y,
                    validity_sources={
                        key: sample.paths[key]
                        for key in ("valid", "coherent")
                        if key in sample.paths and (key == "valid" or "InSAR" in mods)
                    },
                    revision=sample.basis_revision,
                    render={
                        "insar": "symmetric_p98",
                        "dem": "hillshade_relative_31",
                        "zero": "white",
                    },
                    status=sample.review.status if full else "Pending",
                    mode=mode,
                )
                row.update(
                    instance_numbering=numbering.mapping(sample)
                    if sample.mask_revision_hash
                    else {o["id"]: o["id"] for o in view.instances},
                    hazard_type=sample.hazard_type,
                    triage_status=sample.triage_status,
                )
                if versioned:
                    row.update(lineage.metadata(sample, gold))
                    if not full:
                        row["derived"] = {
                            "atomic_facts": dict(
                                sample.derived["atomic_facts"].model_dump(),
                                key=digest(view.model_dump_json()),
                            ),
                            "annotations": dict(
                                sample.derived["annotations"].model_dump(),
                                key=digest(json.dumps(row["tasks"], sort_keys=True)),
                            ),
                        }
                        if not sample.atomic_evidence:
                            row.update(
                                prompt_template_id="facts",
                                prompt_template_version=1,
                                prompt_components={"facts": 1},
                                prompt_hash=digest(
                                    json.dumps(row["tasks"], sort_keys=True)
                                ),
                            )
                            row["text_pipeline_mode"] = "template"
                            row["provider"] = "local"
                    row["instances"] = sample.unit_id + "/instances.json"
                    row["som"] = sample.unit_id + "/som.png" if full else None
                row["eligible_knowledge"] = {
                    kind: [
                        item[key]
                        for item in collection
                        if (
                            not versioned
                            or item[key] in sample.cited_rules
                            or (
                                "rag_case_sync" in sample.derived
                                and item[key] == sample.derived["rag_case_sync"].key
                            )
                        )
                        and item.get("route_reviewed")
                        and set(item["required_modalities"]) <= set(mods)
                    ]
                    for kind, collection, key in (
                        ("rules", rules, "rule_id"),
                        ("cases", cases, "case_id"),
                    )
                }
                encoded = json.dumps(row, ensure_ascii=False, allow_nan=False)
                stream.write(encoded + "\n")
                collection.write(("," if views else "") + encoded)
                sft_row = {
                    "id": row["id"],
                    "group_id": sample.id,
                    "source_sample_id": sample.key,
                    "source": sample.source,
                    "split": sample.split,
                    "policy_role": policy_role,
                    "view_type": row["view_type"],
                    "available_modalities": mods,
                    "calibration_modes": view.calibration_modes,
                    "abstention_manifest": view.abstention_manifest,
                    "raw": row["raw"],
                    "mask": mask_name,
                    "report_3layer": report_3layer,
                    "t1": task_bundle["T1"]["text"],
                    "t2": task_bundle["T2"]["text"],
                    "t3": task_bundle["T3"]["text"],
                    "t3_applicable": task_bundle["T3"]["applicable"],
                    "t4": task_bundle["T4"]["text"],
                    "t5": task_bundle["T5"]["text"],
                    "qa": task_bundle["T4"]["qa"],
                    "refusal_tests": task_bundle["T1"]["refusal_tests"],
                    "diagnostic_tags": diagnostic_tags,
                    "review_queue": review_queue,
                }
                sft_stream.write(
                    json.dumps(sft_row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                views += 1
                reviewed_views += int(row["human_reviewed"])
        collection.write("]}\n")
    if any(len(splits) > 1 for splits in group_splits.values()) or any(
        len(splits) > 1 for splits in optical_splits.values()
    ):
        raise ValueError("检测到同源或同光学指纹样本跨划分泄漏，导出已拦截")
    write_json(target / "exclusion_audit_report.json", exclusions)
    write_json(target / "leakage_audit.json", report)
    rules = bundle_rules(rules, target, versioned)
    for kind, items in (("rules", rules), ("cases", cases)):
        write_json(target / f"{kind}.json", {kind: items})
    summary = {
        "id": stamp,
        "mode": mode,
        "samples": len(samples),
        "views": views,
        "reviewed_views": reviewed_views,
        "leaks": report["leaks_found"],
        "unverified": len(report["incomplete"]),
        "schema": "studio_v1",
        "raw_files": "local read-only references",
        "download": f"/api/export/{stamp}",
    }
    summary.update(
        issued=datetime.now(UTC).isoformat(),
        export_scope="job" if job else "all_active",
        cohort_id="",
        sampling_seed=None,
    )
    summary.update(scope or {})
    summary.update(distributions(samples))
    if (
        scope
        and scope["export_scope"] == "quota_subset"
        and summary["images"] != scope["sampling_plan"]["target_total"]
    ):
        raise ValueError("导出过程中有效数量已改变，请重新预演")
    if versioned:
        write_json(target / "lineage.json", versions)
        summary.update(
            schema="studio_v2",
            job=job,
            parent=parent,
            release="v2_verified" if gold else "auto_generated_v1",
            test_only=bool(profile or any(s.simulated for s in samples)),
            quarantined=len(report.get("quarantined", {})),
        )
        if gold:
            summary["silver_parents"] = dict(
                Counter(baseline[k].get("release_id", parent) for k in versions)
            )
            write_json(
                target / "v1_to_v2_diff_report.json",
                lineage.diff(baseline, versions, parent),
            )
        with db.connect() as con:
            for s in samples:
                if (
                    con.execute(
                        "select json_extract(record,'$.version') from samples where id=?",
                        (s.id,),
                    ).fetchone()[0]
                    != s.version
                ):
                    raise ValueError("导出期间样本已更新，请重新导出")
    summary["sha256"] = {
        str(p.relative_to(target)): file_hash(p)
        for p in target.rglob("*")
        if p.is_file()
    }
    write_json(target / "manifest.json", summary)
    if temporary:
        return summary
    shutil.make_archive(str(target), "zip", target)
    if mode == "benchmark_v1":
        with db.connect() as con:
            con.execute(
                "insert into releases values(?,?,?)",
                (stamp, job, file_hash(target / "manifest.json")),
            )
            lineage.register_silver(
                con, summary, versions, file_hash(target / "manifest.json")
            )
    return summary


class ScopedExport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["benchmark_v1", "benchmark_v2"] = "benchmark_v1"
    export_scope: Literal["cohort", "all_active", "quota_subset"] = "all_active"
    cohort_id: str = ""
    plan: cohorts.Plan | None = None
    missing_only: bool = False
    preview: bool = False
    enable_modality_dropout: bool | None = None
    exclude_cross_domain: bool = False


def distributions(samples: list[SampleRecord]) -> dict:
    unique = {s.id: s for s in samples}
    splits = Counter(s.split for s in unique.values())
    source_counts = Counter(s.source_id or s.source for s in unique.values())
    overlap = Counter()
    archived = Counter()
    with db.connect() as con:
        for cid, sid, deleted in con.execute(
            "select cohort_id,sid,deleted_at from cohort_members join cohort_plans on id=cohort_id"
        ):
            if sid in unique:
                counts = archived if deleted else overlap
                counts[cid] += 1
    return {
        "images": len(unique),
        "source_distribution": {
            k: {"count": v, "percent": round(100 * v / len(unique), 6)}
            for k, v in source_counts.items()
        },
        "hazard_distribution": dict(Counter(s.hazard_type for s in samples)),
        "modality_distribution": dict(
            Counter("+".join(sorted(s.available_modalities)) for s in unique.values())
        ),
        "split_distribution": dict(splits),
        "split_percent": {
            k: round(100 * splits[k] / len(unique), 6) if unique else 0
            for k in ("train", "val", "test")
        },
        "cohort_overlap": dict(overlap),
        "archived_cohort_overlap": dict(archived),
        "generation_jobs": dict(
            Counter(s.generation_job for s in samples if s.generation_job)
        ),
    }


def scoped(request: ScopedExport) -> dict:
    if (request.export_scope == "cohort") != bool(request.cohort_id) or (
        request.export_scope == "quota_subset"
    ) != bool(request.plan):
        raise ValueError("导出范围与参数不符")
    gold = request.mode == "benchmark_v2"
    if gold and request.missing_only:
        raise ValueError("只补首次银标不能用于金标发布")
    seed = None
    plan = None
    with db.connect() as con:
        con.execute("BEGIN")
        query = "SELECT record FROM samples"
        args = ()
        if request.cohort_id:
            plan = json.loads(db.active_cohort(con, request.cohort_id)["recipe"])
            seed = plan["seed"]
            query += " WHERE id IN (SELECT sid FROM cohort_members WHERE cohort_id=?)"
            args = (request.cohort_id,)
        records = [
            SampleRecord.model_validate_json(r[0])
            for r in con.execute(query + " ORDER BY id", args)
        ]
    requested_count = len(records)
    units = {}
    for s in records:
        if not s.quality_checked or not qc.eligible(s):
            continue
        if (
            request.exclude_cross_domain
            and infer_policy_role(s) == "cross_domain_eval_only"
        ):
            continue
        for code in targets(s):
            if not db.is_complete(s, code, gold):
                continue
            # 预演只读任务摘要，避免重建实例多边形或读取未处理的源图。
            if code == s.hazard_type:
                if any(x.stale for x in s.derived.values()):
                    continue
                view = s
            else:
                state = s.hazard_states[code]
                if any(x["stale"] for x in state["derived"].values()):
                    continue
                view = s.model_copy(
                    update={
                        "hazard_type": code,
                        "generation_job": state.get("generation_job", ""),
                    }
                )
            units[view.unit_id] = view
    first = lineage.first_silver(set(units))
    if request.missing_only:
        units = {k: v for k, v in units.items() if k not in first}
    report = {}
    if request.plan:
        if request.plan.mode != "quota_subset":
            raise ValueError("实时切片须填写配额")
        allowed = {s.id for s in units.values()}
        if gold:
            allowed -= {v.id for k, v in units.items() if k not in first}
            audit = lineage.audit_scope(allowed)
            allowed -= set(audit["incomplete"])
        report, picked = cohorts.select(request.plan, allowed)
        if not report["can_lock"]:
            if request.preview:
                return report
            raise ValueError("可发布样本不足，请检查配额、核验状态或银标缺口")
        chosen = {s["id"] for s in picked}
        units = {k: v for k, v in units.items() if v.id in chosen}
        records = [s for s in records if s.id in chosen]
        seed = request.plan.seed
        plan = request.plan.model_dump(mode="json")
    meta = {
        "export_scope": request.export_scope,
        "cohort_id": request.cohort_id,
        "sampling_seed": seed,
        "sampling_plan": plan,
        "requested_images": requested_count,
        "missing_only": request.missing_only,
        "unchecked": sum(not s.quality_checked for s in records),
    }
    if request.preview:
        return {
            **meta,
            **report,
            **distributions(list(units.values())),
            "missing_silver": len(set(units) - set(first)),
            "tasks": len(units),
        }
    if not units:
        raise ValueError("没有可发布的记录，请检查质检、核验、银标和标注状态")
    if gold and (missing := set(units) - set(first)):
        raise ValueError(f"{len(missing)} 条任务缺首次可信银标，请先选择仅补缺口")
    selected = set(units)
    del units, first
    return export_package(
        records,
        request.mode,
        scope=meta,
        unit_ids=selected,
        enable_modality_dropout=request.enable_modality_dropout,
        exclude_cross_domain=request.exclude_cross_domain,
    )
