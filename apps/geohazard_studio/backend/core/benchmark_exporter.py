import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from backend import db
from backend.core.llm_providers import questions, template, validate_answers
from backend.core.osm_gis_engine import facts
from backend.core.rag_workshop import audit, check_card, load
from backend.core.raster_engine import mask, observed, png, read, render
from backend.schemas import AtomicFacts, BenchmarkExport, SampleRecord
from backend.settings import WORK, digest, write_json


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
    if "InSAR" not in modalities:
        for instance in view.instances:
            instance.pop("insar_mean", None)
    return view


def make_tasks(
    f: AtomicFacts, sample: SampleRecord, mask_name: str, folder: Path, full: bool
) -> dict:
    review = sample.review
    answers = template(f)
    if full:
        answers.update(review.answers)
    validate_answers(answers, f.available_modalities, f.physical)
    targets = []
    for row in f.instances:
        road = row.get("relationships", {}).get("road")
        if road and road["distance_m"] < 100:
            targets.append(row["id"])
    condition = None
    conditions = []
    if "road" in f.geo.get("relationships", {}):
        labels = cv2.connectedComponents(mask(sample).astype(np.uint8))[1]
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
                name = f"{sample.id}/{prefix}{distance_m}.png"
                (folder / name).write_bytes(
                    png(np.isin(labels, ids).astype(np.uint8) * 255)
                )
                conditions.append(
                    {
                        "prompt": f"分割{description}的标注区域。",
                        "target_ids": ids,
                        "mask": name,
                    }
                )
        condition = sample.id + "/road100.png"
    qa = []
    for m, values in f.physical.items():
        if values.get("count"):
            qa.append(
                {
                    "question": f"掩码内 {m} 原值均值是多少？",
                    "answer": values["mean"],
                    "unit": values["unit"],
                    "evidence": "physical." + m + ".mean",
                }
            )
            if values.get("slope_deg", {}).get("count"):
                qa.append(
                    {
                        "question": "掩码内平均坡度是多少度？",
                        "answer": values["slope_deg"]["mean"],
                    }
                )
    for layer, rel in f.geo.get("relationships", {}).items():
        qa.append(
            {
                "question": f"最近的 {layer} 距离多少米？",
                "answer": rel["distance_m"],
                "within_m": rel["within_m"],
            }
        )
    return {
        "T1": {
            "text": answers["T1"],
            "abstention_type": review.abstention_type if full else None,
            "negative": review.scene == "negative_confusion",
            "refusal_tests": questions(f.available_modalities, f.physical),
        },
        "T2": {
            "text": answers["T2"],
            "mask": mask_name,
            "scene": review.scene if full else "pending",
        },
        "T3": {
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


def export_package(samples: list[SampleRecord], mode: str) -> dict:
    if not samples:
        raise ValueError("无样本可供导出")
    rules, cases = load("rules"), load("cases")
    if mode == "reviewed":
        samples = [s for s in samples if s.review.status in ("Approved", "Abstain")]
        if not samples:
            raise ValueError("未找到人工核验记录，正式导出已拦截")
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
    target = WORK / "exports" / stamp
    target.mkdir()
    rows = []
    for sample in samples:
        approved = sample.review.status in ("Approved", "Abstain")

        sub = target / sample.id
        sub.mkdir()
        full_facts = facts(sample)
        (sub / "mask.png").write_bytes(png(mask(sample).astype(np.uint8) * 255))
        (sub / "valid.png").write_bytes(png(observed(sample).astype(np.uint8) * 255))
        for m in sample.available_modalities:
            shutil.copyfile(render(sample, m), sub / f"{m}.png")
            valid = read(sample, m)[1] & observed(sample)
            (sub / f"{m}-valid.png").write_bytes(png(valid.astype(np.uint8) * 255))
        history = db.audit(sample.id)
        write_json(sub / "audit.json", history)
        for mods in subsets(sample):
            full = set(mods) == set(sample.available_modalities)
            view = filtered(full_facts, mods)
            mask_name = sample.id + "/mask.png"
            row = BenchmarkExport(
                id=sample.id + "-" + "-".join(mods),
                source_sample_id=sample.key,
                split=sample.split,
                available_modalities=mods,
                raw={k: sample.paths[k] for k in mods},
                valid_mask=sample.id + "/valid.png",
                mask=mask_name,
                atomic_facts=view,
                tasks=make_tasks(view, sample, mask_name, target, full),
                human_reviewed=full and approved,
                audit_trail=history
                if full
                else [{"action": "derived", "revision": sample.revision}],
            ).model_dump(mode="json")
            row.update(
                layers={
                    m: dict(
                        sample.layers[m],
                        valid_mask=f"{sample.id}/{m}-valid.png",
                        view=f"{sample.id}/{m}.png",
                    )
                    for m in mods
                },
                crs=sample.crs,
                transform=sample.affine,
                source_flip_y=sample.flip_y,
                revision=sample.revision,
                render={
                    "insar": "symmetric_p98",
                    "dem": "hillshade_relative_31",
                    "zero": "white",
                },
                status=sample.review.status if full else "Pending",
                mode=mode,
            )
            row["eligible_knowledge"] = {
                kind: [
                    item[key]
                    for item in collection
                    if item.get("route_reviewed")
                    and set(item["required_modalities"]) <= set(mods)
                ]
                for kind, collection, key in (
                    ("rules", rules, "rule_id"),
                    ("cases", cases, "case_id"),
                )
            }
            rows.append(row)
    if not rows:
        raise ValueError("尚无已审核样本")
    with (target / "benchmark.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(target / "benchmark.json", {"samples": rows})
    write_json(target / "leakage_audit.json", report)
    for kind, items in (("rules", rules), ("cases", cases)):
        write_json(target / f"{kind}.json", {kind: items})
    summary = {
        "id": stamp,
        "mode": mode,
        "samples": len(samples),
        "views": len(rows),
        "reviewed_views": sum(r["human_reviewed"] for r in rows),
        "leaks": report["leaks_found"],
        "unverified": len(report["incomplete"]),
        "schema": "studio_v1",
        "raw_files": "local read-only references",
        "download": f"/api/export/{stamp}",
    }
    summary["sha256"] = {
        str(p.relative_to(target)): digest(p.read_bytes())
        for p in target.rglob("*")
        if p.is_file()
    }
    write_json(target / "manifest.json", summary)
    shutil.make_archive(str(target), "zip", target)
    return summary
