"""以只读引用建立公共索引，完整 Studio 视图另列。"""

import json
import math
import re
import tempfile
import uuid
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from rasterio.warp import transform_bounds

from backend import db
from backend.core import leakage_audit
from backend.core.benchmark_exporter import export_package
from backend.core.raster_engine import describe, perceptual_hash
from backend.schemas import BenchmarkExport, SampleRecord
from backend.settings import WORK, file_hash, write_json


class Mapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fields: dict[str, str] = {}
    root: str = ""
    paths: dict[str, str] = {}
    split: str = ""
    bbox_crs: str = "EPSG:4326"


class Merge(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    base: str = Field(min_length=1)
    incoming: str = ""
    job: str = ""
    parent: str = ""
    base_mapping: Mapping = Mapping()
    incoming_mapping: Mapping = Mapping()
    strategy: Literal["skip_existing", "prefer_newer", "quarantine_conflict"] = (
        "quarantine_conflict"
    )
    downgrade: bool = False
    preview: bool = False


def read_index(value: str) -> tuple[Path, list, dict]:
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        path = next(
            (
                path / name
                for name in ("benchmark.jsonl", "benchmark.json")
                if (path / name).is_file()
            ),
            path,
        )
    if not path.is_file() or path.suffix.lower() not in (".json", ".jsonl"):
        raise ValueError(
            "请选择包含 benchmark.jsonl 或 benchmark.json 的目录或清单文件"
        )
    meta = {}
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            rows = data.pop("samples")
            meta = data
        else:
            rows = data
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(r, dict) for r in rows)
    ):
        raise ValueError("清单须含有效记录")
    for name in ("manifest.json", "merge_manifest.json"):
        manifest = path.with_name(name)
        if manifest.is_file():
            manifest_data = json.loads(manifest.read_text())
            expected = manifest_data.get("sha256", {}).get(path.name)
            if expected and expected != file_hash(path):
                raise ValueError("已发布索引摘要不一致，请恢复原始清单")
            meta.update(manifest_data)
    return path, rows, meta


def resolve_path(raw: str, folder: Path, mapping: Mapping) -> str:
    if not raw:
        return ""
    for old, new in sorted(mapping.paths.items(), key=lambda kv: -len(kv[0])):
        if old and Path(raw).is_relative_to(old):
            raw = str(Path(new) / Path(raw).relative_to(old))
            break
    p = Path(raw).expanduser()
    if p.is_absolute():
        return str(p.resolve())
    roots = (
        [Path(mapping.root).expanduser()] if mapping.root else [folder, *folder.parents]
    )
    return str(
        next(
            ((root / p).resolve() for root in roots if (root / p).is_file()),
            (roots[0] / p).resolve(),
        )
    )


def mapped(record: dict, mapping: Mapping) -> dict:
    row = deepcopy(record)
    for key, field in mapping.fields.items():
        value = record
        for part in field.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        row[key] = value
    return row


def normalize(record: dict, path: Path, mapping: Mapping, meta: dict) -> dict:
    row = mapped(record, mapping)
    sid = str(row.get("sample_id") or row.get("id") or "").strip()
    if not sid:
        raise ValueError("缺少 sample_id，请指定字段映射")
    legacy = meta.get("schema_version") == "formal_benchmark_v2" or (
        "gt_facts" in row and "images" in row and "tasks" not in row
    )
    split = (
        row.get("split") or mapping.split or ("development" if legacy else "unknown")
    )
    rgb = (
        row.get("rgb")
        or row.get("image_path")
        or row.get("image")
        or row.get("path")
        or (row.get("raw") or {}).get("RGB")
        or (row.get("images") or [""])[0]
    )
    image = resolve_path(rgb, path.parent, mapping)
    phash = str(row.get("phash") or row.get("pHash") or "").lower()
    image_bounds = None
    tasks = row.get("tasks")
    scene = tasks.get("T6") if isinstance(tasks, dict) else None
    if not isinstance(scene, dict):
        scene = {}
    if (
        image
        and Path(image).is_file()
        and Path(image).suffix.lower() in (".tiff", ".tif")
        and not row.get("window")
        and not scene.get("window")
    ):
        with rasterio.open(image) as dataset:
            if dataset.crs and not dataset.transform.is_identity:
                image_bounds = list(
                    transform_bounds(dataset.crs, "EPSG:4326", *dataset.bounds)
                )
            if not phash:
                sample = SampleRecord(
                    id=sid,
                    key=sid,
                    split=split,
                    source="external",
                    paths={"RGB": image},
                )
                describe(sample)
                phash = sample.phash
    elif not phash and image and Path(image).is_file():
        with Image.open(image) as im:
            phash = perceptual_hash(np.array(im.convert("RGB")))
    if not re.fullmatch("[0-9a-f]{16}", phash):
        raise ValueError("缺少有效的图像指纹或可读原图")
    bounds = row.get("footprint") or scene.get("bbox")
    if not bounds and row.get("bbox") and (row.get("crs") or "bbox" in mapping.fields):
        bounds = list(
            transform_bounds(
                row.get("crs") or mapping.bbox_crs, "EPSG:4326", *row["bbox"]
            )
        )
    bounds = bounds or image_bounds
    if bounds:
        w, s, e, n = map(float, bounds)
        if not all(map(math.isfinite, (w, s, e, n))) or not (
            -180 <= w < e <= 180 and -90 <= s < n <= 90
        ):
            raise ValueError("地理范围须为有效经纬度")
        bounds = [w, s, e, n]
    row.update(
        sample_id=sid,
        image_id=str(row.get("image_id") or sid),
        split=split,
        phash=phash,
        footprint=bounds,
        path=image,
        hazard_type=row.get("hazard_type", "landslide"),
        annotation_tier="development"
        if legacy
        else row.get("annotation_tier", "unknown"),
    )
    if meta.get("test_only"):
        row["test_only"] = True
    row.setdefault("id", sid)
    row.setdefault("origin_index", str(path))
    if not row.get("studio_complete") and (
        legacy or mapping.fields or not row.get("mask_revision_hash")
    ):
        row.setdefault("original_record", record)
    for name in ("valid", "raw_h5"):
        if row.get(name) and isinstance(row[name], str):
            row[name] = resolve_path(row[name], path.parent, mapping)
    if isinstance(row.get("images"), list):
        row["images"] = [
            resolve_path(x, path.parent, mapping) if isinstance(x, str) else x
            for x in row["images"]
        ]
    if row.get("mask") and isinstance(row["mask"], str):
        row["mask"] = resolve_path(row["mask"], path.parent, mapping)
    studio = False
    if "tasks" in row and row.get("mask_revision_hash"):
        try:
            BenchmarkExport.model_validate(row)
        except ValueError:
            pass
        else:
            for key in ("valid_mask", "instances", "som"):
                if row.get(key):
                    row[key] = resolve_path(row[key], path.parent, mapping)
            row["raw"] = {
                k: resolve_path(v, path.parent, mapping) for k, v in row["raw"].items()
            }
            for layer in row.get("layers", {}).values():
                for key in ("view", "valid_mask"):
                    if layer.get(key):
                        layer[key] = resolve_path(layer[key], path.parent, mapping)
            tasks = row["tasks"]
            tasks["T2"]["mask"] = row["mask"]
            if tasks["T3"].get("conditional_mask"):
                tasks["T3"]["conditional_mask"] = resolve_path(
                    tasks["T3"]["conditional_mask"], path.parent, mapping
                )
            for cond in tasks["T3"].get("conditions", []):
                cond["mask"] = resolve_path(cond["mask"], path.parent, mapping)
            assets = [
                row["mask"],
                row["valid_mask"],
                *row["raw"].values(),
                row.get("instances", ""),
            ]
            assets.extend(
                layer[k]
                for layer in row.get("layers", {}).values()
                for k in ("view", "valid_mask")
                if layer.get(k)
            )
            assets.extend(c["mask"] for c in tasks["T3"].get("conditions", []))
            if row.get("som"):
                assets.append(row["som"])
            studio = all(Path(p).is_file() for p in assets) and all(
                row.get("derived", {}).get(k, {}).get("based_on_mask_hash")
                == row["mask_revision_hash"]
                for k in ("atomic_facts", "annotations")
            )
    row["studio_complete"] = studio
    return row


def blocked(row: dict, gold: bool, base: bool = False) -> str:
    if (
        row.get("excluded")
        or row.get("triage_status") in {"quarantined", "excluded_invalid", "excluded"}
        or row.get("status") in {"excluded", "excluded_invalid", "Rejected"}
    ):
        return "excluded"
    basis = row.get("mask_revision_hash")
    if (
        row.get("stale")
        or row.get("based_on_mask_hash", basis) != basis
        or any(
            d.get("stale")
            or d.get("based_on_mask_hash") != basis
            or d.get("revision", row.get("revision")) != row.get("revision")
            for d in row.get("derived", {}).values()
        )
        or (row.get("atomic_facts") or {}).get("based_on_mask_hash", basis) != basis
    ):
        return "stale"
    if gold and not (
        row["annotation_tier"] == "gold"
        and row.get("human_reviewed") is True
        and row.get("status") in ("Approved", "Abstain")
        and not row.get("test_only")
        and not row.get("simulation")
        and not row.get("simulated")
        and (
            row["studio_complete"]
            or (base and "tasks" not in row and row.get("stale") is False)
        )
        and row.get("mode") != "benchmark_v1"
    ):
        return "gold_required"
    return ""


def key(row: dict) -> tuple:
    return row["sample_id"], tuple(sorted(row.get("available_modalities") or []))


def matches_identity(a: dict, b: dict) -> bool:
    return (
        a["image_id"] == b["image_id"]
        and a["phash"] == b["phash"]
        and a["split"] == b["split"]
        and a.get("footprint") == b.get("footprint")
    )


def newer(row: dict, old: dict) -> bool:
    ranks = {"unknown": 0, "bronze": 1, "silver": 2, "gold": 3}
    if ranks.get(row["annotation_tier"], -1) < ranks.get(old["annotation_tier"], 0):
        return False
    if old.get("human_reviewed") and not row.get("human_reviewed"):
        return False
    for field in ("version", "revision"):
        if type(row.get(field)) is int and type(old.get(field)) is int:
            return row[field] > old[field]
    if old.get("updated_at") and row.get("updated_at"):
        try:
            return datetime.fromisoformat(row["updated_at"]) > datetime.fromisoformat(
                old["updated_at"]
            )
        except (TypeError, ValueError):
            return False
    return False


def merge(request: Merge) -> dict:
    if request.preview and request.job:
        with tempfile.TemporaryDirectory(dir=WORK / "cache") as tmp:
            return combine(request, Path(tmp))
    return combine(request)


def combine(request: Merge, temporary: Path | None = None) -> dict:
    if bool(request.incoming) == bool(request.job):
        raise ValueError("请选择一个新增清单或工作区批次")
    base, original, meta = read_index(request.base)
    if request.job:
        from backend.core.batch_runner import status

        if status(request.job)["state"] != "completed":
            raise ValueError("请先完成所选批次")
        release = export_package(
            db.records(request.job),
            "benchmark_v2" if request.parent else "benchmark_v1",
            request.job,
            request.parent,
            temporary=temporary,
        )
        incoming = str((temporary or WORK / "exports") / release["id"])
    else:
        incoming = request.incoming
    other, extra, other_meta = read_index(incoming)
    protected = (
        meta.get("mode") in ("benchmark_v2", "v2", "gold")
        or meta.get("release") == "v2_verified"
        or meta.get("tier") == "gold"
        or meta.get("annotation_tier") == "gold"
        or (
            meta.get("mode") != "benchmark_v1"
            and any(
                row.get("mode") in ("benchmark_v2", "v2", "gold")
                or row.get("annotation_tier") == "gold"
                for row in original
            )
        )
    )
    gold = protected and not request.downgrade
    conflicts = []
    rows = []
    reasons = Counter()

    def conflict(sid, reason, hits=None):
        conflicts.append({"sample_id": sid, "reason": reason, "matches": hits or []})
        reasons[reason] += 1

    for is_base, source, raw, mapping, info in [
        (True, base, original, request.base_mapping, meta),
        (False, other, extra, request.incoming_mapping, other_meta),
    ]:
        for record in raw:
            try:
                row = normalize(record, source, mapping, info)
                reason = blocked(row, gold, is_base)
            except (
                ValueError,
                OSError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
            ) as error:
                if is_base:
                    raise ValueError(f"基座字段或图像无法核查 {error}") from error
                conflict(record.get("id", ""), "invalid_record", [str(error)[:160]])
                continue
            if reason:
                if is_base:
                    raise ValueError(f"基座包含不合格记录 {row['sample_id']} {reason}")
                conflict(row["sample_id"], reason)
                continue
            rows.append(row)
        if is_base:
            size = len(rows)
    signatures = [leakage_audit.comparable(r) for r in rows]
    index = leakage_audit.ReferenceIndex(signatures)
    positions = {id(sig): i for i, sig in enumerate(signatures)}
    selected = {}
    ids = {}
    skipped = []
    replaced = []
    for i, row in enumerate(rows):
        sid = row["sample_id"]
        k = key(row)
        old = selected.get(k)
        hits = {}
        for sig, checks in index.matches(signatures[i]):
            n = positions[id(sig)]
            if n >= i or selected.get(key(rows[n])) != n:
                continue
            if (
                key(rows[n]) != k
                and matches_identity(row, rows[n])
                and (
                    row["hazard_type"] != rows[n]["hazard_type"]
                    or sid == rows[n]["sample_id"]
                )
            ):
                continue
            hits[n] = checks
        for n in ids.get(sid, []):
            if key(rows[n]) == k or not matches_identity(row, rows[n]):
                hits.setdefault(n, []).append("sample_id")
        if hits:
            cross = any(rows[n]["split"] != row["split"] for n in hits)
            if i < size:
                if cross or old is not None:
                    raise ValueError(f"基座内部存在重复编号或跨划分泄漏 {sid}")
            elif not cross and request.strategy == "skip_existing":
                skipped.append(sid)
                continue
            elif (
                not cross
                and request.strategy == "prefer_newer"
                and set(hits) == {old}
                and matches_identity(row, rows[old])
                and newer(row, rows[old])
            ):
                replaced.append(sid)
                ids[sid].remove(old)
            else:
                conflict(
                    sid,
                    "cross_split" if cross else "duplicate",
                    [
                        {"target": rows[n]["sample_id"], "checks": v}
                        for n, v in hits.items()
                    ],
                )
                continue
        selected[k] = i
        ids.setdefault(sid, []).append(i)
    final = [rows[n] for n in selected.values()]
    subset = [row for row in final if row["studio_complete"]]
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    summary = {
        "id": stamp,
        "base": str(base),
        "incoming": str(other),
        "source_scopes": {
            label: {
                k: m[k]
                for k in (
                    "id",
                    "export_scope",
                    "cohort_id",
                    "sampling_seed",
                    "cohort_overlap",
                    "archived_cohort_overlap",
                    "silver_parents",
                )
                if k in m
            }
            for label, m in (("base", meta), ("incoming", other_meta))
        },
        "base_sha256": file_hash(base),
        "incoming_sha256": file_hash(other),
        "strategy": request.strategy,
        "mode": "benchmark_v2" if gold else "benchmark_v1",
        "downgraded": protected and request.downgrade,
        "records": len(final),
        "studio_records": len(subset),
        "added": len(final) - size,
        "replaced": len(replaced),
        "skipped": len(skipped),
        "quarantined": len(conflicts),
        "reasons": dict(reasons),
        "test_only": any(r.get("test_only") or r.get("simulation") for r in final),
        "preview": request.preview,
        "base_mapping": request.base_mapping.model_dump(),
        "incoming_mapping": request.incoming_mapping.model_dump(),
        "job": request.job,
        "parent": request.parent,
        "scope": "本地索引引用原件。开发集不自动升级。保留基座内部原有的同划分记录。",
    }
    if request.preview:
        return summary
    folder = WORK / "merges"
    folder.mkdir(exist_ok=True)
    target = folder / stamp
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        for name, items in [
            ("benchmark", final),
            ("studio_subset", subset),
            ("conflicts", conflicts),
        ]:
            with (stage / f"{name}.jsonl").open("w") as stream:
                for entry in items:
                    stream.write(
                        json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
                    )
        write_json(stage / "benchmark.json", {"samples": final})
        write_json(
            stage / "merge_diff_report.json",
            {
                "base_records": size,
                "new_records": len(extra),
                "added": summary["added"],
                "replaced": replaced,
                "skipped": skipped,
                "conflicts": conflicts,
            },
        )
        write_json(
            stage / "leakage_audit.json",
            {
                "cross_split_blocked": reasons["cross_split"],
                "duplicates": reasons["duplicate"] + len(skipped),
                "missing_location": sum(not r.get("footprint") for r in final),
                "spatial_isolation_verified": False,
            },
        )
        write_json(
            stage / "exclusion_audit_report.json",
            {
                "excluded": reasons["excluded"],
                "reasons": dict(reasons),
                "upstream": {
                    label: json.loads(p.read_text())
                    for label, p in [
                        ("base", base.with_name("exclusion_audit_report.json")),
                        ("incoming", other.with_name("exclusion_audit_report.json")),
                    ]
                    if p.is_file()
                },
            },
        )
        summary["sha256"] = {p.name: file_hash(p) for p in stage.iterdir()}
        write_json(stage / "merge_manifest.json", summary)
        stage.rename(target)
    return dict(summary, output=str(target))
