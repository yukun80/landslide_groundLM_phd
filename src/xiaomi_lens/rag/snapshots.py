"""仅从已发布清单或本机只读查询取数。预测输入不携带标注。"""
from __future__ import annotations

import http.client
import json
import random
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from affine import Affine
from PIL import Image

from .observations import AUXILIARIES, Layer, align, array_sha, file_sha, fingerprint, optical_view, read_layer

WORKSPACE = Path("apps/geohazard_studio/workspace")
HISTORICAL = Path("datasets/formal_benchmark_v2/benchmark.json")


def inside(folder: Path, relative: str) -> Path:
    path = (folder / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f"附件路径越界或缺失 {relative}")
    return path


def verify_files(folder: Path, manifest: dict, required: set[str]) -> None:
    hashes = manifest["sha256"]
    if not required.issubset(hashes):
        raise ValueError("清单未覆盖必需文件")
    for relative, digest in hashes.items():
        if file_sha(inside(folder, relative)) != digest:
            raise ValueError(f"校验失败 {relative}")


def studio_get(route: str) -> list | dict:
    if not (route == "cohorts" or route.startswith(("samples?", "samples/"))):
        raise ValueError("仅允许样本和工作集查询")
    connection = http.client.HTTPConnection("127.0.0.1", 8765, timeout=15)
    try:
        connection.request("GET", "/api/" + route)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"本机查询失败 {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


def membership(cohort: str, requests: set[tuple[str, str]]) -> dict:
    found = {}
    for source, split in sorted(requests):
        query = urlencode(dict(cohort_id=cohort, source=source, split=split, hazard="landslide",
                               page_size=40, drafting="template", sort="created"))
        for record in studio_get("samples?" + query)["items"]:
            if record["triage_status"] in ("active", "valid_negative", "abstain_quality"):
                found[record["id"]] = (record["key"], record["version"], record["revision"])
    return found


def read_release(folder: Path, *, accepted_cohorts: set[str] | None = None) -> tuple[dict, list[dict]]:
    manifest = json.loads((folder / "manifest.json").read_text())
    modes = {"benchmark_v2": "v2_verified", "benchmark_v1": "auto_generated_v1"}
    mode = manifest["mode"]
    if (mode not in modes or manifest.get("release") != modes[mode] or manifest.get("test_only") is not False
            or (accepted_cohorts is not None and manifest.get("cohort_id") not in accepted_cohorts)):
        raise ValueError("发布类型、工作集或测试标记不合规")
    verify_files(folder, manifest, {"benchmark.json", "benchmark.jsonl", "lineage.json", "leakage_audit.json"})
    lineage = json.loads((folder / "lineage.json").read_text())
    audit = json.loads((folder / "leakage_audit.json").read_text())
    if audit.get("leaks_found") != 0 or manifest.get("leaks") != 0:
        raise ValueError("导出隔离检查不通过")
    rows = json.loads((folder / "benchmark.json").read_text())["samples"]
    if (rows != [json.loads(line) for line in (folder / "benchmark.jsonl").read_text().splitlines()]
            or len(rows) != manifest["views"] or len(lineage) != manifest["samples"]
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("两份清单、版本或数量不一致")
    grouped = {}
    for row in rows:
        if (row["hazard_type"] != "landslide" or row.get("simulation") or row.get("test_only")
                or row["split"] not in ("train","val","dev") or row.get("status") == "Rejected"
                or row["triage_status"] not in ("active","valid_negative","abstain_quality")
                or row["source"] not in ("mm-dataset","multimodal-landslide-dataset","GDCLD","LMHLD")):
            continue
        image = row["image_id"]
        version = lineage.get(row["id"].split("-RGB")[0], lineage.get(image, {}))
        if (not version or version.get("revision") != row["revision"]
                or version.get("optical_sha256") != row["optical_sha256"]
                or version.get("key") != row["source_sample_id"] or version.get("split") != row["split"]
                or version.get("source") != row["source"] or version.get("hazard_type") != "landslide"):
            raise ValueError("原图来源或版本不一致")
        if mode == "benchmark_v2" and not (row.get("human_reviewed") and row["status"] in ("Approved", "Abstain")):
            continue
        window = row["tasks"]["T6"].get("window")
        key = (row["source_sample_id"], row["hazard_type"], tuple(window or []), row["revision"])
        if key in grouped and len(grouped[key]["paths"]) >= len(row["raw"]):
            continue
        paths = {}
        layers = {}
        for name, raw in row["raw"].items():
            if name not in ("RGB", *AUXILIARIES) or name not in row["available_modalities"]:
                continue
            source = Path(raw)
            if not source.is_file():
                continue
            layer = row["layers"][name]
            validity = layer["valid_mask"]
            if validity not in manifest["sha256"]:
                raise ValueError("有效区未校验")
            layers[name] = {k:layer.get(k) for k in ("unit","direction","scale","track","nodata")}
            layers[name]["valid_path"] = str(inside(folder, validity))
            paths[name] = str(source)
        if "RGB" not in paths:
            continue
        # 只构造明确列举的字段，不传入审核、目标、统计或答案。
        grouped[key] = dict(image_id=image, version=version["version"], revision=row["revision"],
                            source=row["source"], split=row["split"], key=row["source_sample_id"],
                            sha=row["optical_sha256"], phash=row.get("phash"), paths=paths, layers=layers, window=window,
                            validity_sources=row.get("validity_sources", {}), flip=row["source_flip_y"],
                            transform=row["transform"], crs=row["crs"], footprint=row.get("footprint"),
                            event=None, release=manifest["id"], tier="人工核验" if row["human_reviewed"] else "自动起草，未核验",
                            triage=row["triage_status"], package=str(folder), reference=row["mask"])
    summary = {k:manifest[k] for k in ("id","mode","cohort_id","release","test_only","samples","views")}
    summary.update(sha256=file_sha(folder/"manifest.json"), spatial_verified=audit["spatial_isolation_verified"])
    return summary, list(grouped.values())


def choose(rows: list[dict], limit: int, seed: int) -> list[dict]:
    ordered = sorted(rows, key=lambda r:r["image_id"])
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda r:(-len(r["paths"]),r["split"]!="val"))
    chosen = []
    for tag in ("active","valid_negative","abstain_quality"):
        first = next((r for r in ordered if r["triage"] == tag), None)
        if first:
            chosen.append(first)
    chosen.extend(r for r in ordered if r not in chosen)
    unique = {}
    for row in chosen:
        unique.setdefault(row["sha"], row)
    return list(unique.values())[:limit]


def snapshot_layers(sample: dict, allowed: tuple[str, ...]) -> dict[str, Layer]:
    selected = {}
    for name in ("RGB", *AUXILIARIES):
        if name not in allowed or name not in sample["paths"]:
            continue
        spec = sample["layers"][name]
        raw = Path(sample["paths"][name])
        if "files" in sample and file_sha(raw) != sample["files"][name]:
            raise ValueError(f"原图内容已变更 {name}")
        if name in sample.get("valid_files",{}) and file_sha(spec["valid_path"])!=sample["valid_files"][name]:
            raise ValueError("有效区文件已变更")
        fills = tuple(v for v in (spec.get("nodata"),) if v is not None)
        if name in ("DEM","InSAR") and sample["source"] == "mm-dataset":
            fills += (-9999, -32768)
        layer = read_layer(raw, window=sample["window"], flip_y=sample["flip"], fills=fills,
                           valid_path=spec.get("valid_path"), unit=spec.get("unit"),
                           direction=spec.get("direction"), scale=spec.get("scale"))
        if name == "RGB":
            if sample["crs"] and (layer.crs != sample["crs"] or not layer.transform.almost_equals(
                    Affine(*sample["transform"]), precision=1e-9)):
                raise ValueError("光学原图网格与导出不符")
            if sample.get("split")!="dev" or raw.suffix.lower() not in (".jpg",".png"):
                layer.values = optical_view(layer)
            if array_sha(layer.values) != sample["sha"]:
                raise ValueError("光学显示像素与发布指纹不符")
        else:
            layer = align(layer, selected["RGB"])
        for flag in (("valid",) if name == "RGB" else ("coherent",) if name == "InSAR" else ()):
            if flag in sample.get("validity_sources", {}):
                if flag in sample.get("validity_files",{}) and file_sha(sample["validity_sources"][flag])!=sample["validity_files"][flag]:
                    raise ValueError("外部有效区文件已变更")
                valid = read_layer(sample["validity_sources"][flag], window=sample["window"], flip_y=sample["flip"])
                if valid.valid_mask.shape != layer.valid_mask.shape or valid.transform != layer.transform:
                    raise ValueError("外部有效区网格不匹配")
                layer.valid_mask &= valid.valid_mask & (valid.values > 0)
        selected[name] = layer
    return selected


def freeze(sample: dict) -> dict:
    return {**sample, "files":{k:file_sha(v) for k,v in sample["paths"].items()},
            "valid_files":{k:file_sha(v["valid_path"]) for k,v in sample["layers"].items() if v.get("valid_path")},
            "validity_files":{k:file_sha(v) for k,v in sample.get("validity_sources",{}).items()}}


def live_samples(cohort: str, limit: int) -> list[dict]:
    result = []
    for triage in ("active","valid_negative","abstain_quality"):
        query = urlencode(dict(cohort_id=cohort,split="val",source="mm-dataset",hazard="landslide",
                               triage=triage,sort="created",page_size=max(1,limit)))
        for info in studio_get("samples?"+query)["items"]:
            if info["drafting"]=="running":
                continue
            detail = studio_get("samples/"+info["id"])
            if (detail.get("running") or detail.get("simulated") or detail["split"]!="val"
                    or detail["triage_status"]!=triage or info["version"]!=detail["version"]):
                continue
            paths = {k:v for k,v in detail["paths"].items() if k in ("RGB",*AUXILIARIES) and Path(v).is_file()}
            if "RGB" not in paths:
                continue
            record = freeze(dict(image_id=info["id"],version=detail["version"],revision=detail["revision"],
                source=detail["source"],split=detail["split"],key=detail["key"],sha=detail["optical_sha256"],
                paths=paths,layers={m:{k:detail["layers"][m].get(k) for k in ("unit","nodata","track")} for m in paths},
                window=detail.get("window"),validity_sources={k:v for k,v in detail["paths"].items()
                if k in ("valid","coherent")},flip=detail["flip_y"],transform=detail["affine"],crs=detail["crs"],
                footprint=detail.get("footprint"),event=None,release=cohort,tier="工作集只读预览",triage=triage))
            check=studio_get("samples/"+info["id"])
            if not check["running"] and all(detail[k]==check[k] for k in ("version","revision","triage_status")):
                result.append(record)
    return result


def discover(package: Path | None, limit: int, seed: int) -> dict:
    if limit < 1:
        raise ValueError("至少一张原图")
    skipped = []
    if package and package.is_file():
        saved = json.loads(package.read_text())
        if saved.get("samples") and saved.get("release") and all("files" in r for r in saved["samples"]):
            if saved["release"].get("test_only") or any(row.get("test_only") for row in saved["samples"]):
                raise ValueError("测试包禁止作为真实输入")
            for row in saved["samples"]:
                if row.get("split") not in ("train","val","dev") or row.get("source") not in (
                        "GDCLD","mm-dataset","multimodal-landslide-dataset","LMHLD"):
                    raise ValueError("冻结样本来源不合规")
            return {**saved,"samples":saved["samples"][:limit]}
        raise ValueError("应指定已完成的包目录或本机冻结清单")
    ids = WORKSPACE/"dev1000/locked.json"
    known = json.loads(ids.read_text()) if ids.exists() else {}
    folders = [package] if package else [p.parent for p in (WORKSPACE/"exports").glob("*/manifest.json")]
    releases = []
    for folder in folders:
        try:
            metadata, rows = read_release(folder, accepted_cohorts=None if package else
                                           {known.get("main"),known.get("pilot")})
            if rows:
                releases.append((metadata,rows))
        except (ValueError,KeyError,OSError) as error:
            if package:
                raise
            skipped.append(f"{folder.name} {error}")
    for metadata,rows in sorted(releases,key=lambda record:(record[0]["mode"]=="benchmark_v2",
                               record[0]["cohort_id"]==known.get("main"),len(record[1])),reverse=True):
        if metadata["cohort_id"] == known.get("pilot") and known.get("main"):
            try:
                requests = {(r["source"],r["split"]) for r in rows if len(r["paths"])>=3}
                if not requests:
                    requests = {(r["source"],r["split"]) for r in rows}
                before = membership(known["main"],requests)
                fixed = [freeze(r) for r in rows if before.get(r["image_id"])==(r["key"],r["version"],r["revision"])]
                after = membership(known["main"],requests)
                rows = [r for r in fixed if before[r["image_id"]]==after.get(r["image_id"])]
            except (OSError,http.client.HTTPException) as error:
                skipped.append(f"只读查询不可用，跳过归属未复核的试做版本 {error}")
                continue
        if rows:
            return dict(release=metadata,seed=seed,skipped=skipped,samples=[freeze(r) for r in choose(rows,limit,seed)])
    if package:
        raise ValueError("指定发布包未含可预览样本")
    try:
        cohorts = studio_get("cohorts")
        active = next((c for c in cohorts if c["cohort_id"]==known.get("main")),None)
        if active:
            rows = live_samples(active["cohort_id"],limit)
            if rows:
                return dict(release={"id":active["cohort_id"],"mode":"只读查询"},samples=choose(rows,limit,seed),
                            seed=seed,skipped=skipped)
    except (OSError,http.client.HTTPException,KeyError,ValueError) as error:
        skipped.append(str(error))
    if not HISTORICAL.is_file():
        raise FileNotFoundError("缺少真实影像，请通过 --package 指定已核验导出")
    rows = []
    for row in json.loads(HISTORICAL.read_text())["samples"]:
        if row.get("split") in ("test","heldout") or not row.get("images") or row.get("should_abstain") or row.get("test_only"):
            continue
        path = Path(row["images"][-1])
        if path.is_file() and row.get("source_sample_id","").startswith("multimodal_landslide_"):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            rows.append(freeze(dict(image_id=row["id"],key=row["source_sample_id"],sha=array_sha(rgb),
                version=1,revision=0,paths={"RGB":str(path)},layers={"RGB":{}},window=None,flip=False,
                crs=None,transform=None,footprint=row.get("footprint"),event=None,split="dev",triage="active",
                release="历史开发集，当前工作集尚未接入",tier="历史开发",source="multimodal-landslide-dataset")))
    if not rows:
        raise ValueError("未找到合规开发影像，真实演示阻塞")
    return dict(release={"id":rows[0]["release"],"mode":"historical"},samples=choose(rows,limit,seed),
                seed=seed,skipped=skipped)
