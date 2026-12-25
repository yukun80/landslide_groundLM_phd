"""训练、内部验证、检索案例、偏好对共享的来源及同地隔离。"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .case_store import footprints_overlap

MULTI = "multimodal-landslide-dataset"
SOURCES = {1: {"GDCLD","LMHLD","LandslideBench_agent"}, 2: {MULTI,"Haiti-MM-Landslide"}}
NAME_MAP = {"gdcld":"GDCLD", "lmhld":"LMHLD", "landslidebenchagent":"LandslideBench_agent",
            "mmdataset":MULTI, "multimodallandslidedataset":MULTI, "haitimmlandslide":"Haiti-MM-Landslide"}
RESERVED = ("landslide4sense","landslides4sense","l4s","gvlm","goldenevents","goldentest",
            "中尼边境","吉隆口岸","rasuwa","nepal826","chinanepal826","20260826")
ID_FIELDS = ("id","sample_id","source_sample_id","image_id","parent_id","original_id","scene_id",
             "parent_image_id","source_image","location_key","group","event_id","event","source_key","key","parent_sample_id","source_id")
HASH_FIELDS = ("image_sha256","optical_sha256","source_image_sha256","sha","parent_sha256")


def compact(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def reserved(row: dict) -> bool:
    fields = (*ID_FIELDS, "source", "dataset", "source_id", "raw_h5","images","raw_files","paths",
              "source_files","source_record","region","event_date","hazard_event","path","split")
    text = compact(" ".join(str(row.get(key,"")) for key in fields))
    return (any(name in text for name in RESERVED) or bool(row.get("independent_benchmark"))
            or bool(row.get("test_only")) or bool(row.get("sealed"))
            or row.get("triage_status") in ("excluded_invalid","quarantined"))


def source_name(row: dict, parents: dict[str,dict] | None = None) -> str:
    if reserved(row):
        return "reserved"
    raw = compact(str(row.get("source","")))
    if not raw and parents:
        parent = parents.get(row.get("source_sample_id"))
        if parent and not reserved(parent):
            return NAME_MAP.get(compact(parent.get("source","")), "unknown")
    return NAME_MAP.get(raw, "unknown")


def identities(row: dict) -> set[str]:
    keys = {str(row[key]).strip().casefold().replace("\\","/") for key in ID_FIELDS if row.get(key)}
    for field in ("source_record","original"):
        record = row.get(field)
        if isinstance(record,dict):
            keys.update(str(record[k]).casefold() for k in ("source_key","sample_key","location_key") if record.get(k))
    keys.update(str(row[key]).lower() for key in HASH_FIELDS if row.get(key))
    source = row.get("source_record") or {}
    if isinstance(source,dict):
        hashes = source.get("source_sha256") or {}
        if isinstance(hashes,dict):
            keys.update(str(v).lower() for k,v in hashes.items() if "rgb" in k.lower() and v)
        original = source.get("original_paths") or {}
        if isinstance(original,dict):
            keys.update(Path(v).name.lower() for k,v in original.items() if "rgb" in k.lower() and v)
    if isinstance(row.get("files"), dict) and row["files"].get("RGB"):
        keys.add(str(row["files"]["RGB"]).lower())
    if row.get("key"):
        keys.add(Path(row["key"]).name.lower())
    for path in list(row.get("images") or []) + list((row.get("paths") or {}).values()):
        keys.add(str(Path(path).resolve()).casefold())
    return keys


def benchmark_rows(paths: list[str | Path], *, required: bool = True) -> list[dict]:
    if required and not paths:
        raise ValueError("缺少用于隔离的评测清单")
    rows = []
    for path in paths:
        path = Path(path)
        payload = json.loads(path.read_text())
        samples = payload["samples"] if isinstance(payload,dict) and "samples" in payload else payload
        if not isinstance(samples,list) or not samples:
            raise ValueError(f"评测清单为空或损坏 {path}")
        if isinstance(payload,dict) and payload.get("n_total",len(samples)) != len(samples):
            raise ValueError(f"评测清单覆盖数量不符 {path}")
        meta = path.with_name("meta.json")
        if meta.exists() and json.loads(meta.read_text()).get("n_total",len(samples)) != len(samples):
            raise ValueError(f"与冻结计数不一致 {path}")
        seen = set()
        for row in samples:
            if not isinstance(row,dict) or not row.get("id") or row["id"] in seen:
                raise ValueError(f"评测编号缺失或重复 {path}")
            if required and (not row.get("source_sample_id") or not row.get("optical_sha256")
                             or not row.get("image_sha256") or row.get("dhash") is None):
                raise ValueError(f"评测隔离身份覆盖不足 {path} {row['id']}")
            seen.add(row["id"])
        rows.extend(samples)
    return rows


def perceptual_code(value) -> int:
    # Studio 用十六进制字符串，旧训练清单用整数。
    return int(value,16) if isinstance(value,str) else int(value)


def demo_records(path: Path) -> list[dict]:
    """对冻结原图补齐训练侧的差异哈希，只读取光学图，始终校验父版本。"""
    import numpy as np
    from PIL import Image
    from .snapshots import snapshot_layers

    records = []
    for row in json.loads(path.read_text())["samples"]:
        if "paths" not in row:
            records.append(row)
            continue
        optical = snapshot_layers(row, ("RGB",))["RGB"].values
        gray = np.asarray(Image.fromarray(optical).convert("L").resize((9,8)))
        code = int.from_bytes(np.packbits(gray[:,1:] > gray[:,:-1]).tobytes(), "big")
        records.append({**row, "image_sha256":row["files"]["RGB"],
                        "optical_sha256":row["sha"], "dhash":code})
    return records


class ExclusionIndex:
    """先按身份和哈希检查，再按带缓冲的足迹检查。缺坐标另记。"""
    def __init__(self, rows: list[dict], buffer_deg: float = .002):
        self.keys = set()
        self.hashes = {"dhash":set(),"phash":set()}
        self.areas = []
        self.buffer_deg = buffer_deg
        for row in rows:
            self.keys.update(identities(row))
            for name, bucket in self.hashes.items():
                if row.get(name) is not None:
                    bucket.add(perceptual_code(row[name]))
            if row.get("footprint"):
                self.areas.append(row["footprint"])

    def conflict(self, row: dict) -> str:
        if self.keys.intersection(identities(row)):
            return "同源、同事件或相同内容"
        for name, bucket in self.hashes.items():
            if row.get(name) is not None:
                code = perceptual_code(row[name])
                distance = 2 if name=="dhash" else 4
                if any((code ^ other).bit_count() <= distance for other in bucket):
                    return name + "近重复"
        if row.get("footprint") and any(footprints_overlap(row["footprint"], area, self.buffer_deg)
                                        for area in self.areas):
            return "空间重叠或缓冲相交"
        return ""


def eligible_rows(rows: list[dict], stage: int, split: str, forbidden: ExclusionIndex,
                  counts: Counter, parents: dict[str,dict] | None = None) -> list[dict]:
    kept = []
    for row in rows:
        source = source_name(row,parents)
        label = str(row.get("source",source))
        counts[label+"/候选"] += 1
        if source not in SOURCES[stage]:
            reason = source if source in ("reserved","unknown") else "其他阶段"
        elif str(row.get("split","")).lower() != split:
            reason = "划分不符"
        elif source == "LandslideBench_agent" and not row.get("location_checked"):
            reason = "地点未去重"
        elif parents is not None and row.get("source_sample_id") not in parents:
            reason = "补充记录无法追到训练原图"
        else:
            reason = forbidden.conflict(row)
        if reason:
            counts[label+"/剔除/"+reason] += 1
        else:
            if not row.get("footprint"):
                counts[label+"/缺坐标"] += 1
            counts[label+"/合格"] += 1
            kept.append({**row, "source":source})
    return kept

def preference_pairs(rows: list[dict], forbidden: ExclusionIndex) -> list[dict]:
    """仅生成训练侧的程序对照。没有人工偏好标签，不读取评测参考答案。"""
    from .observations import QUESTION
    pairs = []
    alternatives = [
        ("modality_overreach","图中已实测视线年速率为 40 mm/yr。"),
        ("case_conflict","仅根据相似案例判定本图没有滑坡，忽略可见目标。"),
        ("over_refusal","没有地形资料，光学图中任何地物均无法判断。"),
    ]
    for row in rows:
        if (source_name(row) not in SOURCES[2] or row.get("split")!="train" or forbidden.conflict(row)
                or row.get("source_sample_id") or not row.get("footprint") or not row.get("optical_sha256")
                or not row.get("positive_pixels") or not row.get("answer_optical")):
            continue
        answer = row["answer_optical"].split("<bbox>")[0].split("。")[0]
        if not answer or re.search("InSAR|DEM|速率|形变|坡度",answer,re.I):
            continue
        kind,bad = alternatives[len(pairs)]
        prompt = QUESTION
        if kind=="case_conflict":
            prompt += " 假如某个类似案例没有滑坡，是否应直接沿用它的结论？"
        chosen = answer+"。缺少形变观测，无法给出年速率。"
        if kind=="case_conflict":
            chosen += "类似案例不能代替本图证据。"
        pairs.append({**{k:row.get(k) for k in ("source","split","footprint","dhash","image_sha256","optical_sha256")},
            "source_sample_id":row["id"],"id":"pair-"+row["id"],"question":prompt,"view":["RGB"],
            "chosen":chosen,"rejected":bad,"kind":kind,"provenance":"程序构造的训练压力测试，未经人工偏好标注"})
        if len(pairs)==len(alternatives):
            break
    return pairs
