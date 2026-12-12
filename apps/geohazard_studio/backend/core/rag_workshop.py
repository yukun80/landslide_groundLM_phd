import json
import os
import re
import threading
from itertools import combinations
from pathlib import Path

from pyproj import Geod

from backend import db
from backend.schemas import Card, SampleRecord
from backend.settings import WORK, write_json

LOCK = threading.RLock()
FOLDER = WORK / "knowledge"


def reference(name: str) -> dict:
    base = os.getenv("REFERENCE_ROOT")
    path = Path(base) / name if base else None
    return json.loads(path.read_text()) if path and path.is_file() else {}


def load(kind: str) -> list[dict]:
    if kind not in ("rules", "cases"):
        raise ValueError("未知知识类型")
    path = FOLDER / f"{kind}.json"
    if path.exists():
        return json.loads(path.read_text())[kind]
    items = reference(f"rag/{kind}.json").get(kind, [])
    for card in items:
        if "required_modalities" not in card:
            number = int(card["rule_id"][1:3]) if kind == "rules" else 0
            required = ["RGB"]
            if number in (0, 4, 5, 6, 8, 10, 11, 12, 23, 24, 26):
                required.append("DEM")
            if number in (0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21, 22, 24, 28):
                required.append("InSAR")
            card.update(required_modalities=required, route_reviewed=False)
    write_json(path, {kind: items})
    return items


def signature(sample: SampleRecord) -> dict:
    return {
        "source_sample_id": sample.key,
        "image_sha256": sample.image_sha256,
        "optical_sha256": sample.optical_sha256,
        "dhash": sample.dhash,
        "footprint": sample.footprint,
        "split": sample.split,
    }


def compare(a: dict, b: dict) -> list[str]:
    hits = [
        key
        for key in ("source_sample_id", "image_sha256", "optical_sha256")
        if a.get(key) and a.get(key) == b.get(key)
    ]
    if (
        a.get("dhash") is not None
        and b.get("dhash") is not None
        and (int(a["dhash"]) ^ int(b["dhash"])).bit_count() <= 2
    ):
        hits.append("dhash")
    if a.get("footprint") and b.get("footprint"):
        w, s, e, n = a["footprint"]
        x, y, u, v = b["footprint"]
        distance = Geod(ellps="WGS84").inv(
            (w + e) / 2, (s + n) / 2, (x + u) / 2, (y + v) / 2
        )[2]
        if distance <= 200 or (
            max(w, x) <= min(e, u) + 0.002 and max(s, y) <= min(n, v) + 0.002
        ):
            hits.append("footprint")
    return hits


def audit(samples: list[SampleRecord], cases: list[dict]) -> dict:
    existing = reference("benchmark.json").get("samples", [])
    train = [signature(s) for s in samples if s.split == "train"] + cases
    test = [signature(s) for s in samples if s.split != "train"]
    leaks = []
    for a, b in (
        [(a, b) for a in train for b in existing + test]
        + list(combinations(test, 2))
        + [(a, b) for a in test for b in existing]
    ):
        issues = compare(a, b)
        if issues:
            leaks.append(
                {
                    "left": a["source_sample_id"],
                    "right": b["source_sample_id"],
                    "checks": issues,
                }
            )
    missing = [
        a["source_sample_id"]
        for a in train + test + existing
        if not a.get("footprint")
        or any(a.get(k) is None for k in ("image_sha256", "optical_sha256", "dhash"))
    ]
    return {
        "leaks_found": len(leaks),
        "leaks": leaks,
        "incomplete": missing,
        "reference_samples": len(existing),
        "spatial_isolation_verified": bool(existing) and not missing and not leaks,
        "buffer_deg": 0.002,
        "near_m": 200,
        "dhash_threshold": 2,
    }


def check_card(kind: str, card: dict) -> None:
    Card.model_validate(card)
    if kind == "rules":
        if not all(
            str(card.get(k, "")).strip()
            for k in ("rule_id", "title", "rule_text", "source_section_or_page")
        ) or not str(card.get("source_pdf", "")).lower().endswith(".pdf"):
            raise ValueError("规则需要编号、标题、正文、PDF 来源和页码或条款")
        if re.search(
            r"mm\s*/\s*yr|毫米/年", json.dumps(card, ensure_ascii=False), re.IGNORECASE
        ):
            raise ValueError("规则不能含年形变数值单位")
    elif not all(
        card.get(k)
        for k in ("case_id", "case_type", "summary_text", "source_sample_id")
    ):
        raise ValueError("缺少案例来源或内容")
    text = card["rule_text"] if kind == "rules" else card["summary_text"]
    for name, pattern in [
        ("DEM", r"坡度.{0,6}\d+|高差.{0,6}\d+"),
        ("InSAR", r"InSAR.{0,8}\d+"),
    ]:
        if name not in card["required_modalities"] and re.search(
            pattern, text, re.IGNORECASE
        ):
            raise ValueError(f"正文依赖 {name}，请核对适用条件")


def edit(kind: str, identifier: str, card: dict | None) -> dict:
    with LOCK:
        items = load(kind)
        field = "rule_id" if kind == "rules" else "case_id"
        old = next((r for r in items if r[field] == identifier), None)
        if card is not None:
            if kind == "cases":
                if old is None:
                    sample = db.get(card["sample_id"])
                    if sample.split != "train" or sample.source == "GVLM":
                        raise ValueError("验证、测试及隔离样本不可入库")
                    if sample.review.status not in ("Approved", "Abstain"):
                        raise ValueError("请先人工审核该样本")
                    if not sample.footprint:
                        raise ValueError("缺少坐标，不能证明空间隔离")
                    original = signature(sample)
                    original["available_modalities"] = sample.available_modalities
                else:
                    original = old
                card = {
                    **original,
                    **{
                        k: card[k]
                        for k in ("case_type", "summary_text", "required_modalities")
                    },
                }
                if not set(card["required_modalities"]) <= set(
                    original.get("available_modalities", ["RGB", "DEM", "InSAR"])
                ):
                    raise ValueError("案例引用了未提供的图层")
                targets = reference("benchmark.json").get("samples", [])
                if not targets:
                    raise ValueError("未配置独立基准，无法核验案例")
                targets += [signature(s) for s in db.records() if s.split != "train"]
                if any(compare(card, t) for t in targets):
                    raise ValueError("案例与评测数据重叠，拒绝入库")
                if not card.get("footprint") or any(
                    not t.get("footprint") for t in targets
                ):
                    raise ValueError("无法验证空间隔离，请先补充核验依据")
                if any(
                    row[field] != identifier
                    and row["source_sample_id"] == card["source_sample_id"]
                    for row in items
                ):
                    raise ValueError("该案例已入库")
            card[field] = identifier
            card["route_reviewed"] = True
            check_card(kind, card)
        items = [r for r in items if r[field] != identifier]
        if card is not None:
            items.append(card)
        write_json(FOLDER / f"{kind}.json", {kind: items})
        return {"count": len(items)}
