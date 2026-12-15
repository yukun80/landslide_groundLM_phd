import json
import os
import re
import threading
import uuid
from itertools import combinations
from pathlib import Path

from pyproj import Geod

from backend import db
from backend.core import numbering
from backend.core.instance_engine import activate
from backend.core.knowledge_importer import normalized
from backend.core.quality_triage import eligible
from backend.schemas import Card, Derived, SampleRecord, operator_name
from backend.settings import WORK, digest, write_json

LOCK = threading.RLock()
FOLDER = WORK / "knowledge"


def reference(name: str) -> dict:
    base = os.getenv("REFERENCE_ROOT")
    path = Path(base) / name if base else None
    return json.loads(path.read_text()) if path and path.is_file() else {}


def load(kind: str) -> list[dict]:
    items = stored(kind)
    if kind != "cases":
        return [
            {"figure_examples": [], "structured_tables": [], "hazard_types": [], **r}
            for r in items
        ]
    visible = []
    for item in items:
        if item.get("sample_id"):
            s = db.get(item["sample_id"])
            db.check_quality(s)
            if not eligible(s):
                continue
        visible.append(item)
    return visible


def archive_excluded(ids: set[str]) -> None:
    path = FOLDER / "cases.json"
    if not path.exists():
        return
    items = stored("cases")
    removed = [r for r in items if r.get("sample_id") in ids]
    if removed:
        write_json(
            WORK / "backups" / f"excluded-cases-{uuid.uuid4().hex}.json",
            {"cases": removed},
        )
        write_json(path, {"cases": [r for r in items if r.get("sample_id") not in ids]})


def stored(kind: str) -> list[dict]:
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
        "phash": sample.phash,
        "declaration": sample.declaration.model_dump() if sample.declaration else None,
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
    if (
        a.get("phash")
        and b.get("phash")
        and (int(a["phash"], 16) ^ int(b["phash"], 16)).bit_count() <= 4
    ):
        hits.append("phash")
    if (
        a.get("declaration")
        and b.get("declaration")
        and a["declaration"]["region"].casefold()
        == b["declaration"]["region"].casefold()
        and a.get("split") != b.get("split")
    ):
        hits.append("declared_region")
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
        body = [text]
        for table in card.get("structured_tables", []):
            body.append(table["linearized_text"])
        for figure in card.get("figure_examples", []):
            if figure["modality"] != name:
                body.extend([figure["caption"], figure["visual_cues"]])
        if name not in card["required_modalities"] and any(
            re.search(pattern, t, re.IGNORECASE) for t in body
        ):
            raise ValueError(f"正文依赖 {name}，请核对适用条件")


def edit(kind: str, identifier: str, card: dict | None) -> dict:
    with LOCK:
        items = stored(kind)
        field = "rule_id" if kind == "rules" else "case_id"
        old = next((r for r in items if r[field] == identifier), None)
        sample = None
        if card is not None:
            if kind == "cases":
                if old is None or old.get("sample_id"):
                    sample = db.get(old["sample_id"] if old else card["sample_id"])
                    db.check_quality(sample)
                    if not eligible(sample):
                        raise ValueError("隔离、排除或未确认样本不能入库")
                    if old:
                        activate(sample, old.get("hazard_type", "landslide"))
                    if sample.split != "train" or sample.source == "GVLM":
                        raise ValueError("验证、测试及隔离样本不可入库")
                    if sample.review.status not in ("Approved", "Abstain"):
                        raise ValueError("请先人工审核该样本")
                    if not sample.footprint and not (
                        sample.declaration and sample.phash
                    ):
                        raise ValueError("缺少坐标，不能证明空间隔离")
                    if sample.reviewed_hash != sample.mask_revision_hash or any(
                        v.stale or v.based_on_mask_hash != sample.mask_revision_hash
                        for k, v in sample.derived.items()
                        if k != "rag_case_sync"
                    ):
                        raise ValueError("存在过期内容，请刷新并复核")
                    if old and card.get("sample_id", sample.id) != sample.id:
                        raise ValueError("案例与所选样本不符")
                    sync = sample.derived.get("rag_case_sync")
                    if (
                        sync
                        and sync.stale
                        and card.get("based_on_mask_hash")
                        and (
                            card["based_on_mask_hash"] != sample.mask_revision_hash
                            or card.get("revision") != sample.basis_revision
                        )
                    ):
                        raise ValueError("存在过期内容，请刷新并复核")
                    numbering.verify_answers(sample)
                    if card.get("based_on_mask_hash") and not numbering.case_matches(
                        sample, card
                    ):
                        raise ValueError("案例编号已改变，请在研判页核对后更新案例")
                    ids = numbering.mapping(sample)
                    numbering.check_references(
                        str(card.get("summary_text", "")), set(ids)
                    )
                    original = signature(sample)
                    original.update(
                        sample_id=sample.id,
                        hazard_type=sample.hazard_type,
                        based_on_mask_hash=sample.mask_revision_hash,
                        instance_numbering=ids,
                        revision=sample.basis_revision,
                    )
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
                targets += [
                    signature(s)
                    for s in db.records()
                    if s.split != "train" and (s.footprint or s.declaration)
                ]
                if any(compare(card, t) for t in targets):
                    raise ValueError("案例与评测数据重叠，拒绝入库")
                if not (card.get("footprint") or card.get("declaration")) or any(
                    not (t.get("footprint") or t.get("declaration")) for t in targets
                ):
                    raise ValueError("无法验证空间隔离，请先补充核验依据")
                if any(
                    row[field] != identifier
                    and row["source_sample_id"] == card["source_sample_id"]
                    and row.get("hazard_type", "landslide")
                    == card.get("hazard_type", "landslide")
                    for row in items
                ):
                    raise ValueError("该案例已入库")
            card[field] = identifier
            card["route_reviewed"] = True
            if kind == "rules":
                if old:
                    for key in ("figure_examples", "structured_tables", "hazard_types"):
                        if key in old:
                            card.setdefault(key, old[key])
                card = normalized(card)
            check_card(kind, card)
        items = [r for r in items if r[field] != identifier]
        if card is not None:
            items.append(card)
        write_json(FOLDER / f"{kind}.json", {kind: items})
        if sample is not None:
            sample.derived["rag_case_sync"] = Derived(
                based_on_mask_hash=sample.mask_revision_hash,
                revision=sample.basis_revision,
                key=identifier,
            )
            db.save(
                sample,
                "rag_case_sync",
                {
                    "case_id": identifier,
                    "editor": operator_name(),
                    "based_on_mask_hash": sample.mask_revision_hash,
                },
            )
        elif card is None and old and old.get("sample_id"):
            sample = db.get(old["sample_id"])
            activate(sample, old.get("hazard_type", "landslide"))
            sample.derived.pop("rag_case_sync", None)
            db.save(
                sample, "rag_remove", {"case_id": identifier, "editor": operator_name()}
            )
        return {"count": len(items)}


def rule_digest(rule: dict) -> str:
    # V3 规则引用记录不含 V4 的三个默认空数组。
    return digest(
        json.dumps(
            {
                k: v
                for k, v in rule.items()
                if v
                or k not in ("figure_examples", "structured_tables", "hazard_types")
            },
            sort_keys=True,
        )
    )


def import_drafts(cards: list[dict]) -> dict:
    if not cards:
        raise ValueError("请勾选需要的章节")
    with LOCK:
        previous = stored("rules")
        ids = {r["rule_id"] for r in previous}
        added = []
        for item in cards:
            card = normalized({**item, "route_reviewed": False})
            card.pop("issues", None)
            for part in card["figure_examples"] + card["structured_tables"]:
                part["verified"] = False
            check_card("rules", card)
            if card["rule_id"] in ids:
                raise ValueError("编号已存在，请更改编号或取消勾选重复章节")
            ids.add(card["rule_id"])
            added.append(card)
        write_json(FOLDER / "rules.json", {"rules": previous + added})
        return {"added": len(added), "ids": [row["rule_id"] for row in added]}


def usable_rule(rule: dict, code: str, mods: list[str]) -> dict:
    info = {
        key: rule[key]
        for key in ("rule_id", "rule_text", "source_pdf", "source_section_or_page")
    }
    for f in rule.get("figure_examples", []):
        if (
            f["verified"]
            and f["hazard_type"] == code
            and f["modality"] in [*mods, "schematic"]
        ):
            info.setdefault("examples", []).append(
                {
                    k: f[k]
                    for k in ("caption", "visual_cues", "source_ref", "source_page")
                }
            )
    for table in rule.get("structured_tables", []):
        if table["verified"]:
            info.setdefault("tables", []).append(
                {
                    k: table[k]
                    for k in ("title", "markdown_table", "source_ref", "source_page")
                }
            )
    return info
