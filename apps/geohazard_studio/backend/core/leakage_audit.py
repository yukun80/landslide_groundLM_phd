"""在入库与导出时使用相同的只读对照清单。"""

import json
import math
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from shapely.geometry import box
from shapely.strtree import STRtree

from backend import db
from backend.core import rag_workshop as rag
from backend.schemas import SourceDeclaration, operator_name


def declare(declaration: SourceDeclaration, source_id: str | None = None) -> int:
    d = declaration.model_copy(update={"reviewer": operator_name(declaration.reviewer)})
    with db.connect() as con:
        rows = con.execute(
            """select id,coalesce(json_extract(summary,'$.source_id'),'') from catalog
               where source=? and split=? and geo=0 and substr(key,1,length(?))=?""",
            (d.source, d.split, d.prefix, d.prefix),
        ).fetchall()
        if source_id is None and len({r[1] for r in rows}) > 1:
            raise ValueError("同名来源不唯一，请从指定样本重新声明")
        ids = [sid for sid, key in rows if source_id is None or key == source_id]
        if not ids:
            raise ValueError("没有匹配的无坐标样本，请核对来源与前缀")
        key = source_id if source_id is not None else rows[0][1]
        params = ("id:" + key if key else d.source, d.split, d.prefix)
        existing = con.execute(
            "select record from declarations where source=? and split=? and prefix=?",
            params,
        ).fetchone()
        previous = (
            SourceDeclaration.model_validate_json(existing[0]) if existing else None
        )
        if d.same_basis(previous):
            d = previous
        else:
            con.execute(
                "insert or replace into declarations values(?,?,?,?)",
                (*params, d.model_dump_json()),
            )
    for sid in ids:
        s = db.get(sid)
        if d.same_basis(s.declaration):
            continue
        s.declaration = d
        for state in s.hazard_states.values():
            state["reviewed_hash"] = ""
            state["review"]["status"] = "Edit"
            if "rag_case_sync" in state["derived"]:
                state["derived"]["rag_case_sync"]["stale"] = True
        if s.reviewed_hash:
            s.reviewed_hash = ""
            s.review.status = "Edit"
        if "rag_case_sync" in s.derived:
            s.derived["rag_case_sync"].stale = True
        db.save(s, "declare", d.model_dump())
    return len(ids)


def rgb_path(record: dict) -> str:
    return (
        record.get("source_record", {}).get("png_paths", {}).get("rgb")
        or record.get("paths", {}).get("RGB")
        or record.get("rgb")
        or record.get("path")
        or ""
    )


def comparable(a: dict) -> dict:
    row = {
        k: a.get(k)
        for k in (
            "source",
            "source_id",
            "split",
            "image_sha256",
            "optical_sha256",
            "dhash",
            "phash",
            "footprint",
            "path",
            "window",
            "declaration",
            "id",
        )
    }
    row["source_sample_id"] = a.get("source_sample_id") or a.get("key") or a["id"]
    return row


@lru_cache(maxsize=4)
def training_manifest(path: str, mtime_ns: int, historical: bool = False) -> list[dict]:
    with Path(path).open() as lines:
        rows = []
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)
            item = comparable(record)
            if historical:
                src = record.get("source_record") or {}
                item["training_keys"] = [
                    str(k)
                    for k in (
                        record.get("id"),
                        record.get("sample_id"),
                        src.get("sample_key"),
                        src.get("source_key"),
                    )
                    if k
                ]
                path_rgb = rgb_path(record)
                if path_rgb and Path(path_rgb).is_absolute():
                    item["historical_path"] = str(Path(path_rgb).resolve())
            rows.append(item)
        return rows


def background(cases: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    benchmark = [
        comparable(r) for r in rag.reference("benchmark.json").get("samples", [])
    ]
    training = [comparable(r) for r in cases]
    missing = []
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        path = os.getenv(key, "")
        if path:
            if Path(path).is_file():
                training.extend(
                    training_manifest(
                        path, Path(path).stat().st_mtime_ns, key == "TRAIN_MANIFEST"
                    )
                )
            else:
                missing.append(key)
    return benchmark, training, missing


def keys(row: dict):
    for key in ("source_sample_id", "image_sha256", "optical_sha256"):
        if row.get(key):
            yield key, row[key]
    if row.get("path"):
        yield "path", (row["path"], tuple(row.get("window") or ()))
    if row.get("declaration"):
        yield (
            "region",
            (row["declaration"]["region"].strip().casefold(), row.get("split")),
        )
    for field, bits in (("phash", 13), ("dhash", 22)):
        if row.get(field) is not None and row.get(field) != "":
            value = int(row[field], 16) if field == "phash" else int(row[field])
            for offset in range(0, 64, bits):
                yield field, (offset, (value >> offset) & ((1 << bits) - 1))


class ReferenceIndex:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.groups = defaultdict(list)
        for i, row in enumerate(rows):
            for key in keys(row):
                self.groups[key].append(i)
        self.tree = STRtree(
            [box(*row["footprint"]) if row.get("footprint") else None for row in rows]
        )

    def matches(self, row: dict):
        candidates = set()
        if row.get("footprint"):
            w, s, e, n = row["footprint"]
            dx = 0.002 / max(0.001, math.cos(math.radians((s + n) / 2)))
            candidates.update(
                self.tree.query(box(w - dx, s - 0.002, e + dx, n + 0.002))
            )
        for key in keys(row):
            if key[0] == "region":
                # 同划分声明不是冲突，避免万级同一区域两两比较。
                for split in ("train", "val", "test", "development", "unknown", None):
                    if split != row.get("split"):
                        candidates.update(
                            self.groups.get(("region", (key[1][0], split)), ())
                        )
            else:
                candidates.update(self.groups.get(key, ()))
        for index in sorted(candidates):
            other = self.rows[index]
            if other is row:
                continue
            hits = rag.compare(row, other)
            if (
                row.get("path")
                and row["path"] == other.get("path")
                and row["window"] == other.get("window")
            ):
                hits.append("path")
            if hits:
                yield other, hits


def audit_scope(
    ids: set[str] | None = None,
    cases: list[dict] | None = None,
    *,
    strict_training: bool = False,
) -> dict:
    if cases is None:
        cases = rag.load("cases")
    existing, training, missing = background(cases)
    historical_keys = set()
    if strict_training:
        if not os.getenv("TRAIN_MANIFEST") or missing:
            raise ValueError("请核对历史训练与补充清单")
        historical_keys = {
            k for record in training for k in record.get("training_keys", [])
        }
    with db.connect() as con:
        new_splits = dict(
            con.execute("select path,source_id from source_assignments where fresh=1")
        )
        workspace = [
            comparable(json.loads(row[0]))
            for row in con.execute(
                "select signature from catalog where coalesce(json_extract(summary,'$.triage_status'),'active')!='excluded_invalid' and coalesce(json_extract(summary,'$.quality_metrics.readable'),1)!=0"
            )
        ]
    current = [r for r in workspace if ids is None or r["id"] in ids]
    common = ReferenceIndex(workspace + existing)
    # 连续核对时每次仅查当前图。训练图仍与整个样本库对照，无需额外构建留出集索引。
    heldout = (
        ReferenceIndex(training)
        if any(r["split"] != "train" for r in current)
        else None
    )
    risks = defaultdict(list)
    incomplete = []
    declared = []
    for row in current:
        sid = row["id"]
        if strict_training and row["split"] != "train":
            key = Path(row.get("path") or row["source_sample_id"]).stem
            if key in historical_keys:
                risks[sid].append({"target": key, "checks": ["training_key"]})
        if not row.get("footprint"):
            if (
                row.get("declaration", None)
                and row["declaration"].get("confirmed")
                and row["phash"]
            ):
                declared.append(sid)
            else:
                incomplete.append(sid)
        for index in [common, heldout] if row["split"] != "train" else [common]:
            for other, hits in index.matches(row):
                # 只忽略同一次重新划分的原图在旧训练清单中的记录。
                if (
                    not strict_training
                    and index is heldout
                    and row.get("source_id")
                    and new_splits.get(row["path"]) == row["source_id"]
                    and new_splits.get(other.get("historical_path")) == row["source_id"]
                ):
                    continue
                risks[sid].append({"target": other["source_sample_id"], "checks": hits})
    return {
        "leaks_found": sum(map(len, risks.values())),
        "leaks": dict(risks),
        "incomplete": incomplete,
        "declared": declared,
        "reference_samples": len(existing),
        "train_and_cases": len(training),
        "unavailable": missing,
        "spatial_isolation_verified": bool(existing)
        and not missing
        and not risks
        and not incomplete
        and not declared,
        "review_gate_passed": bool(existing)
        and not missing
        and not risks
        and not incomplete,
        "scope": "仅限所列对照。来源声明不等于逐片坐标。pHash 用于已生成该指纹的样本。",
        "phash_threshold": 4,
        "dhash_threshold": 2,
        "near_m": 200,
        "buffer_deg": 0.002,
    }
