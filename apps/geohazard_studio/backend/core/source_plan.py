"""按原图确定目录划分。预检只读，提交批次时连同任务一起固定归属。"""

import json
import os
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from backend import db
from backend.core.cohort_planner import allocation
from backend.core.leakage_audit import rgb_path
from backend.settings import digest

SPLITS = ("train", "val", "test")


def entries(spec: str, review: bool):
    for name in spec.splitlines():
        if not name.strip():
            continue
        path = Path(name.strip()).expanduser()
        files = [path]
        if path.is_dir():
            names = [*SPLITS, "review_queue"] if review else SPLITS
            files = [
                file
                for k in names
                for ext in ("jsonl", "txt")
                if (file := path / f"{k}.{ext}").is_file()
            ]
        if not files:
            raise ValueError(f"{path} 中没有划分清单")
        for file in files:
            if file.suffix.lower() not in (".jsonl", ".txt") or not file.is_file():
                raise ValueError(f"未找到可读的 JSONL 或 TXT 清单 {file}")
            with file.open(encoding="utf-8-sig") as stream:
                for i, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = (
                            json.loads(line)
                            if file.suffix.lower() == ".jsonl"
                            else {"id": line.strip()}
                        )
                    except ValueError as exc:
                        raise ValueError(f"{file.name} 第 {i} 行格式错误") from exc
                    if not isinstance(record, dict):
                        raise TypeError(f"{file.name} 第 {i} 行应为对象")
                    split = (
                        record.get("split") or record.get("original_split") or file.stem
                    )
                    yield record, split, file.stem


def match_history(source, paths: dict, issues: Counter):
    by_key = defaultdict(set)
    for path, row in paths.items():
        rel = row["paths"]["RGB"]
        for key in (rel, Path(rel).name, Path(rel).stem):
            by_key[key].add(path)
    known = {}
    identifiers = defaultdict(set)
    reviews = {}
    protected = set()
    inputs = [
        (source.split_manifest, False, False),
        (source.review_manifest, True, False),
    ]
    if source.split_mode == "ratio" and source.preserve_train:
        inputs.append((os.getenv("TRAIN_MANIFEST", ""), False, True))
    for spec, review, training in inputs:
        seen = set()
        for record, split, file in entries(spec, review):
            rgb = rgb_path(record)
            key = str(record.get("id") or record.get("sample_id") or "")
            if rgb:
                absolute = str((Path(source.root) / rgb).resolve())
                matches = {absolute} if absolute in paths else set()
                if not matches and record.get("source") == source.name:
                    matches = by_key.get(key, set())
            else:
                matches = identifiers.get(key) or by_key.get(key, set())
                if not matches and key in paths:
                    matches = {key}
            if not matches:
                continue
            if len(matches) > 1:
                issues["ambiguous"] += 1
                continue
            path = next(iter(matches))
            if training:
                protected.add(path)
                continue
            if rgb and key:
                identifiers[key].add(path)
            if file in SPLITS and split != file:
                issues["conflicts"] += 1
            if split in SPLITS:
                if path in known and known[path] != split:
                    issues["conflicts"] += 1
                elif path in seen and file != "review_queue":
                    issues["duplicates"] += 1
                known[path] = split
                seen.add(path)
            elif not review:
                issues["invalid_split"] += 1
            if review:
                item = reviews.setdefault(path, {"id": key or Path(path).stem})
                for field in (
                    "defect_tags",
                    "priority",
                    "screening_iou",
                    "screening_dice",
                    "review_status",
                ):
                    if field in record:
                        item[field] = record[field]
                if split in SPLITS:
                    item["original_split"] = split
    if source.preserve_train:
        protected.update(p for p, s in known.items() if s == "train")
    return known, reviews, protected


def prepare(source, rows: list[dict]) -> dict:
    base = source.base()
    paths = {}
    issues = Counter()
    for row in rows:
        path = str((base / row["paths"]["RGB"]).resolve())
        if path in paths:
            issues["duplicates"] += 1
        row["path"] = path
        paths[path] = row
    known, reviews, protected = match_history(source, paths, issues)
    existing = {}
    frozen = {}
    with db.connect() as con:
        for path, sid, split, triage in con.execute(
            """select json_extract(signature,'$.path'), id,split,json_extract(summary,'$.triage_status')
            from catalog where json_extract(signature,'$.window') is null"""
        ):
            if path in paths:
                if path in existing:
                    issues["duplicates"] += 1
                existing[path] = (sid, split, triage)
        for path, split, history, fresh in con.execute(
            "select path,split,history,fresh from source_assignments"
        ):
            if path in paths:
                frozen[path] = (split, json.loads(history), bool(fresh))
    pending = []
    assigned = Counter()
    imported = Counter()
    history_counts = Counter()
    fresh = source.split_mode == "ratio" and not source.preserve_train
    for path, row in paths.items():
        history = reviews.get(path, {})
        previous = ""
        from_scratch = fresh
        if path in existing:
            _, previous, _ = existing[path]
            imported[previous] += 1
            from_scratch = False
        if path in frozen:
            fixed, saved, from_scratch = frozen[path]
            if previous and previous != fixed:
                issues["conflicts"] += 1
            previous = fixed
            history = saved
        row.update(history=history, fresh=from_scratch)
        if previous:
            split = previous
            if (
                source.split_mode == "manifest"
                and path in known
                and known[path] != split
            ):
                issues["conflicts"] += 1
        elif source.split_mode == "uniform":
            split = source.split
        elif source.split_mode == "manifest":
            split = known.get(path)
            if not split:
                issues["unmatched"] += 1
                continue
        elif path in protected:
            split = "train"
        else:
            pending.append(path)
            continue
        assigned[split] += 1
        row["split"] = split

    if pending:
        weights = {i: Decimal(str(v)) for i, v in enumerate(source.ratios)}
        quotas = allocation(len(paths), weights)
        gaps = {i: max(0, quotas[i] - assigned[k]) for i, k in enumerate(SPLITS)}
        counts = allocation(len(pending), gaps)
        pending.sort(key=lambda p: digest(f"{source.seed}:{paths[p]['paths']['RGB']}"))
        offset = 0
        for i, k in enumerate(SPLITS):
            for path in pending[offset : offset + counts[i]]:
                paths[path]["split"] = k
            assigned[k] += counts[i]
            offset += counts[i]
    for row in rows:
        if row["history"] and row.get("split"):
            history_counts[row["split"]] += 1
    payload = source.model_dump(mode="json")
    if payload.get("declaration"):
        payload["declaration"].pop("reviewer", None)
    payload["root"] = str(base)
    return {
        "splits": dict(assigned),
        "split_percent": {
            k: round(100 * assigned[k] / max(1, len(rows)), 2) for k in SPLITS
        },
        "historical": sum(history_counts.values()),
        "historical_splits": dict(history_counts),
        "registered_splits": dict(imported),
        "imported": len(existing),
        "remaining": len(paths) - len(existing),
        "blocked": sum(
            e[2] in ("excluded_invalid", "quarantined") for e in existing.values()
        ),
        "frozen": len(frozen.keys() | existing.keys()),
        "protected_train": len(protected) if source.split_mode == "ratio" else 0,
        "issues": dict(issues),
        "preview_key": digest(json.dumps([payload, rows], sort_keys=True)),
    }


def freeze(con, identifier: str, rows: list[dict]) -> None:
    for row in rows:
        data = (
            row["path"],
            identifier,
            row["split"],
            json.dumps(row["history"], sort_keys=True),
            int(row["fresh"]),
        )
        if not con.execute(
            "insert or ignore into source_assignments values(?,?,?,?,?)", data
        ).rowcount:
            old = con.execute(
                "select split,history,fresh from source_assignments where path=?",
                (data[0],),
            ).fetchone()
            if tuple(old) != data[2:]:
                raise ValueError("目录已有新的划分，请重新预检")
