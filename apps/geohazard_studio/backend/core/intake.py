"""从已登记目录中预选新图，生成只入库质检的任务清单。"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds

from backend import db
from backend.core import leakage_audit as audit
from backend.core.adapters import generic
from backend.core.cohort_planner import read_cases
from backend.core.source_plan import prepare
from backend.settings import digest


def spaced(paths: dict[str, str], seed: int = 42) -> list[str]:
    """在有坐标的待入库原图中，先排除已入库及参考冲突，再保留冲突较少的代表。"""
    reference, train, missing = audit.background(read_cases())
    if missing:
        raise ValueError(f"缺少对照清单 {missing}")
    with db.connect() as con:
        workspace = [
            audit.comparable(json.loads(r[0]))
            for r in con.execute(
                "select signature from catalog where json_extract(summary,'$.triage_status')!='excluded_invalid'"
            )
        ]
    existing = audit.ReferenceIndex(workspace + reference)
    heldout = audit.ReferenceIndex(train)
    available = []
    for path, split in sorted(paths.items()):
        with rasterio.open(path) as image:
            if not image.crs or image.transform.is_identity:
                continue
            x, y, u, v = image.bounds
            bounds = list(
                transform_bounds(
                    image.crs, "EPSG:4326", min(x, u), min(y, v), max(x, u), max(y, v)
                )
            )
        row = audit.comparable(
            {"id": path, "path": path, "split": split, "footprint": bounds}
        )
        if any(existing.matches(row)) or (
            split != "train" and any(heldout.matches(row))
        ):
            continue
        available.append(row)
    index = audit.ReferenceIndex(available)
    neighbors = {
        r["id"]: {other["id"] for other, _ in index.matches(r)} for r in available
    }
    return representatives(neighbors, seed)


def representatives(neighbors: dict[str, set[str]], seed: int) -> list[str]:
    blocked = set()
    result = []
    for path in sorted(
        neighbors, key=lambda p: (len(neighbors[p]), digest(f"{seed}:{p}"))
    ):
        if path not in blocked:
            result.append(path)
            blocked.update(neighbors[path])
    return result


def balanced(groups: dict[str, list[str]], count: int, seed: int) -> list[str]:
    """每个区域轮流抽取，较小区域用尽后在剩余区域继续。"""
    ranked = []
    for region, paths in groups.items():
        for i, path in enumerate(sorted(paths, key=lambda p: digest(f"{seed}:{p}"))):
            ranked.append((i, digest(f"{seed}:{region}"), path))
    return [path for _, _, path in sorted(ranked)[:count]]


def preview(
    source_id: str,
    counts: dict[str, int],
    regions: dict[str, str] | None = None,
    seed: int = 42,
    spatial: bool = False,
    balance_prefix: bool = False,
):
    if (
        not counts
        or not set(counts) <= {"train", "val", "test"}
        or any(type(n) != int or n < 0 for n in counts.values())
        or not 1 <= sum(counts.values()) <= 200
    ):
        raise ValueError("每轮按训练、验证、测试分配 1 至 200 张")
    source = generic.lookup(source_id)
    rows = list(generic.scan(source))
    plan = prepare(source, rows)
    if plan["issues"]:
        raise ValueError(f"目录预检异常 {plan['issues']}")
    with db.connect() as con:
        known = {
            r[0]
            for r in con.execute("select json_extract(signature,'$.path') from catalog")
        }
    pool = {
        r["path"]: r
        for r in rows
        if r["path"] not in known
        and not r["history"]
        and (source.no_mask or "mask" in r["paths"])
        and (regions is None or r["path"] in regions)
    }
    candidates = (
        spaced({p: r["split"] for p, r in pool.items()}, seed)
        if spatial
        else list(pool)
    )
    assigned_regions = {}
    groups = defaultdict(lambda: defaultdict(list))
    for path in candidates:
        region = (
            regions[path]
            if regions is not None
            else (Path(path).stem.split("_", 1)[0] if balance_prefix else "全部")
        )
        assigned_regions[path] = region
        groups[pool[path]["split"]][region].append(path)
    selected = []
    shortages = {}
    for split, count in sorted(counts.items()):
        batch = balanced(groups[split], count, seed)
        selected.extend(batch)
        if len(batch) < count:
            shortages[split] = count - len(batch)
    recipe = None
    if selected and not shortages:
        recipe = {
            "catalog_only": True,
            "provider": "local",
            "max_samples": len(selected),
            "max_paid_calls": 0,
            "datasets": [
                {
                    "source": "generic_dir",
                    "source_id": source_id,
                    "mask_policy": "keep",
                    "preview_key": plan["preview_key"],
                    "selected_rgb": [pool[p]["paths"]["RGB"] for p in selected],
                }
            ],
        }
    return {
        "available": {k: sum(map(len, v.values())) for k, v in groups.items()},
        "selected": len(selected),
        "shortages": shortages,
        "by_region": dict(Counter(assigned_regions[p] for p in selected)),
        "skipped_spatial": len(pool) - len(candidates),
        "recipe": recipe,
    }
