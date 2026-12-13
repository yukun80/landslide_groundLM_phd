"""只在独立目录内测量 18,600 张已质检原图的工作集操作。"""

import json
import os
import statistics
import time
import uuid

if __name__ == "__main__":
    os.environ.update(
        STUDIO_TEST_PROFILE="cohort" + uuid.uuid4().hex[:8],
        STUDIO_OFFLINE="1",
        TRAIN_MANIFEST="",
        SUPPLEMENT_MANIFEST="",
        REFERENCE_ROOT="",
    )

from backend import db
from backend.core import cohort_planner as planner
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, write_json


def populate(count, excluded=0):
    assert WORK.parent.name == "checks"
    with db.connect() as con:
        for i in range(count):
            sid = digest(f"synthetic-{i}")
            row = SampleRecord(
                id=sid[:20],
                key=f"image_{i}",
                source="ABC"[i % 3],
                split=("test", "val", "train", "train", "train")[i % 5],
                paths={"RGB": f"image_{i}.png"},
                width=512,
                height=512,
                available_modalities=["RGB"] if i % 2 else ["RGB", "DEM"],
                hazard_types=["landslide"],
                quality_checked=True,
                triage_status="excluded_invalid" if i < excluded else "active",
                mask_revision_hash=sid,
                quality_metrics={"raw_fraction": 0.1},
                phash=sid[:16],
                dhash=int(sid[16:32], 16),
                image_sha256=sid,
                optical_sha256=sid,
            )
            con.execute(
                "insert into samples values(?,?)", (row.id, row.model_dump_json())
            )
            db.index(con, row)


def main():
    db.init()
    populate(18600)
    timings = {"preview_ms": [], "sampling_ms": [], "lock_with_recheck_ms": []}
    original = planner.sample_groups

    def timed(*args):
        start = time.perf_counter()
        result = original(*args)
        timings["sampling_ms"].append(round((time.perf_counter() - start) * 1000, 2))
        return result

    previous = None
    for i in range(6):
        plan = planner.Plan(
            name=f"dev_{i}",
            target_total=500,
            quotas={"A": 50, "B": 30, "C": 20},
            stratify="modality_group",
        )
        planner.sample_groups = timed
        start = time.perf_counter()
        try:
            preview, rows = planner.select(plan)
        finally:
            planner.sample_groups = original
        mid = time.perf_counter()
        saved = planner.create(plan, preview["fingerprint"])
        end = time.perf_counter()
        timings["preview_ms"].append(round((mid - start) * 1000, 2))
        timings["lock_with_recheck_ms"].append(round((end - mid) * 1000, 2))
        assert [r["selected"] for r in preview["sources"].values()] == [250, 150, 100]
        ids = planner.member_ids(saved["cohort_id"])
        assert (previous is None or ids == previous) and ids == [r["id"] for r in rows]
        previous = ids
        print(i, timings, flush=True)
    metrics = {
        name: {
            "cold": nums[0],
            "median": statistics.median(nums[1:]),
            "p95": max(nums[1:]),
            "measurements": nums,
        }
        for name, nums in timings.items()
    }
    report = {
        "profile": WORK.name,
        "active": 18600,
        "preview": preview,
        "timings": metrics,
    }
    write_json(WORK / "logs" / "cohorts.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
