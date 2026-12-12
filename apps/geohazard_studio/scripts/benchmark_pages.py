"""在独立库测量本机 API 的分页、聚合与序列化时间。"""

import json
import math
import os
import statistics
import time
import uuid

from fastapi.testclient import TestClient

if __name__ == "__main__":
    os.environ["STUDIO_TEST_PROFILE"] = "speed" + uuid.uuid4().hex[:8]

from backend import db
from backend.main import app
from backend.schemas import SampleRecord
from backend.settings import WORK, write_json


def main() -> None:
    if WORK.parent.name != "checks":
        raise RuntimeError("仅限测试目录")
    with TestClient(app) as client:
        with db.connect() as con:
            for i in range(10000):
                s = SampleRecord(
                    id=f"{i:020d}",
                    key=f"sample_{i:05d}",
                    source=("GDCLD", "mm-dataset", "GVLM")[i % 3],
                    split="train" if i % 3 != 2 else "test",
                    width=1024,
                    height=1024,
                    paths={"RGB": "sample.tif"},
                    available_modalities=["RGB", "DEM"] if i % 2 else ["RGB"],
                    fraction=i / 10001,
                    needs_review_priority=i % 4 + 1,
                )
                s.review.hard = not i % 3
                con.execute(
                    "insert into samples values(?,?)", (s.id, s.model_dump_json())
                )
                db.index(con, s)
        stats = {}
        for label, params in {
            "first": {},
            "middle": {"page": 125},
            "last": {"page": 250},
            "filtered": {
                "page": 30,
                "source": "GDCLD",
                "quality": "hard",
                "status": "Pending",
                "layer": "DEM",
            },
            "search": {"q": "sample_09"},
        }.items():
            elapsed = []
            for i in range(51):
                start = time.perf_counter_ns()
                r = client.get("/api/samples", params={"page_size": 40, **params})
                duration = (time.perf_counter_ns() - start) / 1e6
                result = r.raise_for_status().json()
                assert (
                    len(result["items"]) == 40
                    and result["counts"]["total"] == result["total"]
                )
                priorities = [row["needs_review_priority"] for row in result["items"]]
                assert priorities == sorted(priorities)
                if i == 0:
                    cold = duration
                else:
                    elapsed.append(duration)
            stats[label] = {
                "total": result["total"],
                "first_ms": round(cold, 2),
                "median_ms": round(statistics.median(elapsed), 2),
                "p95_ms": round(sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1], 2),
                "max_ms": round(max(elapsed), 2),
            }
    write_json(WORK / "logs" / "pagination.json", stats)
    print(json.dumps(stats, indent=2))
    assert all(s["p95_ms"] < 100 for s in stats.values())


if __name__ == "__main__":
    main()
