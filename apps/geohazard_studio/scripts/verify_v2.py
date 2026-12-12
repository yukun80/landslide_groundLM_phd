"""独立核对浏览器验收包、实例与原始文件摘要。"""

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from backend import db
from backend.core.instance_engine import geometry_hash
from backend.core.raster_engine import mask
from backend.schemas import BenchmarkExport, Instance, SampleRecord
from backend.settings import WORK, file_hash, profile


def validate(stamp: str, mode: str, job: str) -> dict:
    archive = WORK / "exports" / (stamp + ".zip")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["id"] == stamp and manifest["job"] == job
        assert (
            manifest["mode"] == mode
            and manifest["test_only"]
            and manifest["reviewed_views"] == 0
        )
        assert manifest["schema"] == "studio_v2"
        for key, value in manifest["sha256"].items():
            assert hashlib.sha256(z.read(key)).hexdigest() == value
        rows = [json.loads(line) for line in z.read("benchmark.jsonl").splitlines()]
        assert rows == json.loads(z.read("benchmark.json"))["samples"]
        assert len(rows) == manifest["views"]
        snapshots = json.loads(z.read("lineage.json"))
        assert len(snapshots) == manifest["samples"]
        audit = json.loads(z.read("leakage_audit.json"))
        assert not audit["leaks"] and not audit["unavailable"]
        if mode == "benchmark_v2":
            assert audit["review_gate_passed"] and not audit["incomplete"]
            diff = json.loads(z.read("v1_to_v2_diff_report.json"))
            assert diff["test_only"] and diff["parent"] == manifest["parent"]
            assert set(diff["samples"]) == set(snapshots)
            assert all(diff["rates"].values())
            print("diff", diff["rates"])
        for row in rows:
            spec = BenchmarkExport.model_validate(row)
            sid = row["sample_id"]
            assert row["test_only"] and not spec.human_reviewed
            key = row["mask_revision_hash"]
            assert key == snapshots[sid]["hash"] == spec.atomic_facts.based_on_mask_hash
            for ref in row["derived"].values():
                assert (
                    not ref["stale"]
                    and ref["based_on_mask_hash"] == key
                    and ref["revision"] == row["revision"]
                )
            if mode == "benchmark_v2":
                assert (
                    row["status"] in ("Approved", "Abstain")
                    and row["annotation_tier"] == "gold"
                )
            else:
                assert row["annotation_tier"] in ("silver", "bronze")
            if spec.available_modalities == ["RGB"]:
                assert (
                    not spec.atomic_facts.physical
                    and len(spec.tasks["T1"]["refusal_tests"]) == 2
                )
            if not row["crs"]:
                assert row["osm_status"] == "skipped_no_crs"
            objects = [
                Instance.model_validate(o) for o in json.loads(z.read(row["instances"]))
            ]
            with Image.open(io.BytesIO(z.read(spec.mask))) as image:
                expected = np.asarray(image) > 0
            s = SampleRecord(
                id=sid,
                key=spec.source_sample_id,
                source="test",
                split=spec.split,
                paths={},
                height=expected.shape[0],
                width=expected.shape[1],
                working_instances=objects,
                mask_revision_hash=key,
                replaced_from_raw=row["replaced_from_raw"],
            )
            assert geometry_hash(s) == key and np.array_equal(mask(s), expected)
            assert spec.atomic_facts.mask_pixels == int(expected.sum())
            assert {i["id"] for i in spec.atomic_facts.instances} == {
                o.instance_id for o in objects if o.label == "landslide"
            }
        print(
            mode,
            "id",
            stamp,
            "sha256",
            file_hash(archive),
            "samples",
            len(snapshots),
            "views",
            len(rows),
            "quarantine",
            len(audit.get("quarantined", {})),
            "pending",
            len(audit["incomplete"]),
            "declared",
            len(audit["declared"]),
            "reference",
            audit["reference_samples"],
            "training and cases",
            audit["train_and_cases"],
        )
        return manifest


def main() -> None:
    if (
        not profile
        or not profile.startswith("accept")
        or os.getenv("STUDIO_OFFLINE", "1") != "1"
    ):
        raise ValueError("仅允许复核独立离线验收工作区")
    logs = WORK / "logs"
    run = json.loads((logs / "run.json").read_text())
    before = json.loads((logs / "before.json").read_text())
    assert before == json.loads((logs / "after.json").read_text())
    assert all(file_hash(Path(path)) == val for path, val in before.items())
    v1 = validate(run["v1"], "benchmark_v1", run["job"])
    v2 = validate(run["v2"], "benchmark_v2", run["job"])
    assert v2["parent"] == v1["id"]
    with db.connect() as con:
        print(
            "stage seconds",
            dict(
                con.execute(
                    "select stage,elapsed from stage_times where job=?", (run["job"],)
                )
            ),
        )
        assert con.execute("select count(*) from calls").fetchone()[0] == 0
    print("PASS", profile, "source files", len(before), "budget used 0")


if __name__ == "__main__":
    main()
