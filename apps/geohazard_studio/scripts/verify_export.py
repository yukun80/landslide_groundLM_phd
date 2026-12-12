"""按清单离线核对预览包与原始样本。"""

import hashlib
import json
import zipfile
from pathlib import Path

import rasterio

from backend.schemas import BenchmarkExport
from backend.settings import WORK


def verify(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        manifest = json.loads(z.read("manifest.json"))
        for name, expected in manifest["sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
        raw = json.loads(z.read("benchmark.json"))["samples"]
        assert raw == [
            json.loads(line) for line in z.read("benchmark.jsonl").splitlines()
        ]
        assert len(raw) == manifest["views"]
        errors = []
        counts = {}
        for row in raw:
            sample = BenchmarkExport.model_validate(row)
            assert sample.valid_mask in z.namelist() and sample.mask in z.namelist()
            combo = "+".join(sample.available_modalities)
            counts[combo] = counts.get(combo, 0) + 1
            assert set(row["layers"]) == set(sample.raw)
            for modal, source in sample.raw.items():
                assert Path(source).is_file()
                assert row["layers"][modal]["valid_mask"] in z.namelist()
                if modal not in ("InSAR", "DEM"):
                    continue
                with rasterio.open(source) as source_file:
                    values = source_file.read(1).astype(float)
                    assert values.shape == (128, 128)
                    if modal == "InSAR":
                        assert values.min() < 0 < values.max()
                    observed = row["layers"][modal]["stats"]
                    assert observed["count"] == values.size
                    errors.append(abs(observed["mean"] - values.mean()))
            if "InSAR" not in sample.raw:
                assert "insar_mean" not in str(row)
            if "DEM" not in sample.raw:
                assert "slope_deg" not in str(row)
            assert set(sample.atomic_facts.physical) <= set(sample.raw)
        assert max(errors) < 1e-5
        print(
            "package",
            path,
            "files",
            len(z.namelist()),
            "checksums",
            len(manifest["sha256"]),
        )
        print("view counts", counts, "max absolute mean error", max(errors))
        print("audit", json.loads(z.read("leakage_audit.json")))
        print("human_reviewed", sum(row["human_reviewed"] for row in raw))


if __name__ == "__main__":
    verify(max((WORK / "exports").glob("*.zip"), key=lambda p: p.stat().st_mtime_ns))
