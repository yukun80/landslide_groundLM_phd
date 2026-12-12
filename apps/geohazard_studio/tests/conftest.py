import os
import uuid
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

os.environ["STUDIO_TEST_PROFILE"] = "test" + uuid.uuid4().hex[:8]


@pytest.fixture
def synthetic(tmp_path: Path):
    from backend.core.adapters import create

    base = np.arange(256, dtype=np.float32).reshape(16, 16) - 128
    for name, arr in {
        "RGB": np.stack([np.arange(256, dtype=np.uint8).reshape(16, 16)] * 3),
        "DEM": base,
        "InSAR": base * 0.001,
        "mask": np.ones((16, 16), np.uint8),
    }.items():
        band = arr.copy()
        if band.ndim == 2:
            band = band[None]
        if name in ("DEM", "InSAR"):
            band[0, 0, :3] = [-9999, -32768, np.nan]
        with rasterio.open(
            tmp_path / (name + ".tif"),
            "w",
            driver="GTiff",
            width=16,
            height=16,
            count=len(band),
            dtype=band.dtype,
            crs=32648,
            transform=from_origin(500000, 3200000, 10, 10),
        ) as out:
            out.write(band)
    return create(
        "GeoTIFF",
        "signed",
        "train",
        tmp_path,
        {k: k + ".tif" for k in ["RGB", "DEM", "InSAR", "mask"]},
    )
