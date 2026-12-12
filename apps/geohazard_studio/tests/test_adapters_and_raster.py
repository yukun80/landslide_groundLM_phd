import json

import numpy as np
import pytest
import rasterio
from PIL import Image

from backend.core.adapters import ImportRequest, from_list, ingest
from backend.core.raster_engine import diverging, read, render, stats


def test_signed(synthetic):
    for m, factor in [("DEM", 1), ("InSAR", 0.001)]:
        values, valid = read(synthetic, m)
        expected = (np.arange(-125, 128, dtype=np.float32) * factor).astype(float)
        assert valid.sum() == 253 and not valid[0, :3].any()
        assert np.allclose(values[valid], expected, rtol=0, atol=1e-6)
        summary = stats(values, valid)
        assert abs(summary["mean"] - expected.mean()) < 1e-5
        assert stats(values, ~np.ones_like(valid)) == {"count": 0}
    for v in ("DEM", "relative", "slope", "InSAR"):
        im = np.array(Image.open(render(synthetic, v)))
        assert not im[0, :3, 3].any()
    with pytest.raises(ValueError):
        render(synthetic, "InSAR", 30)
    rgb = diverging(np.array([[-1.0, 0.0, 1.0]]), np.ones((1, 3), bool), 1)[0]
    assert list(rgb[1]) == [255] * 4 and rgb[0, 2] > rgb[0, 0] and rgb[2, 0] > rgb[2, 2]


def test_real_lists():
    for s in from_list("mm-dataset", "train", [0, 2]) + from_list(
        "mm-dataset", "val", [0, 1]
    ):
        assert s.flip_y and s.footprint[1] < s.footprint[3]
        for m in ["InSAR", "DEM", "mask"]:
            arr, valid = read(s, m)
            with rasterio.open(s.paths[m]) as src:
                expected = src.read(1)[::-1]
            np.testing.assert_array_equal(arr, expected)
            if m == "InSAR":
                assert arr.min() < 0 < arr.max()
                assert (
                    abs(
                        s.layers[m]["stats"]["mean"]
                        - np.mean(expected[valid], dtype=np.float64)
                    )
                    < 1e-5
                )
    assert not from_list("GDCLD", "train", [0])[0].crs
    scene = ingest(ImportRequest(source="GVLM", count=1))[0]
    assert (
        set(scene.available_modalities) == {"RGB", "Before"}
        and scene.window
        and scene.split == "test"
    )


def test_formats(synthetic, monkeypatch, tmp_path):
    from backend.core.raster_engine import mask

    monkeypatch.setenv("IMPORT_ROOT", str(tmp_path))
    coords = [[2, 2], [7, 2], [7, 7], [2, 7]]
    for mode, content in [
        ("LabelMe", {"imagePath": "RGB.tif", "shapes": [{"points": coords}]}),
        (
            "COCO",
            {
                "images": [{"file_name": "RGB.tif", "id": 1}],
                "annotations": [
                    {"image_id": 1, "segmentation": [[2, 2, 7, 2, 7, 7, 2, 7]]}
                ],
            },
        ),
        (
            "GeoTIFF",
            {
                "samples": [
                    {
                        "id": "test",
                        "paths": {"RGB": "RGB.tif"},
                        "geojson": "footprint.geojson",
                    }
                ]
            },
        ),
    ]:
        w, s, e, n = synthetic.footprint
        (tmp_path / "footprint.geojson").write_text(
            json.dumps(
                {
                    "features": [
                        {
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [
                                    [[w, s], [e, s], [e, n], [w, n], [w, s]]
                                ],
                            }
                        }
                    ]
                }
            )
        )
        (tmp_path / "a.json").write_text(json.dumps(content))
        record = ingest(ImportRequest(source=mode, index="a.json"))[0]
        assert mask(record).sum() == (256 if mode == "GeoTIFF" else 36)
    with pytest.raises(ValueError):
        ingest(ImportRequest(source="GeoTIFF", index="../other.json"))


def test_nonquantitative_and_all_invalid(tmp_path):
    from backend.core.adapters import create
    from backend.core.osm_gis_engine import facts

    arr = np.arange(256, dtype=np.uint8).reshape(16, 16)
    Image.fromarray(arr).save(tmp_path / "rgb.png")
    Image.fromarray(arr).save(tmp_path / "encoded.png")
    with rasterio.open(
        tmp_path / "void.tif",
        "w",
        driver="GTiff",
        width=16,
        height=16,
        count=1,
        dtype="float32",
        nodata=-9999,
    ) as src:
        src.write(np.full((16, 16), -9999, np.float32), 1)
    s = create(
        "GeoTIFF",
        "test",
        "val",
        tmp_path,
        {"RGB": "rgb.png", "DEM": "void.tif", "InSAR": "encoded.png"},
    )
    assert not s.layers["InSAR"]["is_quantitative"]
    assert s.layers["DEM"]["stats"] == {"count": 0}
    assert "DEM" not in s.available_modalities
    assert facts(s).physical == {}
    with pytest.raises(ValueError):
        render(s, "InSAR", 50)


def test_coco_runs():
    from backend.core.adapters import decode_runs

    expected = np.array([[0, 255, 0], [255, 0, 255]])
    for code in ("122O", [1, 2, 2, 1]):
        np.testing.assert_array_equal(
            decode_runs({"size": [2, 3], "counts": code}, (2, 3)), expected
        )
