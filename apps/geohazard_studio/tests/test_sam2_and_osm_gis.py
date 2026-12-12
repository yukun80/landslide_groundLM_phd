import io
import json

import httpx
import numpy as np
import pytest
from pyproj import Transformer

from backend.core import osm_gis_engine as gis
from backend.core.adapters import from_list
from backend.core.sam2_service import Prompt, Segmentation


def test_missing_and_mock(synthetic, monkeypatch):
    engine = Segmentation()
    monkeypatch.setenv("SAM2_CHECKPOINT", "")
    with pytest.raises(ValueError, match="SAM2_CHECKPOINT"):
        engine.encode(synthetic)
    with pytest.raises(ValueError):
        engine.predict(synthetic, Prompt(id=synthetic.id))
    with pytest.raises(ValueError):
        engine.predict(synthetic, Prompt(id=synthetic.id, points=[(900, 200, 1)]))

    class Fake:
        def predict(self, **kwargs):
            return np.ones((1, 16, 16), np.float32), np.array([0.8]), None

    engine.recent["test"] = Fake()
    monkeypatch.setattr(engine, "encode", lambda sample: {"device": "mock"})
    assert engine.predict(synthetic, Prompt(id=synthetic.id, points=[(5, 5, 1)]))[
        "polygons"
    ]


def test_no_geo(monkeypatch):
    s = from_list("GDCLD", "train", [0])[0]
    monkeypatch.setattr(
        httpx, "get", lambda *args, **kwargs: pytest.fail("unexpected network")
    )
    assert (
        gis.fetch(s)["status"]
        == gis.facts(s).geo["status"]
        == "geo_context_unavailable"
    )


def test_offline_empty_cache(synthetic, monkeypatch):
    calls = []

    def timeout(url, **kwargs):
        calls.append(url)
        raise httpx.ReadTimeout("test")

    monkeypatch.setenv("STUDIO_OFFLINE", "0")
    monkeypatch.setenv("OVERPASS_URLS", "https://example.test/1,https://example.test/2")
    monkeypatch.setattr(httpx, "get", timeout)
    monkeypatch.setattr(gis.time, "sleep", lambda seconds: None)
    assert gis.fetch(synthetic)["status"] == "offline" and len(calls) == 2
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, **k: httpx.Response(
            200, request=httpx.Request("GET", url), json={"elements": []}
        ),
    )
    assert gis.fetch(synthetic)["status"] == "empty"
    monkeypatch.setattr(httpx, "get", timeout)
    assert gis.fetch(synthetic)["status"] == "cached" and len(calls) == 2
    assert gis.facts(synthetic).geo["status"] == "empty"


def test_metric_vectors(synthetic):
    project = Transformer.from_crs(32648, 4326, always_xy=True).transform
    features = []
    for meters in [25, 75, 220, 720]:
        coords = [project(500160 + meters, y) for y in (3199800, 3200000)]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"highway": "road"},
            }
        )
    content = json.dumps({"type": "FeatureCollection", "features": features}).encode()
    assert gis.upload(synthetic, "local.geojson", content) == 4
    relation = gis.facts(synthetic).geo["relationships"]["road"]
    assert abs(relation["distance_m"] - 25) < 0.05
    assert relation["within_m"] == {"50": 1, "100": 2, "500": 3}
    assert len(gis.pixel_vectors(synthetic)) == 4


def test_shapefile_zip(synthetic, tmp_path):
    import zipfile

    import geopandas as gpd
    from shapely.geometry import Point

    folder = tmp_path / "shape"
    folder.mkdir()
    gpd.GeoDataFrame(
        {"kind": ["building"]}, geometry=[Point(500010, 3199970)], crs=32648
    ).to_file(folder / "a.shp")
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        for p in folder.iterdir():
            archive.write(p, p.name)
    assert gis.upload(synthetic, "input.zip", content.getvalue()) == 1
    assert gis.facts(synthetic).geo["relationships"]["building"]["intersect"] == 1


def test_downslope_and_conditional_segmentation(synthetic, tmp_path):
    from PIL import Image

    from backend.core.benchmark_exporter import make_tasks

    grid = np.arange(25, dtype=float).reshape(5, 5)
    origin = np.zeros((5, 5), bool)
    origin[2, 2] = True
    assert gis.descent(grid, np.ones_like(origin), origin, (10, 10)) == [
        [2, 2],
        [2, 1],
        [2, 0],
    ]
    project = Transformer.from_crs(32648, 4326, always_xy=True).transform
    coords = [project(500235, y) for y in (3199800, 3200000)]
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"kind": "road"},
        }
    ]
    gis.upload(
        synthetic, "fixture.geojson", json.dumps({"features": features}).encode()
    )
    (tmp_path / synthetic.id).mkdir()
    f = gis.facts(synthetic)
    tasks = make_tasks(f, synthetic, "mask.png", tmp_path, True)
    assert f.instances[0]["insar_mean"] > 0
    assert abs(f.instances[0]["relationships"]["road"]["distance_m"] - 75) < 0.05
    assert tasks["T3"]["target_ids"] == [1]
    assert len(tasks["T3"]["conditions"]) == 4
    a = tmp_path / synthetic.id
    assert np.array(Image.open(a / "road50.png")).sum() == 0
    assert np.array(Image.open(a / "road100.png")).min() == 255
    assert np.array(Image.open(a / "negative100.png")).max() == 0
