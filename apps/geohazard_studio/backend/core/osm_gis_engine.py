import io
import json
import math
import os
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
from affine import Affine
from pyproj import CRS, Transformer
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import transform

from backend.core import numbering
from backend.core.instance_engine import extract
from backend.core.raster_engine import (
    instance_pixels,
    mask,
    observed,
    read,
    stats,
    terrain,
)
from backend.schemas import AtomicFacts, SampleRecord
from backend.settings import WORK, digest, offline, write_json


def vector_path(sample: SampleRecord) -> Path:
    return WORK / "cache" / f"local-{sample.id}.geojson"


def bounds(sample: SampleRecord) -> list[float]:
    west, south, east, north = sample.footprint
    dy = 0.0046
    dx = dy / max(0.05, math.cos(math.radians((south + north) / 2)))
    return [round(v, 7) for v in (south - dy, west - dx, north + dy, east + dx)]


def cache_path(sample: SampleRecord) -> Path:
    return WORK / "cache" / ("osm-" + digest(str(bounds(sample))) + ".geojson")


def category(tags: dict) -> str:
    if "building" in tags:
        return "building"
    if tags.get("natural") == "water" or "waterway" in tags:
        return "water"
    if "highway" in tags:
        return "road"
    return tags.get("kind", "facility")


def fetch(sample: SampleRecord) -> dict:
    if not sample.footprint:
        return {"status": "geo_context_unavailable"}
    target = cache_path(sample)
    if target.exists():
        return {
            "status": "cached",
            "count": len(json.loads(target.read_text())["features"]),
        }
    if offline():
        return {"status": "offline", "message": "离线模式，未连接外部地图"}
    bbox = ",".join(map(str, bounds(sample)))
    query = (
        "[out:json][timeout:12];("
        + "".join(
            f"way[{k}]({bbox});"
            for k in ("highway", "building", "waterway", "natural=water", "amenity")
        )
        + ");out geom;"
    )
    errors = []
    for i, url in enumerate(
        os.getenv(
            "OVERPASS_URLS",
            "https://overpass-api.de/api/interpreter,https://overpass.kumi.systems/api/interpreter",
        ).split(",")[:3]
    ):
        if i:
            time.sleep(0.5 * 2 ** (i - 1))
        try:
            response = httpx.get(
                url.strip(),
                params={"data": query},
                timeout=18,
                headers={"User-Agent": "GeoHazardStudio/1.0 (local GIS)"},
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("remark"):
                raise ValueError("不完整响应")
            features = []
            for way in payload["elements"]:
                points = [(p["lon"], p["lat"]) for p in way.get("geometry", []) if p]
                if len(points) < 2:
                    continue
                kind = category(way["tags"])
                geom = (
                    Polygon(points)
                    if len(points) > 3 and points[0] == points[-1] and kind != "road"
                    else LineString(points)
                )
                if not geom.is_valid:
                    geom = geom.buffer(0)
                if not geom.is_empty:
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": mapping(geom),
                            "properties": {"kind": kind, "osm_id": way["id"]},
                        }
                    )
            write_json(
                target,
                {
                    "type": "FeatureCollection",
                    "features": features,
                    "source": "© OpenStreetMap contributors",
                    "endpoint": url,
                    "bbox": bounds(sample),
                    "time": datetime.now(UTC).isoformat(),
                },
            )
            return {
                "status": "downloaded" if features else "empty",
                "count": len(features),
            }
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as error:
            errors.append(
                f"{url} {type(error).__name__} {getattr(getattr(error, 'response', None), 'status_code', '')}"
            )
    write_json(WORK / "logs" / f"osm-{sample.id}.json", errors)
    return {
        "status": "offline",
        "message": "地图服务不可用，请导入本地矢量",
        "errors": errors,
    }


def upload(sample: SampleRecord, name: str, content: bytes) -> int:
    if not sample.crs:
        raise ValueError("样本没有地理坐标")
    if len(content) > 20_000_000:
        raise ValueError("请使用小于 20 MB 的数据")
    if name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(content)) as zipped:
            if sum(f.file_size for f in zipped.infolist()) > 80_000_000 or any(
                Path(f.filename).suffix.lower()
                not in (".shp", ".shx", ".prj", ".dbf", ".cpg", ".qix")
                for f in zipped.infolist()
                if not f.is_dir()
            ):
                raise ValueError("仅可上传一套 Shapefile 压缩包")
        frame = gpd.read_file(io.BytesIO(content), engine="pyogrio")
        if not frame.crs:
            raise ValueError("缺少 .prj 投影文件")
        features = json.loads(frame.to_crs(4326).to_json())["features"]
    else:
        features = json.loads(content)["features"]
    clean = []
    for f in features:
        geom = shape(f["geometry"])
        if (
            not geom.is_valid
            or geom.is_empty
            or any(
                abs(v) > (180 if i % 2 == 0 else 90) for i, v in enumerate(geom.bounds)
            )
        ):
            raise ValueError("请提供有效的 WGS84 几何")
        clean.append(
            {
                "type": "Feature",
                "geometry": mapping(geom),
                "properties": {"kind": category(f.get("properties") or {})},
            }
        )
    write_json(
        vector_path(sample),
        {
            "type": "FeatureCollection",
            "features": clean,
            "source": "local",
            "sha256": digest(content),
        },
    )
    return len(clean)


def vectors(sample: SampleRecord) -> dict:
    if sample.footprint:
        files = [vector_path(sample)]
        if not sample.mask_revision_hash or sample.osm_status not in (
            "disabled_by_config",
            "skipped_no_crs",
            "offline",
        ):
            files.append(cache_path(sample))
        for file in files:
            if file.exists():
                return json.loads(file.read_text())
    return {"features": [], "source": None}


def pixel_vectors(sample: SampleRecord) -> list[dict]:
    if not sample.crs:
        return []
    project = Transformer.from_crs(4326, sample.crs, always_xy=True).transform
    inverse = ~Affine(*sample.affine)
    result = []
    for feature in vectors(sample)["features"]:
        geom = transform(project, shape(feature["geometry"]))
        pixels = transform(lambda x, y: inverse * (x, y), geom)
        result.append(
            {"kind": category(feature["properties"]), "geometry": mapping(pixels)}
        )
    return result


def distances(polygon, frame: gpd.GeoDataFrame) -> dict:
    result = {}
    if polygon.is_empty or frame.empty:
        return result
    for kind, group in frame.groupby("kind"):
        d = group.distance(polygon)
        result[kind] = {
            "distance_m": float(d.min()),
            "intersect": int((d == 0).sum()),
            "within_m": {
                str(radius): int((d <= radius).sum()) for radius in (50, 100, 500)
            },
        }
    return result


def descent(
    values: np.ndarray,
    usable: np.ndarray,
    target: np.ndarray,
    metric: tuple[float, float],
) -> list[list[int]]:
    """从标注内最高有效点逐格追踪最陡下降，遇到洼地或边界即停。"""
    row, col = np.unravel_index(
        np.argmax(np.where(target, values, -np.inf)), values.shape
    )
    route = [[int(col), int(row)]]
    dx, dy = metric
    while 0 < row < values.shape[0] - 1 and 0 < col < values.shape[1] - 1:
        best = 0.0
        step = None
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if (not i and not j) or not usable[row + i, col + j]:
                    continue
                gradient = (
                    float(values[row, col]) - float(values[row + i, col + j])
                ) / math.hypot(j * dx, i * dy)
                if gradient > best:
                    best, step = gradient, (i, j)
        if step is None:
            break
        row += step[0]
        col += step[1]
        route.append([int(col), int(row)])
    return route


def facts(sample: SampleRecord) -> AtomicFacts:
    binary = mask(sample) & observed(sample)
    rows = []
    instances = (
        numbering.targets(sample)
        if sample.mask_revision_hash
        else extract(binary, "raw")
    )
    for obj in instances:
        left, top, right, bottom = obj.bbox
        rows.append(
            {
                "id": obj.instance_id,
                "pixels": obj.area_px,
                "center": [(left + right) / 2, (top + bottom) / 2],
            }
        )
    result = AtomicFacts(
        sample_id=sample.unit_id,
        based_on_mask_hash=sample.mask_revision_hash,
        revision=sample.basis_revision,
        available_modalities=sample.available_modalities,
        mask_pixels=int(binary.sum()),
        geo={"status": "geo_context_unavailable"},
        instances=rows,
    )
    result.quality_flags = [w for w in sample.warnings if "无对比度" in w]
    for layer in ("DEM", "InSAR"):
        if (
            layer not in sample.available_modalities
            or not sample.layers[layer]["is_quantitative"]
        ):
            continue
        values, usable = read(sample, layer)
        valid = usable & binary
        part = stats(values, valid)
        part.update(
            unit=sample.layers[layer]["unit"],
            coverage=float(valid.sum() / max(1, binary.sum())),
        )
        if layer == "DEM" and part["count"]:
            part["relief_m"] = part["max"] - part["min"]
            fields = terrain(sample, values, usable)
            if "slope" in fields:
                part["slope_deg"] = stats(fields["slope"], valid)
                part["downslope_path_xy"] = descent(
                    values, usable, valid, tuple(fields["pixel_m"])
                )
                aspect = np.radians(fields["aspect"][valid])
                aspect = aspect[np.isfinite(aspect)]
                if aspect.size:
                    part["downslope_deg"] = float(
                        np.degrees(
                            np.arctan2(np.sin(aspect).mean(), np.cos(aspect).mean())
                        )
                        % 360
                    )
        if layer == "InSAR" and part["count"]:
            part["relative_shift"] = part["mean"] - float(np.median(values[usable]))
            for row, obj in zip(result.instances, instances):
                vals = values[instance_pixels(sample, [obj]) & valid]
                if vals.size:
                    row["insar_mean"] = float(np.mean(vals, dtype=np.float64))
        result.physical[layer] = part
    if not sample.crs:
        result.geo["osm_status"] = "skipped_no_crs"
        return result
    collection = vectors(sample)
    result.geo = {
        "status": "not_loaded" if not collection["source"] else "empty",
        "source": collection["source"],
        "osm_status": sample.osm_status,
    }
    if not collection["features"]:
        return result
    west, south, east, north = sample.footprint
    local = CRS.from_proj4(
        f"+proj=aeqd +lat_0={(north + south) / 2} +lon_0={(east + west) / 2} +datum=WGS84 +units=m"
    )
    frame = gpd.GeoDataFrame.from_features(collection["features"], crs=4326).to_crs(
        local
    )
    result.geo.update(
        status="ready",
        count=len(frame),
        source_hash=digest(json.dumps(collection, sort_keys=True)),
    )
    if not binary.any():
        return result
    affine = Affine(*sample.affine)
    objects = [
        {
            "geometry": Polygon(
                [affine * tuple(pt) for pt in part[0]],
                [[affine * tuple(pt) for pt in ring] for ring in part[1:]],
            ),
            "instance": obj.instance_id,
        }
        for obj in instances
        for part in obj.polygon
    ]
    groups = (
        gpd.GeoDataFrame(objects, crs=sample.crs).to_crs(local).dissolve(by="instance")
    )
    result.geo["relationships"] = distances(groups.geometry.union_all(), frame)
    by_id = {row["id"]: row for row in result.instances}
    for idx, geom in groups.geometry.items():
        by_id[idx]["relationships"] = distances(geom, frame)
    return result
