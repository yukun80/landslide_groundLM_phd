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
    compute_insar_contrast,
    infer_calibration_mode,
    instance_pixels,
    mask,
    observed,
    read,
    stats,
    terrain,
)
from backend.schemas import AtomicFacts, PolicyRole, ResolutionTier, SampleRecord
from backend.settings import WORK, digest, offline, write_json

NINE_GRID_NAMES: tuple[tuple[str, str, str], ...] = (
    ("左上", "中上", "右上"),
    ("左中", "中心", "右中"),
    ("左下", "中下", "右下"),
)


def nine_grid_label(cx: float, cy: float, width: int, height: int) -> str:
    col = min(2, max(0, int(cx * 3 / max(1, width))))
    row = min(2, max(0, int(cy * 3 / max(1, height))))
    return NINE_GRID_NAMES[row][col]


def area_grade_info(ratio: float) -> tuple[str, str]:
    if ratio <= 0:
        return "none", "无标注目标"
    elif ratio < 0.01:
        return "tiny", "极小范围"
    elif ratio < 0.05:
        return "small", "局部小范围"
    elif ratio < 0.20:
        return "medium", "中等范围"
    elif ratio < 0.40:
        return "large", "较大范围"
    else:
        return "very_large", "大面积范围"


def slope_grade_label(mean_slope: float) -> str:
    if mean_slope < 15.0:
        return "缓坡"
    elif mean_slope < 25.0:
        return "中等坡度"
    elif mean_slope < 35.0:
        return "较陡坡"
    else:
        return "陡坡"


def infer_resolution_tier(
    sample: SampleRecord, pixel_m: tuple[float, float] | None = None
) -> ResolutionTier:
    if pixel_m is not None and max(pixel_m) <= 2.5:
        return "high_res"
    elif max(sample.width, sample.height) >= 512:
        return "high_res"
    else:
        return "mid_low_res"


def infer_policy_role(sample: SampleRecord) -> PolicyRole:
    source_lower = sample.source.lower()
    if "landslide4sense" in source_lower or "gvlm" in source_lower:
        return "cross_domain_eval_only"
    else:
        return "dev_and_train"


def build_abstention_manifest(
    modalities: list[str],
    calibration_modes: dict[str, str],
    physical: dict[str, dict],
    geo: dict,
    resolution_tier: str,
) -> list[str]:
    """确定性生成当前视图的观测边界与拒答原因清单。"""
    manifest: list[str] = []
    dem_mode = calibration_modes.get("DEM", "none")
    if "DEM" not in modalities or dem_mode == "none":
        manifest.append("no_dem_modality")
    elif dem_mode == "display_only":
        manifest.append("dem_display_only_no_slope")
    elif not physical.get("DEM", {}).get("slope_deg", {}).get("count"):
        if physical.get("DEM", {}).get("count"):
            manifest.append("dem_no_crs_no_slope")
        else:
            manifest.append("dem_no_valid_pixels")
    else:
        pass
    insar_mode = calibration_modes.get("InSAR", "none")
    if "InSAR" not in modalities or insar_mode == "none":
        manifest.append("no_insar_modality")
    elif insar_mode == "display_only":
        manifest.append("insar_display_only_no_rate")
    elif not physical.get("InSAR", {}).get("count"):
        manifest.append("insar_no_valid_pixels")
    elif insar_mode == "uncalibrated_signed_float":
        manifest.append("insar_uncalibrated_no_absolute_rate")
    elif insar_mode == "relative_stretched":
        manifest.append("insar_relative_stretched_no_absolute_rate")
    else:
        pass
    if not geo.get("relationships"):
        manifest.append("no_vector_context")
    else:
        pass
    if resolution_tier == "mid_low_res":
        manifest.append("low_res_no_micro_landform")
    else:
        pass
    return manifest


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
    obs_mask = observed(sample)
    binary = mask(sample) & obs_mask
    rows = []
    instances = (
        numbering.targets(sample)
        if sample.mask_revision_hash
        else extract(binary, "raw")
    )
    touches_border = False
    for obj in instances:
        left, top, right, bottom = obj.bbox
        cx, cy = (left + right) / 2, (top + bottom) / 2
        if (
            left <= 2
            or top <= 2
            or right >= sample.width - 2
            or bottom >= sample.height - 2
        ):
            touches_border = True
        else:
            pass
        rows.append(
            {
                "id": obj.instance_id,
                "pixels": obj.area_px,
                "center": [cx, cy],
                "grid_position": nine_grid_label(cx, cy, sample.width, sample.height),
                "area_ratio": float(obj.area_px / max(1, int(obs_mask.sum()))),
            }
        )
    calibration_modes: dict[str, str] = {
        layer: infer_calibration_mode(sample, layer) for layer in ("DEM", "InSAR")
    }
    area_ratio = float(binary.sum() / max(1, int(obs_mask.sum())))
    area_code, area_label = area_grade_info(area_ratio)
    if binary.any():
        ys, xs = np.where(binary)
        primary_grid = nine_grid_label(
            float(xs.mean()), float(ys.mean()), sample.width, sample.height
        )
    else:
        primary_grid = "无"
    grid_area_pixels: dict[str, int] = {}
    for row in rows:
        grid_name = str(row["grid_position"])
        grid_area_pixels[grid_name] = grid_area_pixels.get(grid_name, 0) + int(
            row["pixels"]
        )
    covered_grids = [
        grid_name
        for grid_name, _ in sorted(
            grid_area_pixels.items(), key=lambda pair: -pair[1]
        )
    ]
    result = AtomicFacts(
        sample_id=sample.unit_id,
        based_on_mask_hash=sample.mask_revision_hash,
        revision=sample.basis_revision,
        available_modalities=sample.available_modalities,
        mask_pixels=int(binary.sum()),
        geo={"status": "geo_context_unavailable"},
        instances=rows,
        calibration_modes=calibration_modes,
    )
    result.quality_flags = [w for w in sample.warnings if "无对比度" in w]
    pixel_m: tuple[float, float] | None = None
    all_hazard_mask = (
        instance_pixels(sample, sample.working_instances)
        if sample.mask_revision_hash and sample.working_instances
        else binary
    )
    for layer in ("DEM", "InSAR"):
        if (
            layer not in sample.available_modalities
            or not sample.layers[layer]["is_quantitative"]
        ):
            continue
        else:
            pass
        values, usable = read(sample, layer)
        valid = usable & binary
        part = stats(values, valid)
        layer_mode = calibration_modes[layer]
        part.update(
            unit=sample.layers[layer]["unit"],
            coverage=float(valid.sum() / max(1, binary.sum())),
            calibration_mode=layer_mode,
        )
        if layer == "DEM" and part["count"]:
            part["relief_m"] = part["max"] - part["min"]
            fields = terrain(sample, values, usable)
            if "pixel_m" in fields:
                pixel_m = (float(fields["pixel_m"][0]), float(fields["pixel_m"][1]))
            else:
                pass
            if "slope" in fields:
                slope_stats = stats(fields["slope"], valid)
                slope_valid = fields["slope"][valid & np.isfinite(fields["slope"])]
                if slope_valid.size:
                    slope_stats["p90"] = float(np.percentile(slope_valid, 90))
                    slope_stats["steep_ratio_gt25"] = float(np.mean(slope_valid >= 25.0))
                    slope_stats["slope_grade"] = slope_grade_label(slope_stats["mean"])
                else:
                    pass
                part["slope_deg"] = slope_stats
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
                else:
                    pass
            else:
                pass
        else:
            pass
        if layer == "InSAR" and part["count"]:
            part["relative_shift"] = part["mean"] - float(np.median(values[usable]))
            part["contrast"] = compute_insar_contrast(
                values,
                usable,
                binary,
                all_hazard_mask,
                layer_mode,
                sample.layers[layer].get("unit"),
            )
            if layer_mode == "calibrated_physical":
                factor = 1000.0 if sample.layers[layer].get("unit") == "m/yr" else 1.0
                selected_mm = values[valid & np.isfinite(values)].astype(np.float64) * factor
                part["velocity_mm_yr_mean"] = float(np.mean(selected_mm))
                part["velocity_mm_yr_median"] = float(np.median(selected_mm))
                part["velocity_mm_yr_p90_abs"] = float(
                    np.percentile(np.abs(selected_mm), 90)
                )
            else:
                pass
            for row, obj in zip(result.instances, instances):
                vals = values[instance_pixels(sample, [obj]) & valid]
                if vals.size:
                    row["insar_mean"] = float(np.mean(vals, dtype=np.float64))
                else:
                    pass
        else:
            pass
        result.physical[layer] = part
    res_tier = infer_resolution_tier(sample, pixel_m)
    result.spatial = {
        "width": sample.width,
        "height": sample.height,
        "resolution_tier": res_tier,
        "policy_role": infer_policy_role(sample),
        "instance_count": len(rows),
        "area_ratio": area_ratio,
        "area_grade_code": area_code,
        "area_grade_label": area_label,
        "primary_grid_position": primary_grid,
        "covered_grid_positions": covered_grids,
        "touches_border": touches_border,
    }
    if not sample.crs:
        result.geo["osm_status"] = "skipped_no_crs"
        result.abstention_manifest = build_abstention_manifest(
            result.available_modalities,
            result.calibration_modes,
            result.physical,
            result.geo,
            res_tier,
        )
        return result
    else:
        pass
    collection = vectors(sample)
    result.geo = {
        "status": "not_loaded" if not collection["source"] else "empty",
        "source": collection["source"],
        "osm_status": sample.osm_status,
    }
    if not collection["features"]:
        result.abstention_manifest = build_abstention_manifest(
            result.available_modalities,
            result.calibration_modes,
            result.physical,
            result.geo,
            res_tier,
        )
        return result
    else:
        pass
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
        result.abstention_manifest = build_abstention_manifest(
            result.available_modalities,
            result.calibration_modes,
            result.physical,
            result.geo,
            res_tier,
        )
        return result
    else:
        pass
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
    result.abstention_manifest = build_abstention_manifest(
        result.available_modalities,
        result.calibration_modes,
        result.physical,
        result.geo,
        res_tier,
    )
    return result
