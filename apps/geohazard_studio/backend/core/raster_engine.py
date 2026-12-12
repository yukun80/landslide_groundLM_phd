import io
import os
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from pyproj import CRS, Geod
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window

from backend.schemas import Instance, SampleRecord
from backend.settings import WORK, digest, write_bytes


def png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def stats(values: np.ndarray, valid: np.ndarray) -> dict:
    selected = values[valid & np.isfinite(values)].astype(np.float64)
    if not selected.size:
        return {"count": 0}
    return {
        "count": int(selected.size),
        "min": float(selected.min()),
        "max": float(selected.max()),
        "mean": float(selected.mean()),
        "std": float(selected.std()),
    }


def read(sample: SampleRecord, layer: str) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(sample.paths[layer]) as dataset:
        win = Window(*sample.window) if sample.window else None
        if win and (
            win.col_off < 0
            or win.row_off < 0
            or win.col_off + win.width > dataset.width
            or win.row_off + win.height > dataset.height
        ):
            raise ValueError("窗口超出图层范围")
        data = dataset.read(window=win, masked=True)
        transform = dataset.window_transform(win) if win else dataset.transform
        valid = ~np.ma.getmaskarray(data).any(axis=0) & np.isfinite(data.data).all(
            axis=0
        )
        array = data.data
        if layer in ("InSAR", "DEM"):
            valid &= ~np.isin(array, [-9999, -32768]).any(axis=0)
            valid &= (np.abs(array.astype(float)) < 1e30).all(axis=0)
        if sample.flip_y and dataset.crs:
            array = array[:, ::-1]
            valid = valid[::-1]
            transform = (
                transform * Affine.translation(0, valid.shape[0]) * Affine.scale(1, -1)
            )
        ref = Affine(*sample.affine)
        shape = (sample.height, sample.width)
        if sample.crs and dataset.crs:
            if (
                dataset.crs != sample.crs
                or not ((~ref) * transform).almost_equals(Affine.identity(), 1e-6)
                or valid.shape != shape
            ):
                # 保留实测像元，不在数值轨上插值。
                aligned = np.zeros((array.shape[0], *shape), dtype=array.dtype)
                kept = np.zeros(shape, np.uint8)
                for source, dest in ((array, aligned), (valid.astype(np.uint8), kept)):
                    reproject(
                        source,
                        dest,
                        src_transform=transform,
                        src_crs=dataset.crs,
                        dst_transform=ref,
                        dst_crs=sample.crs,
                        resampling=Resampling.nearest,
                    )
                array, valid = aligned, kept.astype(bool)
                if not valid.any():
                    raise ValueError(f"{layer} 与 RGB 无有效重叠")
        elif valid.shape != shape:
            raise ValueError(f"{layer} 缺少配准依据且尺寸不同")
        if layer == "InSAR" and "coherent" in sample.paths:
            coherent, ok = read(sample, "coherent")
            valid &= (coherent > 0) & ok
        return (array[0] if array.shape[0] == 1 else np.moveaxis(array, 0, 2)), valid


def norm(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.zeros_like(values, dtype=np.uint8)
    lo, hi = np.percentile(values[valid], [2, 98])
    return np.clip(
        (np.where(valid, values, lo).astype(float) - lo) * 255 / max(hi - lo, 1e-10),
        0,
        255,
    ).astype(np.uint8)


def optical(sample: SampleRecord, layer: str = "RGB") -> np.ndarray:
    data, valid = read(sample, layer)
    if data.ndim == 2:
        data = np.repeat(data[:, :, None], 3, 2)
    if data.shape[2] == 2:
        data = np.dstack([data, data[:, :, 0]])
    data = data[:, :, :3].copy()
    if data.dtype != np.uint8:
        data = np.stack([norm(b, valid) for b in data.transpose(2, 0, 1)], axis=-1)
    data[~valid] = 0
    return data


def observed(sample: SampleRecord) -> np.ndarray:
    valid = read(sample, "RGB")[1]
    if "valid" in sample.paths:
        supplied, ok = read(sample, "valid")
        valid &= (supplied > 0) & ok
    return valid


def mask_path(sample: SampleRecord) -> Path:
    return WORK / "annotations" / f"{sample.id}-{sample.revision}.png"


def instance_pixels(sample: SampleRecord, instances: list[Instance]) -> np.ndarray:
    polygons = [
        {"type": "Polygon", "coordinates": part}
        for obj in instances
        for part in obj.polygon
    ]
    shape = (sample.height, sample.width)
    if not polygons:
        return np.zeros(shape, bool)
    return rasterize(polygons, out_shape=shape, dtype="uint8").astype(bool)


def mask(sample: SampleRecord) -> np.ndarray:
    if sample.mask_revision_hash:
        return instance_pixels(
            sample,
            [obj for obj in sample.working_instances if obj.label == "landslide"],
        )
    return legacy_mask(sample)


def legacy_mask(sample: SampleRecord) -> np.ndarray:
    if sample.revision or "mask" not in sample.paths:
        with Image.open(mask_path(sample)) as im:
            return np.asarray(im.convert("L")) > 0
    data, valid = read(sample, "mask")
    if data.ndim == 3:
        data = data[..., 0]
    return valid & (data > 0) & observed(sample)


def identify(sample: SampleRecord) -> None:
    image = optical(sample)
    if np.ptp(image) == 0:
        sample.warnings.append("光学图无对比度，需核验遮挡")
    thumbnail = np.asarray(
        Image.fromarray(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    )
    sample.dhash = int.from_bytes(
        np.packbits(thumbnail[:, 1:] > thumbnail[:, :-1]).tobytes(), "big"
    )
    sample.phash = perceptual_hash(image)
    sample.optical_sha256 = digest(image.tobytes())
    sample.image_sha256 = digest(
        b"".join(read(sample, m)[0].tobytes() for m in sample.available_modalities)
    )


def describe(sample: SampleRecord) -> None:
    with rasterio.open(sample.paths["RGB"]) as src:
        win = (
            Window(*sample.window)
            if sample.window
            else Window(0, 0, src.width, src.height)
        )
        sample.width, sample.height = int(win.width), int(win.height)
        if not 0 < sample.width * sample.height <= 16777216:
            raise ValueError("大景请指定最多 1600 万像素的窗口")
        transform = src.window_transform(win)
        if src.crs and not src.transform.is_identity:
            sample.crs = src.crs.to_string()
            sample.flip_y = transform.e > 0
            if sample.flip_y:
                transform = (
                    transform
                    * Affine.translation(0, sample.height)
                    * Affine.scale(1, -1)
                )
            corners = [
                transform * (x, y)
                for x in (0, sample.width)
                for y in (0, sample.height)
            ]
            xs, ys = zip(*corners)
            sample.footprint = list(
                transform_bounds(
                    src.crs, "EPSG:4326", min(xs), min(ys), max(xs), max(ys)
                )
            )
        else:
            sample.warnings.append("无地理坐标")
        sample.affine = list(transform)[:6]
    for m in ("RGB", "Before", "IR", "MS", "SAR", "DEM", "InSAR"):
        if m not in sample.paths:
            continue
        with rasterio.open(sample.paths[m]) as src:
            quantitative = (
                m in ("DEM", "InSAR")
                and src.count == 1
                and np.dtype(src.dtypes[0]).kind == "f"
            )
            unit = src.units[0] or (
                os.getenv("INSAR_UNIT") or None
                if m == "InSAR"
                else ("m" if m == "DEM" and quantitative else None)
            )
            nodata = src.nodata
            if nodata is not None and not np.isfinite(nodata):
                nodata = str(nodata)
            info = {
                "track": "physical_float32"
                if quantitative
                else "rendered_8bit"
                if m in ("DEM", "InSAR")
                else "image",
                "dtype": src.dtypes[0],
                "nodata": nodata,
                "is_quantitative": quantitative,
                "unit": unit if quantitative else None,
            }
        values, valid = read(sample, m)
        if quantitative:
            info["stats"] = stats(values, valid)
            if m == "InSAR":
                info["p98"] = (
                    float(np.percentile(np.abs(values[valid]), 98))
                    if valid.any()
                    else 0
                )
                if not unit:
                    sample.warnings.append("形变单位未标定")
        sample.layers[m] = info
        if valid.any():
            sample.available_modalities.append(m)
        else:
            sample.warnings.append(f"{m} 无有效观测")
    if not observed(sample).any():
        raise ValueError("光学影像有效区为空，请检查有效区掩码")
    if "RGB" not in sample.available_modalities:
        raise ValueError("光学影像无有效像素")
    identify(sample)


def terrain(
    sample: SampleRecord, values: np.ndarray, valid: np.ndarray
) -> dict[str, np.ndarray]:
    arr = np.where(valid, values, np.nan).astype(float)
    mean = cv2.blur(np.nan_to_num(arr), (31, 31)) / np.maximum(
        cv2.blur(valid.astype(float), (31, 31)), 1e-10
    )
    result = {"relative": arr - mean}
    if not sample.crs or min(arr.shape) < 2:
        return result
    transform = Affine(*sample.affine)
    x, y = transform * (sample.width / 2, sample.height / 2)
    crs = CRS(sample.crs)
    if crs.is_geographic:
        geod = Geod(ellps="WGS84")
        dx = geod.inv(x, y, x + transform.a, y)[2]
        dy = geod.inv(x, y, x, y + transform.e)[2]
    else:
        dx, dy = (
            abs(transform.a) * crs.axis_info[0].unit_conversion_factor,
            abs(transform.e) * crs.axis_info[1].unit_conversion_factor,
        )
    if min(dx, dy) <= 0 or transform.b or transform.d:
        return result
    result["pixel_m"] = np.array([dx, dy])
    south, east = np.gradient(arr, dy, dx)
    slope = np.arctan(np.hypot(south, east))
    aspect = np.arctan2(-east, south)
    result.update(
        slope=np.degrees(slope),
        aspect=np.where(slope > 0, np.degrees(aspect) % 360, np.nan),
    )
    result["shade"] = np.mean(
        [
            np.maximum(
                0,
                (np.cos(slope) + np.sin(slope) * np.cos(aspect - np.radians(angle)))
                / np.sqrt(2),
            )
            for angle in (225, 270, 315, 360)
        ],
        axis=0,
    )
    return result


def diverging(values: np.ndarray, valid: np.ndarray, limit: float) -> np.ndarray:
    ratio = np.clip(np.where(valid, values, 0) / max(limit, 1e-12), -1, 1)[..., None]
    colors = np.where(ratio < 0, [28, 91, 175], [190, 35, 49])
    return np.dstack(
        [
            (255 + (colors - 255) * np.abs(ratio)).astype(np.uint8),
            valid.astype(np.uint8) * 255,
        ]
    )


def render(sample: SampleRecord, view: str, scale: int = 0) -> Path:
    if scale not in (0, 30, 50, 100):
        raise ValueError("量程无效")
    if view not in {
        "RGB",
        "Before",
        "IR",
        "MS",
        "SAR",
        "DEM",
        "InSAR",
        "slope",
        "relative",
        "mask",
        "original",
        "valid",
    }:
        raise ValueError("视图无效")
    output = (
        WORK
        / "cache"
        / f"{sample.id}-{sample.mask_revision_hash or sample.revision if view == 'mask' else 0}-{view}-{scale}.png"
    )
    if (
        view == "InSAR"
        and scale
        and sample.layers.get("InSAR", {}).get("unit") not in ("mm/yr", "m/yr")
    ):
        raise ValueError("无单位，不能使用物理量程")
    if output.exists():
        return output
    if view == "original":
        image = (
            legacy_mask(sample.model_copy(update={"revision": 0})).astype(np.uint8)
            * 255
        )
    elif view in ("mask", "valid"):
        image = (mask(sample) if view == "mask" else observed(sample)).astype(
            np.uint8
        ) * 255
    else:
        layer = "DEM" if view in ("relative", "slope") else view
        if layer not in sample.layers:
            raise ValueError("该样本未提供此图层")
        info = sample.layers[layer]
        if not info["is_quantitative"]:
            if view != layer:
                raise ValueError("伪彩图不能派生地形数据")
            image = optical(sample, layer)
        else:
            values, valid = read(sample, layer)
            if layer == "InSAR":
                if scale and info["unit"] not in ("mm/yr", "m/yr"):
                    raise ValueError("单位未确认，只可使用对称原值量程")
                limit = (
                    scale / (1000 if info["unit"] == "m/yr" else 1)
                    if scale
                    else info["p98"]
                )
                image = diverging(values, valid, limit)
            else:
                fields = terrain(sample, values, valid)
                if view == "slope":
                    if "slope" not in fields:
                        raise ValueError("缺少可靠地理尺度")
                    valid &= np.isfinite(fields["slope"])
                    base = np.nan_to_num(fields["slope"] * 255 / 90).astype(np.uint8)
                else:
                    base = norm(fields["relative"], valid)
                color = cv2.applyColorMap(
                    base,
                    cv2.COLORMAP_INFERNO if view == "slope" else cv2.COLORMAP_VIRIDIS,
                )[:, :, ::-1]
                if view == "DEM" and "shade" in fields:
                    color = np.clip(
                        color
                        * (0.45 + 0.8 * np.nan_to_num(fields["shade"]))[:, :, None],
                        0,
                        255,
                    ).astype(np.uint8)
                image = np.dstack([color, valid.astype(np.uint8) * 255])
    write_bytes(output, png(image))
    return output


def perceptual_hash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    coeff = cv2.dct(reduced)[:8, :8]
    return np.packbits(coeff > np.median(coeff)).tobytes().hex()
