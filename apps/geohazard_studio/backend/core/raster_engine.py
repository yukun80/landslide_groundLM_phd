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

from backend.schemas import CalibrationMode, Instance, SampleRecord
from backend.settings import WORK, digest, write_bytes

# 基于全量 1,400 张 mm-dataset 背景 MAD 实测（p50=0.00325, p10=0.0000）设定的经验底噪下限。
INSAR_FLOAT_MAD_FLOOR: float = 0.003
INSAR_FLOAT_DELTA_MODERATE: float = 0.005
INSAR_FLOAT_DELTA_SIGNIFICANT: float = 0.010


def infer_calibration_mode(
    sample: SampleRecord, layer: str
) -> CalibrationMode:
    """根据图层元数据、dtype 与单位状态推导定标模式（兼容旧库记录）。"""
    if layer not in sample.available_modalities or layer not in sample.layers:
        return "none"
    else:
        pass
    info = sample.layers[layer]
    explicit = info.get("calibration_mode")
    if explicit in (
        "none",
        "display_only",
        "relative_stretched",
        "uncalibrated_signed_float",
        "calibrated_physical",
    ):
        return explicit
    else:
        pass
    quantitative = bool(info.get("is_quantitative"))
    unit = info.get("unit")
    if layer == "DEM":
        if quantitative and sample.crs:
            return "calibrated_physical"
        elif quantitative:
            return "uncalibrated_signed_float"
        else:
            return "display_only"
    elif layer == "InSAR":
        if quantitative and unit in ("mm/yr", "m/yr"):
            return "calibrated_physical"
        elif quantitative:
            layer_stats = info.get("stats") or {}
            min_val = layer_stats.get("min")
            max_val = layer_stats.get("max")
            if isinstance(min_val, (int, float)) and min_val < 0:
                return "uncalibrated_signed_float"
            elif (
                isinstance(min_val, (int, float))
                and isinstance(max_val, (int, float))
                and 0.0 <= min_val
                and max_val <= 1.0
            ):
                return "relative_stretched"
            else:
                return "uncalibrated_signed_float"
        else:
            return "display_only"
    else:
        return "display_only"


def compute_insar_contrast(
    values: np.ndarray,
    usable: np.ndarray,
    target_mask: np.ndarray,
    all_hazard_mask: np.ndarray,
    calibration_mode: CalibrationMode,
    unit: str | None = None,
) -> dict[str, object]:
    """计算符号对称、带经验底噪门槛与局部高分位检测的掩膜-环带形变对比度。"""
    valid_in = usable & target_mask & np.isfinite(values)
    inside_vals = values[valid_in].astype(np.float64)
    if inside_vals.size == 0:
        return {
            "contrast_level": "insufficient_background",
            "relative_sign": "neutral",
            "anomaly_trigger": "none",
            "contrast_reference": "none",
            "ring_valid_px": 0,
            "bg_valid_px": 0,
        }
    else:
        pass
    height, width = values.shape[:2]
    mask_u8 = target_mask.astype(np.uint8)
    r_in = 2
    r_out = max(6, round(0.12 * min(height, width)))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
    k_out = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1)
    )
    dilated_in = cv2.dilate(mask_u8, k_in) > 0
    dilated_out = cv2.dilate(mask_u8, k_out) > 0
    excluded = all_hazard_mask | target_mask
    ring_valid = dilated_out & (~dilated_in) & usable & (~excluded) & np.isfinite(values)
    ring_px = int(ring_valid.sum())
    mask_fraction = float(valid_in.sum() / max(1, int(usable.sum())))
    min_ring_px = max(100, int(0.5 * inside_vals.size))
    if ring_px >= min_ring_px and mask_fraction <= 0.35:
        bg_mask = ring_valid
        reference = "ring_buffer"
    else:
        bg_mask = usable & (~excluded) & np.isfinite(values)
        reference = "full_background"
    bg_vals = values[bg_mask].astype(np.float64)
    bg_px = int(bg_vals.size)
    if bg_px < 50:
        return {
            "contrast_level": "insufficient_background",
            "relative_sign": "neutral",
            "anomaly_trigger": "none",
            "contrast_reference": "insufficient_bg",
            "ring_valid_px": ring_px,
            "bg_valid_px": bg_px,
        }
    else:
        pass
    median_in = float(np.median(inside_vals))
    median_bg = float(np.median(bg_vals))
    mad_bg = float(1.4826 * np.median(np.abs(bg_vals - median_bg)))
    if calibration_mode == "calibrated_physical" and unit == "mm/yr":
        mad_floor = 3.0
        delta_mod = 5.0
        delta_sig = 10.0
    elif calibration_mode == "relative_stretched":
        mad_floor = 0.03
        delta_mod = 0.05
        delta_sig = 0.10
    else:
        mad_floor = INSAR_FLOAT_MAD_FLOOR
        delta_mod = INSAR_FLOAT_DELTA_MODERATE
        delta_sig = INSAR_FLOAT_DELTA_SIGNIFICANT
    effective_scale = max(mad_bg, mad_floor)
    delta_median = median_in - median_bg
    robust_zscore = delta_median / effective_scale
    signed_deltas = inside_vals - median_bg
    abs_deltas = np.abs(signed_deltas)
    p85_abs_delta = float(np.percentile(abs_deltas, 85))
    p90_abs_delta = float(np.percentile(abs_deltas, 90))
    q10_delta = float(np.percentile(signed_deltas, 10))
    q90_delta = float(np.percentile(signed_deltas, 90))
    dominant_tail_delta = q90_delta if abs(q90_delta) >= abs(q10_delta) else q10_delta
    p90_zscore = p90_abs_delta / effective_scale
    if abs(delta_median) >= delta_mod:
        dominant_sign = -1.0 if delta_median < 0 else 1.0
    else:
        dominant_sign = -1.0 if dominant_tail_delta < 0 else 1.0
    coherent_sign_ratio = float(
        np.mean((signed_deltas * dominant_sign) >= effective_scale)
    )
    global_sig = abs(delta_median) >= delta_sig and abs(robust_zscore) >= 2.0
    local_sig = (
        p90_abs_delta >= delta_sig * 1.5
        and p90_zscore >= 3.0
        and coherent_sign_ratio >= 0.30
    )
    global_mod = abs(delta_median) >= delta_mod and abs(robust_zscore) >= 1.2
    local_mod = (
        p90_abs_delta >= delta_sig
        and p90_zscore >= 2.0
        and coherent_sign_ratio >= 0.25
    )
    if global_sig or local_sig:
        contrast_level = "significant_anomaly"
        trigger = "global_median" if global_sig else "local_high_percentile"
        sign_ref = delta_median if global_sig else dominant_tail_delta
        relative_sign = "negative" if sign_ref < 0 else "positive"
    elif global_mod or local_mod:
        contrast_level = "moderate_anomaly"
        trigger = "global_median" if global_mod else "local_high_percentile"
        sign_ref = delta_median if global_mod else dominant_tail_delta
        relative_sign = "negative" if sign_ref < 0 else "positive"
    else:
        contrast_level = "no_significant_difference"
        trigger = "none"
        relative_sign = "neutral"
    return {
        "contrast_level": contrast_level,
        "relative_sign": relative_sign,
        "anomaly_trigger": trigger,
        "contrast_reference": reference,
        "ring_valid_px": ring_px,
        "bg_valid_px": bg_px,
        "median_in": median_in,
        "median_bg": median_bg,
        "mad_bg": mad_bg,
        "effective_scale": effective_scale,
        "abs_delta_floor_moderate": delta_mod,
        "abs_delta_floor_significant": delta_sig,
        "delta_median": delta_median,
        "robust_zscore": robust_zscore,
        "p85_abs_delta": p85_abs_delta,
        "p90_abs_delta": p90_abs_delta,
        "p90_zscore": p90_zscore,
        "coherent_sign_ratio": coherent_sign_ratio,
    }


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
            sample.target_instances,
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
            if m in ("DEM", "InSAR"):
                info["calibration_mode"] = infer_calibration_mode(sample, m)
            else:
                pass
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
