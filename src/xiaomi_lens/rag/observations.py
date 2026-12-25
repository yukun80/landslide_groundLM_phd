"""跨训练、检索和大图共用的观测。原值与显示图分离，不依赖模型。"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from rasterio.warp import Resampling, reproject, transform as transform_crs
from rasterio.windows import Window

AUXILIARIES = ("DEM", "InSAR", "IR", "RGB_pre")
ALIASES = {"dem": "DEM", "insar": "InSAR", "ir": "IR", "rgb_pre": "RGB_pre",
           "pre_rgb": "RGB_pre", "bi-temporal rgb": "RGB_pre", "rgb": "RGB"}
QUESTION = "能否看出滑坡，同时给我年形变速率？"
SEGMENT = ("请识别光学图中的滑坡，说明位置和可见形态。只能使用本次观测，不推断成因、活动性或缺失的量值。"
           "按[形态部位]、[周边环境]、[证据依据]、[判断状态]、[定位区域]依次作答。"
           "有目标时最后输出 <bbox>[x1,y1,x2,y2]</bbox>[SEG]，无目标或不可判时写无。")


def file_sha(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, default=str).encode()).hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass(kw_only=True)
class Layer:
    values: np.ndarray
    valid_mask: np.ndarray
    transform: Affine | None = None
    crs: str | None = None
    unit: str | None = None
    direction: str | None = None
    scale: float | None = None
    origin: str = ""

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values)
        self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
        if self.valid_mask.shape != self.values.shape[:2] or self.values.ndim not in (2, 3):
            raise ValueError("每个图层须有同网格的单通道有效区")
        finite = np.isfinite(self.values)
        self.valid_mask = self.valid_mask & (finite if finite.ndim == 2 else finite.all(-1))

    def identity(self) -> dict:
        return dict(values=array_sha(self.values), valid=array_sha(self.valid_mask),
                    shape=self.values.shape, dtype=str(self.values.dtype), unit=self.unit,
                    direction=self.direction, scale=self.scale, crs=self.crs,
                    transform=list(self.transform) if self.transform else None, origin=self.origin)

    @property
    def velocity(self) -> bool:
        return (self.unit == "mm/yr" and self.direction in ("toward", "away")
                and self.scale is not None and np.isfinite(self.scale) and self.scale > 0)


def read_layer(path: str | Path, *, window=None, flip_y=False, fills=(), unit=None,
               direction=None, scale=None, valid_path=None) -> Layer:
    """输入窗口始终按原始栅格索引，导出的逐层有效区已在显示网格。"""
    with rasterio.open(path) as src:
        crop = Window(*window) if window else None
        if crop and (min(crop.col_off, crop.row_off) < 0 or crop.width <= 0 or crop.height <= 0
                     or crop.col_off + crop.width > src.width or crop.row_off + crop.height > src.height):
            raise ValueError("原图窗口越界")
        pixels = src.read(window=crop, masked=True)
        valid = ~np.ma.getmaskarray(pixels).any(0) & np.isfinite(pixels.data).all(0)
        if fills:
            valid &= ~np.isin(pixels.data, fills).any(0)
        affine = src.window_transform(crop) if crop else src.transform
        raw = pixels.data
        if flip_y:
            raw, valid = raw[:, ::-1].copy(), valid[::-1].copy()
            affine = affine * Affine.translation(0, valid.shape[0]) * Affine.scale(1, -1)
        if valid_path:
            with Image.open(valid_path) as supplied:
                if supplied.size != valid.shape[::-1]:
                    raise ValueError("导出有效区尺寸不符")
                valid &= np.asarray(supplied.convert("L")) > 0
        return Layer(values=raw[0].astype("f") if len(raw) == 1 else np.moveaxis(raw, 0, 2),
                     valid_mask=valid, transform=affine if src.crs else None,
                     crs=str(src.crs) if src.crs else None, unit=unit, direction=direction,
                     scale=scale, origin=file_sha(path))


def optical_view(layer: Layer) -> np.ndarray:
    data, valid = layer.values, layer.valid_mask
    if data.ndim == 2:
        data = np.repeat(data[:, :, None], 3, axis=2)
    view = np.zeros((*valid.shape, 3), dtype=np.uint8)
    for channel in range(3):
        values = data[..., channel][valid]
        if values.size and data.dtype != np.uint8:
            low, high = np.percentile(values, [2, 98])
            values = np.clip((values.astype(float) - low) * 255 / max(high - low, 1e-10), 0, 255)
        view[..., channel][valid] = values
    return view


def align(layer: Layer, rgb: Layer) -> Layer:
    valid = layer.valid_mask
    if not all([layer.crs, rgb.crs, layer.transform, rgb.transform]):
        if valid.shape != rgb.valid_mask.shape or bool(layer.crs) != bool(rgb.crs):
            raise ValueError("缺少配准依据")
        return layer
    if (valid.shape == rgb.valid_mask.shape and layer.crs == rgb.crs
            and layer.transform.almost_equals(rgb.transform, precision=1e-11)):
        return layer
    def warp(values: np.ndarray, method: Resampling) -> np.ndarray:
        out = np.zeros(rgb.valid_mask.shape, dtype=np.float32)
        reproject(values.astype("f"), out, src_crs=layer.crs, src_transform=layer.transform,
                  dst_crs=rgb.crs, dst_transform=rgb.transform, resampling=method)
        return out
    weight = warp(valid, Resampling.bilinear)
    kept = (warp(valid, Resampling.nearest) > .5) & (weight > 1e-6)
    bands = layer.values[..., None] if layer.values.ndim == 2 else layer.values
    result = np.stack([warp(np.where(valid, band, 0), Resampling.bilinear)
                       / np.maximum(weight, 1e-6) for band in bands.transpose(2, 0, 1)], axis=-1)
    return Layer(values=result[..., 0] if layer.values.ndim == 2 else result, valid_mask=kept,
                 transform=rgb.transform, crs=rgb.crs, unit=layer.unit, scale=layer.scale,
                 direction=layer.direction, origin=fingerprint(layer.identity()))


def metric_basis(layer: Layer) -> np.ndarray | None:
    """列、行向量到局部东、北米制坐标。含旋转与翻转。"""
    if not layer.crs or not layer.transform:
        return None
    row, col = np.array(layer.valid_mask.shape) / 2
    points = [layer.transform * (col + x, row + y) for x, y in ((0, 0), (1, 0), (0, 1))]
    lon, lat = transform_crs(layer.crs, "EPSG:4326", *zip(*points))
    angle = math.radians(lat[0])
    factor = 1 - 0.00669437999014 * math.sin(angle) ** 2
    east = 6378137 * math.cos(angle) / math.sqrt(factor)
    north = 6378137 * (1 - 0.00669437999014) / factor ** 1.5
    basis = np.radians([[((x-lon[0]+180) % 360 - 180) * east for x in lon[1:]],
                        [(y-lat[0])*north for y in lat[1:]]])
    return basis if np.isfinite(basis).all() and abs(np.linalg.det(basis)) > 1e-10 else None


def terrain(layer: Layer, basis: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """相对高差、坡度弧度、从正北顺时针的下坡方位弧度。不可判处为 NaN。"""
    valid = layer.valid_mask
    height = np.where(valid, layer.values, np.nan).astype(np.float64)
    missing = np.full(valid.shape, np.nan)
    if not valid.any():
        return missing, missing, missing
    relative = height - np.nanmedian(height)
    if basis is None or layer.unit != "m" or min(valid.shape) < 2:
        return relative, missing, missing
    derivatives = []
    for axis in (1, 0):
        delta = np.diff(height, axis=axis)
        padding = [(0, 0), (0, 0)]
        padding[axis] = (1, 0)
        left = np.pad(delta, padding, constant_values=np.nan)
        padding[axis] = (0, 1)
        right = np.pad(delta, padding, constant_values=np.nan)
        count = np.isfinite(left).astype(int) + np.isfinite(right)
        derivatives.append(np.divide(np.nan_to_num(left)+np.nan_to_num(right), count,
                                     out=missing.copy(), where=count > 0))
    east, north = np.einsum("ij,jkl->ikl", np.linalg.inv(basis.T), derivatives)
    gradient = np.hypot(east, north)
    return relative, np.arctan(gradient), np.where(gradient > 1e-8, np.arctan2(-east, -north) % (2*np.pi), np.nan)


def reasons_for(question: str, supplied: set[str], usable: set[str], quantitative: set[str]) -> dict[str, str]:
    issues = {}
    for name, pattern in (("InSAR", "形变|位移|沉降|活动性|速率|insar|los"),
                          ("DEM", "坡度|坡向|海拔|高程|高差"), ("roads", "距.*道路|道路.*米|道路距离")):
        if re.search(pattern, question, re.I):
            if name in supplied and name not in usable:
                issues[name] = "quality_occlusion"
            elif name not in quantitative:
                issues[name] = "modality_overreach"
    return issues


def limitation(name: str, reason: str, supplied: set[str]) -> str:
    target = {"InSAR": "形变速率或活动性", "DEM": "地形量值", "roads": "道路距离", "RGB": "光学形态"}[name]
    if reason == "quality_occlusion":
        cause = "有效观测不足或受到遮挡"
    elif name in supplied:
        cause = "缺少已核实的单位、方向或量测尺度"
    else:
        cause = "缺少" + {"InSAR":"形变观测", "DEM":"地形观测", "roads":"可量测的道路资料"}[name]
    return f"{cause}，无法确定{target}。"


@dataclass(kw_only=True)
class Observation:
    layers: dict[str, Layer]
    stats: dict
    summary: str
    supplied: set[str]
    quantitative: set[str]
    rejected: dict[str, str]
    basis: np.ndarray | None

    def issues(self, prompt: str) -> dict[str, str]:
        issues = reasons_for(prompt,self.supplied,set(self.layers),self.quantitative)
        if ("DEM" in issues and "mean_elevation_m" in self.stats and not re.search("坡度|坡向",prompt)):
            issues.pop("DEM")
        if "坡向" in prompt and "downslope_aspect_deg" not in self.stats and "DEM" in self.layers:
            issues["DEM"]="quality_occlusion" if "mean_slope_deg" in self.stats else "modality_overreach"
        if self.stats["optical_occluded"]:
            issues["RGB"] = "quality_occlusion"
        return issues

    def identity(self) -> dict:
        return dict(layers={k:v.identity() for k,v in self.layers.items()},supplied=sorted(self.supplied),
                    rejected=self.rejected, basis=self.basis.tolist() if self.basis is not None else None)


def observe(layers: dict[str, Layer], region: np.ndarray | None = None, *, basis=None) -> Observation:
    rgb = layers["RGB"]
    scope = np.ones_like(rgb.valid_mask) if region is None else np.asarray(region,dtype=bool)
    valid = rgb.valid_mask & scope
    count = max(1, int(scope.sum()))
    ratio = float(valid.sum()/count)
    used = {"RGB":rgb}
    rejected = {}
    quantitative = set()
    pixels = rgb.values[valid].astype("f") / 255
    contrast = float(pixels.std()) if len(pixels) else 0.
    obscured = ratio < .35 or (contrast < .025 and len(pixels)>0 and pixels.mean()>.90)
    stats = dict(optical_valid_ratio=ratio,valid_pixel_ratio=ratio,optical_occluded=bool(obscured),
                 optical_contrast_std=contrast, optical_brightness_mean=float(pixels.mean()) if len(pixels) else None)
    if basis is None:
        basis = metric_basis(rgb)
    notes = ["全图有效区" if region is None else "预测区域内",f"光学有效 {ratio:.1%}"]
    for name, source in layers.items():
        if name == "RGB":
            continue
        if name not in (*AUXILIARIES,"roads"):
            rejected[name] = "未知产品"
            continue
        try:
            layer = align(source, rgb)
        except ValueError as error:
            rejected[name] = str(error)
            continue
        kept = layer.valid_mask & scope
        stats[name.lower()+"_valid_ratio"] = float(kept.sum()/count)
        if not kept.any():
            rejected[name] = "本区无有效像元"
            continue
        if name=="RGB_pre" and (layer.values.ndim!=3 or layer.values.shape[-1]!=3):
            rejected[name]="前期光学图须为 RGB"
            continue
        if name in ("DEM","InSAR","roads") and layer.values.ndim != 2:
            rejected[name] = "需要原始单波段"
            continue
        used[name] = layer
        values = layer.values[kept].astype(np.float64)
        if name == "DEM" and layer.unit == "m":
            stats.update(mean_elevation_m=float(values.mean()),relief_m=float(np.ptp(values)))
            notes.append(f"高程均值 {values.mean():.1f} m，高差 {np.ptp(values):.1f} m")
            _,angle,aspect=terrain(layer,basis)
            slope = np.degrees(angle[kept])
            valid_aspect=aspect[kept & np.isfinite(aspect)]
            if valid_aspect.size:
                east,north=np.sin(valid_aspect).mean(),np.cos(valid_aspect).mean()
                if math.hypot(east,north)>.1:
                    stats["downslope_aspect_deg"]=float(np.degrees(np.arctan2(east,north))%360)
            slope = slope[np.isfinite(slope)]
            if slope.size:
                quantitative.add(name)
                stats.update(mean_slope_deg=float(slope.mean()),p90_slope_deg=float(np.percentile(slope,90)),
                             steep_ratio_gt25=float((slope>25).mean()))
                notes.append(f"平均坡度 {slope.mean():.1f}°")
        elif name == "InSAR" and layer.velocity:
            quantitative.add(name)
            rate = values * layer.scale
            stats["mean_los_mm_yr"] = float(rate.mean())
            notes.append(f"视线年速率均值 {rate.mean():.2f} mm/yr，正向{'朝向' if layer.direction=='toward' else '远离'}卫星")
        elif name == "roads" and layer.unit == "m":
            quantitative.add(name)
            stats["nearest_road_m"] = float(values.min())
            notes.append(f"最近道路距离 {values.min():.1f} m")
        elif name in ("DEM","InSAR"):
            notes.append(f"{name} 仅有相对观测，量纲未核实")
        else:
            notes.append(f"{name} 有效 {kept.sum()/count:.1%}")
    return Observation(layers=used,stats=stats,summary="，".join(notes),supplied=set(layers),
                       quantitative=quantitative,rejected=rejected,basis=basis)
