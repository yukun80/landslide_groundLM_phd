"""大尺幅遥感影像物理先验分块粗筛模块，支持配准 DEM+InSAR 与双时相 SAR 代理模式。"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
from typing import Literal, TypedDict

from affine import Affine
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window, from_bounds
from scipy import ndimage

from xiaomi_lens.local_demo.geoio import (
    geographic_box,
    inspect_image,
    read_single_band,
    read_window,
    same_grid,
)
from xiaomi_lens.model.base_interpreter import JsonValue

logger = logging.getLogger(__name__)

PriorMode = Literal[
    "dem_insar",
    "dem_plus_sar_proxy",
    "bitemporal_sar_proxy",
    "dem_only",
    "insar_only",
]

METERS_PER_DEGREE = 111320.0
DEFAULT_PIXEL_RESOLUTION_METERS = 10.0
SINGLE_BAND_DIRECT_MAX_PIXELS = 4_500_000


class OpticalImageMetadata(TypedDict):
    width: int
    height: int
    tif: bool
    crs: str | None
    crs_name: str | None
    transform: list[float] | None
    units: str | None
    rgb_indexes: list[int]


@dataclass(kw_only=True)
class ScreeningConfig:
    """物理先验分块粗筛超参数。"""

    block_size_pixels: int = 128
    score_threshold: float = 0.36
    high_confidence_block_threshold: float = 0.48
    min_component_blocks: int = 2
    morph_close_iterations: int = 1
    min_valid_coverage_ratio: float = 0.35
    flat_slope_p90_degrees: float = 8.0
    flat_relief_meters: float = 10.0
    slope_saturation_degrees: float = 35.0
    relief_saturation_meters: float = 80.0
    steep_ratio_saturation: float = 0.35
    dem_score_weight: float = 0.45
    insar_score_weight: float = 0.55
    sar_diff_weight: float = 0.55
    sar_decorrelation_weight: float = 0.45
    sar_proxy_zscore_saturation: float = 3.5
    insar_noise_suppression_threshold: float = 0.72
    coherence_min_threshold: float = 0.30


@dataclass(kw_only=True)
class PriorRegionOfInterest:
    """物理先验粗筛输出的候选滑坡核心区域，严格对齐契约 3 字段。"""

    roi_id: str
    core_window_xywh: list[int]
    prior_score: float
    prior_sources: list[str]
    wgs84_bbox: list[float] | None
    prior_mode: PriorMode
    block_count: int
    mean_slope_degrees: float = 0.0
    relief_meters: float = 0.0
    dominant_gradient_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def to_contract_dict(self) -> dict[str, JsonValue]:
        wgs84_value: JsonValue = (
            [float(coord) for coord in self.wgs84_bbox]
            if self.wgs84_bbox is not None
            else None
        )
        return {
            "roi_id": self.roi_id,
            "core_window_xywh": [int(val) for val in self.core_window_xywh],
            "prior_score": round(float(self.prior_score), 4),
            "prior_sources": list(self.prior_sources),
            "wgs84_bbox": wgs84_value,
            "prior_mode": self.prior_mode,
            "block_count": int(self.block_count),
            "mean_slope_degrees": round(float(self.mean_slope_degrees), 2),
            "relief_meters": round(float(self.relief_meters), 2),
            "dominant_gradient_xy": [
                round(float(self.dominant_gradient_xy[0]), 4),
                round(float(self.dominant_gradient_xy[1]), 4),
            ],
        }


@dataclass(kw_only=True)
class PriorScreeningResult:
    """整景物理先验粗筛汇总结果。"""

    prior_mode: PriorMode
    prior_sources: list[str]
    block_size_pixels: int
    heatmap_rows: int
    heatmap_cols: int
    prior_heatmap: np.ndarray
    valid_block_mask: np.ndarray
    skipped_block_ratio: float
    rois: list[PriorRegionOfInterest]


def inspect_optical_metadata(optical_path: Path) -> OpticalImageMetadata:
    """复用 geoio.inspect_image 并返回带明确类型的光学主图元数据。"""
    raw_meta = inspect_image(optical_path)
    raw_transform = raw_meta.get("transform")
    transform_list = (
        [float(val) for val in raw_transform]
        if isinstance(raw_transform, list)
        else None
    )
    raw_rgb_indexes = raw_meta.get("rgb_indexes")
    rgb_indexes = (
        [int(idx) for idx in raw_rgb_indexes]
        if isinstance(raw_rgb_indexes, list)
        else [1, 2, 3]
    )
    return {
        "width": int(raw_meta["width"]),
        "height": int(raw_meta["height"]),
        "tif": bool(raw_meta["tif"]),
        "crs": str(raw_meta["crs"]) if raw_meta.get("crs") is not None else None,
        "crs_name": (
            str(raw_meta["crs_name"]) if raw_meta.get("crs_name") is not None else None
        ),
        "transform": transform_list,
        "units": str(raw_meta["units"]) if raw_meta.get("units") is not None else None,
        "rgb_indexes": rgb_indexes,
    }


def resolve_prior_mode(
    dem_path: Path | None,
    insar_path: Path | None,
    sar_pre_path: Path | None,
    sar_post_path: Path | None,
) -> tuple[PriorMode, list[str]]:
    """根据可用物理数据源显式判定先验模式与来源清单。"""
    has_dem = dem_path is not None
    has_insar = insar_path is not None
    has_bitemporal_sar = sar_pre_path is not None and sar_post_path is not None
    if has_dem and has_insar:
        return "dem_insar", ["dem_slope_relief", "insar_relative_deviation"]
    elif has_dem and has_bitemporal_sar:
        return "dem_plus_sar_proxy", [
            "dem_slope_relief",
            "bitemporal_sar_diff",
            "bitemporal_sar_decorr",
        ]
    elif has_bitemporal_sar:
        return "bitemporal_sar_proxy", ["bitemporal_sar_diff", "bitemporal_sar_decorr"]
    elif has_dem:
        return "dem_only", ["dem_slope_relief"]
    elif has_insar:
        return "insar_only", ["insar_relative_deviation"]
    else:
        raise ValueError(
            "物理先验粗筛至少需要 DEM、InSAR 或双时相 SAR 栅格之一，当前全部缺失"
        )


def pixel_resolution_meters(
    transform_coeffs: list[float] | None,
    crs_wkt: str | None,
    center_latitude_degrees: float = 30.0,
) -> tuple[float, float]:
    """根据地理仿射参数估算像元米制分辨率，用于 DEM 坡度计算。"""
    if transform_coeffs is None or len(transform_coeffs) < 6:
        return DEFAULT_PIXEL_RESOLUTION_METERS, DEFAULT_PIXEL_RESOLUTION_METERS
    else:
        pixel_dx = abs(float(transform_coeffs[0]))
        pixel_dy = abs(float(transform_coeffs[4]))
        if pixel_dx <= 0.0 or pixel_dy <= 0.0:
            return DEFAULT_PIXEL_RESOLUTION_METERS, DEFAULT_PIXEL_RESOLUTION_METERS
        else:
            is_geographic = False
            if crs_wkt is not None:
                is_geographic = CRS.from_wkt(crs_wkt).is_geographic
            elif max(pixel_dx, pixel_dy) < 0.01:
                is_geographic = True
            else:
                is_geographic = False
            if is_geographic:
                cos_lat = max(0.2, abs(math.cos(math.radians(center_latitude_degrees))))
                return (
                    max(0.5, pixel_dx * METERS_PER_DEGREE * cos_lat),
                    max(0.5, pixel_dy * METERS_PER_DEGREE),
                )
            else:
                return max(0.5, pixel_dx), max(0.5, pixel_dy)


def inspect_auxiliary_grid(path: Path) -> dict[str, object]:
    """读取单波段或多波段辅助 GeoTIFF 网格元数据，供 geoio.same_grid 校验。"""
    with rasterio.open(path) as dataset:
        return {
            "width": int(dataset.width),
            "height": int(dataset.height),
            "crs": dataset.crs.to_wkt() if dataset.crs is not None else None,
            "transform": list(dataset.transform)[:6] if dataset.transform is not None else None,
        }


def is_same_raster_grid(
    optical_meta: OpticalImageMetadata,
    auxiliary_path: Path,
) -> bool:
    """检查辅助栅格与光学主图是否严格同网格，不同分辨率时校验地理范围重合。"""
    aux_meta = inspect_auxiliary_grid(auxiliary_path)
    if (
        aux_meta["width"] == optical_meta["width"]
        and aux_meta["height"] == optical_meta["height"]
    ):
        same_grid(optical_meta, aux_meta)
        return True
    else:
        if optical_meta["crs"] is None or aux_meta["crs"] is None:
            raise ValueError(
                f"辅助栅格 {auxiliary_path.name} 与光学主图尺寸不一致且缺少 CRS，无法地理对齐"
            )
        else:
            opt_crs = CRS.from_wkt(optical_meta["crs"])
            aux_crs = CRS.from_wkt(str(aux_meta["crs"]))
            if opt_crs != aux_crs:
                raise ValueError(
                    f"辅助栅格 {auxiliary_path.name} 的坐标系与光学主图不一致，须先重投影"
                )
            else:
                return False


def read_aligned_band_window(
    dataset: rasterio.DatasetReader,
    same_grid_flag: bool,
    optical_meta: OpticalImageMetadata,
    pixel_window_xywh: tuple[int, int, int, int],
    halo_pixels: int = 0,
    band_index: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """按窗口低内存读取同网格或粗网格地理配准单波段数值与有效掩码。"""
    win_x, win_y, win_width, win_height = pixel_window_xywh
    if same_grid_flag:
        read_x0 = max(0, win_x - halo_pixels)
        read_y0 = max(0, win_y - halo_pixels)
        read_x1 = min(optical_meta["width"], win_x + win_width + halo_pixels)
        read_y1 = min(optical_meta["height"], win_y + win_height + halo_pixels)
        read_win = Window(read_x0, read_y0, read_x1 - read_x0, read_y1 - read_y0)
    else:
        assert optical_meta["transform"] is not None
        affine_opt = Affine(*optical_meta["transform"])
        left_x, top_y = affine_opt * (win_x, win_y)
        right_x, bottom_y = affine_opt * (win_x + win_width, win_y + win_height)
        min_x = min(left_x, right_x)
        max_x = max(left_x, right_x)
        min_y = min(top_y, bottom_y)
        max_y = max(top_y, bottom_y)
        raw_win = from_bounds(min_x, min_y, max_x, max_y, transform=dataset.transform)
        col_start = max(0, int(math.floor(raw_win.col_off)) - halo_pixels)
        row_start = max(0, int(math.floor(raw_win.row_off)) - halo_pixels)
        col_end = min(dataset.width, int(math.ceil(raw_win.col_off + raw_win.width)) + halo_pixels)
        row_end = min(dataset.height, int(math.ceil(raw_win.row_off + raw_win.height)) + halo_pixels)
        read_win = Window(
            col_start,
            row_start,
            max(1, col_end - col_start),
            max(1, row_end - row_start),
        )
    array = dataset.read(band_index, window=read_win).astype(np.float32)
    valid = (dataset.read_masks(band_index, window=read_win) > 0) & np.isfinite(array)
    if dataset.nodata is not None and math.isfinite(float(dataset.nodata)):
        valid &= array != float(dataset.nodata)
    else:
        pass
    return array, valid


def compute_optical_valid_block_mask(
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    heatmap_rows: int,
    heatmap_cols: int,
    config: ScreeningConfig,
) -> np.ndarray:
    """按块检查主图有效覆盖率，复用单句柄读取避免万级大图反复开关文件。"""
    block_size = config.block_size_pixels
    image_height = optical_meta["height"]
    image_width = optical_meta["width"]
    valid_block_mask = np.zeros((heatmap_rows, heatmap_cols), dtype=np.bool_)
    if optical_meta["tif"]:
        with rasterio.open(optical_path) as dataset:
            colors = list(dataset.colorinterp)
            alpha_band = (
                colors.index(rasterio.enums.ColorInterp.alpha) + 1
                if rasterio.enums.ColorInterp.alpha in colors
                else None
            )
            rgb_indexes = optical_meta["rgb_indexes"]
            for row_idx in range(heatmap_rows):
                win_y = row_idx * block_size
                win_height = min(block_size, image_height - win_y)
                for col_idx in range(heatmap_cols):
                    win_x = col_idx * block_size
                    win_width = min(block_size, image_width - win_x)
                    win = Window(win_x, win_y, win_width, win_height)
                    block_valid = (dataset.read_masks(rgb_indexes, window=win) > 0).all(axis=0)
                    if alpha_band is not None:
                        block_valid &= dataset.read(alpha_band, window=win) > 0
                    else:
                        pass
                    valid_ratio = float(block_valid.mean()) if block_valid.size > 0 else 0.0
                    valid_block_mask[row_idx, col_idx] = (
                        valid_ratio >= config.min_valid_coverage_ratio
                    )
        return valid_block_mask
    else:
        for row_idx in range(heatmap_rows):
            win_y = row_idx * block_size
            win_height = min(block_size, image_height - win_y)
            for col_idx in range(heatmap_cols):
                win_x = col_idx * block_size
                win_width = min(block_size, image_width - win_x)
                _, block_valid = read_window(
                    optical_path, optical_meta, window=(win_x, win_y, win_width, win_height)
                )
                valid_ratio = float(block_valid.mean()) if block_valid.size > 0 else 0.0
                valid_block_mask[row_idx, col_idx] = (
                    valid_ratio >= config.min_valid_coverage_ratio
                )
        return valid_block_mask


def compute_dem_block_metrics(
    dem_block: np.ndarray,
    valid_mask: np.ndarray,
    pixel_dx_meters: float,
    pixel_dy_meters: float,
    config: ScreeningConfig,
) -> tuple[float, float, float, float, float]:
    """计算块级 DEM 物理先验分、平均坡度、起伏度与主下坡梯度向量。"""
    valid_ratio = float(valid_mask.mean()) if valid_mask.size > 0 else 0.0
    if valid_ratio < config.min_valid_coverage_ratio or dem_block.size < 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    else:
        valid_values = dem_block[valid_mask]
        mean_elevation = float(valid_values.mean())
        relief_meters = float(valid_values.max() - valid_values.min())
        filled = np.where(valid_mask, dem_block, mean_elevation)
        grad_y, grad_x = np.gradient(filled, pixel_dy_meters, pixel_dx_meters)
        slope_degrees = np.rad2deg(np.arctan(np.hypot(grad_x, grad_y)))
        valid_slopes = slope_degrees[valid_mask]
        mean_slope = float(valid_slopes.mean())
        p90_slope = float(np.percentile(valid_slopes, 90))
        steep_ratio = float((valid_slopes > 25.0).mean())
        # 下坡方向为负高程梯度方向，用于后续动态视窗沿坡脚承灾体方向外扩。
        downslope_x = float(-grad_x[valid_mask].mean())
        downslope_y = float(-grad_y[valid_mask].mean())
        if p90_slope < config.flat_slope_p90_degrees and relief_meters < config.flat_relief_meters:
            return 0.0, mean_slope, relief_meters, downslope_x, downslope_y
        else:
            slope_term = min(1.0, mean_slope / config.slope_saturation_degrees)
            relief_term = min(1.0, relief_meters / config.relief_saturation_meters)
            steep_term = min(1.0, steep_ratio / config.steep_ratio_saturation)
            dem_score = float(np.clip(0.45 * slope_term + 0.30 * relief_term + 0.25 * steep_term, 0.0, 1.0))
            return dem_score, mean_slope, relief_meters, downslope_x, downslope_y


def compute_insar_scene_baseline(
    insar_path: Path,
    optical_meta: OpticalImageMetadata,
) -> tuple[float, float, np.ndarray | None, np.ndarray | None]:
    """估算全景 InSAR 中值与鲁棒尺度，小图直接复用 geoio.read_single_band。"""
    total_pixels = optical_meta["width"] * optical_meta["height"]
    if total_pixels <= SINGLE_BAND_DIRECT_MAX_PIXELS:
        full_array, full_valid, _ = read_single_band(insar_path)
        if full_valid.any():
            values = full_array[full_valid]
            scene_median = float(np.median(values))
            scene_mad = float(np.median(np.abs(values - scene_median)))
            robust_scale = max(1.4826 * scene_mad, float(np.std(values)) * 0.5, 4.0)
            return scene_median, robust_scale, full_array, full_valid
        else:
            return 0.0, 4.0, full_array, full_valid
    else:
        with rasterio.open(insar_path) as dataset:
            step = max(1, int(math.ceil(max(dataset.width, dataset.height) / 1024.0)))
            out_height = max(1, dataset.height // step)
            out_width = max(1, dataset.width // step)
            sampled = dataset.read(1, out_shape=(out_height, out_width)).astype(np.float32)
            valid = (dataset.read_masks(1, out_shape=(out_height, out_width)) > 0) & np.isfinite(sampled)
            if dataset.nodata is not None and math.isfinite(float(dataset.nodata)):
                valid &= sampled != float(dataset.nodata)
            else:
                pass
            if valid.any():
                values = sampled[valid]
                scene_median = float(np.median(values))
                scene_mad = float(np.median(np.abs(values - scene_median)))
                robust_scale = max(1.4826 * scene_mad, float(np.std(values)) * 0.5, 4.0)
                return scene_median, robust_scale, None, None
            else:
                return 0.0, 4.0, None, None


def compute_insar_block_score(
    insar_block: np.ndarray,
    valid_mask: np.ndarray,
    scene_median: float,
    robust_scale: float,
    coherence_block: np.ndarray | None,
    config: ScreeningConfig,
) -> float:
    """计算块级 InSAR 相对偏移异常得分，并用相干性或高频噪点比执行失相干门控。"""
    valid_ratio = float(valid_mask.mean()) if valid_mask.size > 0 else 0.0
    if valid_ratio < config.min_valid_coverage_ratio or insar_block.size < 4:
        return 0.0
    else:
        valid_values = insar_block[valid_mask]
        if coherence_block is not None and coherence_block.shape == insar_block.shape:
            coh_valid = valid_mask & np.isfinite(coherence_block)
            mean_coherence = float(coherence_block[coh_valid].mean()) if coh_valid.any() else 0.0
            if mean_coherence < config.coherence_min_threshold:
                return 0.0
            else:
                pass
        else:
            pass
        filled = np.where(valid_mask, insar_block, float(np.median(valid_values)))
        smoothed = ndimage.uniform_filter(filled, size=3, mode="nearest")
        block_std = float(valid_values.std())
        if block_std >= 1.0:
            high_freq_ratio = float(
                np.clip(np.abs(filled - smoothed)[valid_mask].mean() / block_std, 0.0, 1.0)
            )
            if high_freq_ratio >= config.insar_noise_suppression_threshold:
                return 0.0
            else:
                pass
        else:
            pass
        smoothed_deviation = np.abs(smoothed - scene_median)[valid_mask]
        p95_deviation = float(np.percentile(smoothed_deviation, 95))
        normalized_z = p95_deviation / max(robust_scale, 1.0)
        return float(np.clip((normalized_z - 1.0) / 3.0, 0.0, 1.0))


def compute_bitemporal_sar_block_grid(
    sar_pre_path: Path,
    sar_post_path: Path,
    optical_meta: OpticalImageMetadata,
    heatmap_rows: int,
    heatmap_cols: int,
    config: ScreeningConfig,
) -> np.ndarray:
    """利用双时相 SAR 后向散射差分与局部空间失相干构造块级代理先验热力图。"""
    is_same_pre = is_same_raster_grid(optical_meta, sar_pre_path)
    is_same_post = is_same_raster_grid(optical_meta, sar_post_path)
    assert is_same_pre == is_same_post, "双时相 SAR 栅格尺寸与坐标系必须一致"
    raw_diff_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    raw_decorr_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    valid_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.bool_)

    with rasterio.open(sar_pre_path) as pre_ds, rasterio.open(sar_post_path) as post_ds:
        band_count = min(int(pre_ds.count), int(post_ds.count))
        assert band_count >= 1, "SAR 影像至少包含 1 个极化波段"
        for row_idx in range(heatmap_rows):
            win_y = row_idx * config.block_size_pixels
            win_height = min(config.block_size_pixels, optical_meta["height"] - win_y)
            for col_idx in range(heatmap_cols):
                win_x = col_idx * config.block_size_pixels
                win_width = min(config.block_size_pixels, optical_meta["width"] - win_x)
                pixel_window = (win_x, win_y, win_width, win_height)
                band_diff_scores: list[float] = []
                band_decorr_scores: list[float] = []
                for band_idx in range(1, band_count + 1):
                    pre_arr, pre_valid = read_aligned_band_window(
                        pre_ds, is_same_pre, optical_meta, pixel_window, halo_pixels=0, band_index=band_idx
                    )
                    post_arr, post_valid = read_aligned_band_window(
                        post_ds, is_same_post, optical_meta, pixel_window, halo_pixels=0, band_index=band_idx
                    )
                    min_rows = min(pre_arr.shape[0], post_arr.shape[0])
                    min_cols = min(pre_arr.shape[1], post_arr.shape[1])
                    pre_crop = pre_arr[:min_rows, :min_cols]
                    post_crop = post_arr[:min_rows, :min_cols]
                    joint_valid = pre_valid[:min_rows, :min_cols] & post_valid[:min_rows, :min_cols]
                    if joint_valid.sum() < 9:
                        continue
                    else:
                        pass
                    pre_vals = pre_crop[joint_valid]
                    post_vals = post_crop[joint_valid]
                    abs_diff = np.abs(post_vals - pre_vals)
                    band_diff_scores.append(float(np.percentile(abs_diff, 85)))
                    pre_std = float(pre_vals.std())
                    post_std = float(post_vals.std())
                    if pre_std > 1e-3 and post_std > 1e-3:
                        corr = float(
                            np.mean((pre_vals - pre_vals.mean()) * (post_vals - post_vals.mean()))
                            / (pre_std * post_std)
                        )
                        band_decorr_scores.append(float(np.clip(1.0 - max(0.0, corr), 0.0, 1.0)))
                    else:
                        band_decorr_scores.append(0.0)
                if band_diff_scores:
                    raw_diff_grid[row_idx, col_idx] = float(np.mean(band_diff_scores))
                    raw_decorr_grid[row_idx, col_idx] = float(np.mean(band_decorr_scores))
                    valid_grid[row_idx, col_idx] = True
                else:
                    pass

    score_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    if valid_grid.any():
        diff_vals = raw_diff_grid[valid_grid]
        diff_median = float(np.median(diff_vals))
        diff_mad = max(1.4826 * float(np.median(np.abs(diff_vals - diff_median))), 0.5)
        diff_z = np.clip(
            (raw_diff_grid - diff_median) / (diff_mad * config.sar_proxy_zscore_saturation),
            0.0,
            1.0,
        )
        decorr_vals = raw_decorr_grid[valid_grid]
        decorr_median = float(np.median(decorr_vals))
        decorr_mad = max(1.4826 * float(np.median(np.abs(decorr_vals - decorr_median))), 0.08)
        decorr_z = np.clip(
            (raw_decorr_grid - decorr_median) / (decorr_mad * config.sar_proxy_zscore_saturation),
            0.0,
            1.0,
        )
        combined = config.sar_diff_weight * diff_z + config.sar_decorrelation_weight * decorr_z
        score_grid = np.where(valid_grid, np.clip(combined, 0.0, 1.0), 0.0).astype(np.float32)
    else:
        pass
    return score_grid


def extract_wgs84_bbox(
    pixel_xyxy: list[int],
    optical_meta: OpticalImageMetadata,
) -> list[float] | None:
    """复用 geoio.geographic_box 计算候选区域 WGS84 经纬度边界框。"""
    geo_info = geographic_box(pixel_xyxy, optical_meta)
    parts = geo_info.get("wgs84_bounds_parts")
    if isinstance(parts, list) and parts:
        first_box = parts[0]
        return [round(float(val), 6) for val in first_box]
    else:
        return None


def screen_physical_priors(
    optical_path: Path,
    dem_path: Path | None = None,
    insar_path: Path | None = None,
    coherence_path: Path | None = None,
    sar_pre_path: Path | None = None,
    sar_post_path: Path | None = None,
    config: ScreeningConfig | None = None,
) -> PriorScreeningResult:
    """分块计算物理先验热力图并聚合为候选滑坡核心区域，自动跳过平坦和无效区。"""
    effective_config = config if config is not None else ScreeningConfig()
    prior_mode, prior_sources = resolve_prior_mode(
        dem_path=dem_path,
        insar_path=insar_path,
        sar_pre_path=sar_pre_path,
        sar_post_path=sar_post_path,
    )
    optical_meta = inspect_optical_metadata(optical_path)
    image_width = optical_meta["width"]
    image_height = optical_meta["height"]
    block_size = effective_config.block_size_pixels
    heatmap_rows = int(math.ceil(image_height / block_size))
    heatmap_cols = int(math.ceil(image_width / block_size))

    center_lat = 30.0
    if optical_meta["transform"] is not None:
        center_lat = float(optical_meta["transform"][5]) + 0.5 * image_height * float(
            optical_meta["transform"][4]
        )
    else:
        pass
    pixel_dx_meters, pixel_dy_meters = pixel_resolution_meters(
        optical_meta["transform"],
        optical_meta["crs"],
        center_latitude_degrees=center_lat,
    )

    valid_block_mask = compute_optical_valid_block_mask(
        optical_path,
        optical_meta,
        heatmap_rows,
        heatmap_cols,
        effective_config,
    )
    dem_score_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    dem_slope_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    dem_relief_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    dem_grad_x_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    dem_grad_y_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    insar_score_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)
    sar_score_grid = np.zeros((heatmap_rows, heatmap_cols), dtype=np.float32)

    if dem_path is not None:
        is_same_dem = is_same_raster_grid(optical_meta, dem_path)
        with rasterio.open(dem_path) as dem_ds:
            dem_dx, dem_dy = (
                (pixel_dx_meters, pixel_dy_meters)
                if is_same_dem
                else pixel_resolution_meters(
                    list(dem_ds.transform)[:6],
                    dem_ds.crs.to_wkt() if dem_ds.crs is not None else None,
                    center_latitude_degrees=center_lat,
                )
            )
            for row_idx in range(heatmap_rows):
                win_y = row_idx * block_size
                win_height = min(block_size, image_height - win_y)
                for col_idx in range(heatmap_cols):
                    if not valid_block_mask[row_idx, col_idx]:
                        continue
                    else:
                        pass
                    win_x = col_idx * block_size
                    win_width = min(block_size, image_width - win_x)
                    dem_arr, dem_valid = read_aligned_band_window(
                        dem_ds,
                        is_same_dem,
                        optical_meta,
                        (win_x, win_y, win_width, win_height),
                        halo_pixels=1,
                    )
                    score, mean_slope, relief_m, grad_x, grad_y = compute_dem_block_metrics(
                        dem_arr, dem_valid, dem_dx, dem_dy, effective_config
                    )
                    dem_score_grid[row_idx, col_idx] = score
                    dem_slope_grid[row_idx, col_idx] = mean_slope
                    dem_relief_grid[row_idx, col_idx] = relief_m
                    dem_grad_x_grid[row_idx, col_idx] = grad_x
                    dem_grad_y_grid[row_idx, col_idx] = grad_y
    else:
        pass

    if insar_path is not None:
        is_same_insar = is_same_raster_grid(optical_meta, insar_path)
        scene_median, robust_scale, cached_insar, cached_valid = compute_insar_scene_baseline(
            insar_path, optical_meta
        )
        coh_ds = rasterio.open(coherence_path) if coherence_path is not None else None
        is_same_coh = (
            is_same_raster_grid(optical_meta, coherence_path)
            if coherence_path is not None
            else False
        )
        try:
            with rasterio.open(insar_path) as insar_ds:
                for row_idx in range(heatmap_rows):
                    win_y = row_idx * block_size
                    win_height = min(block_size, image_height - win_y)
                    for col_idx in range(heatmap_cols):
                        if not valid_block_mask[row_idx, col_idx]:
                            continue
                        else:
                            pass
                        win_x = col_idx * block_size
                        win_width = min(block_size, image_width - win_x)
                        if cached_insar is not None and cached_valid is not None and is_same_insar:
                            ins_arr = cached_insar[win_y : win_y + win_height, win_x : win_x + win_width]
                            ins_valid = cached_valid[win_y : win_y + win_height, win_x : win_x + win_width]
                        else:
                            ins_arr, ins_valid = read_aligned_band_window(
                                insar_ds,
                                is_same_insar,
                                optical_meta,
                                (win_x, win_y, win_width, win_height),
                                halo_pixels=0,
                            )
                        coh_arr: np.ndarray | None = None
                        if coh_ds is not None:
                            coh_arr, _ = read_aligned_band_window(
                                coh_ds,
                                is_same_coh,
                                optical_meta,
                                (win_x, win_y, win_width, win_height),
                                halo_pixels=0,
                            )
                        else:
                            pass
                        insar_score_grid[row_idx, col_idx] = compute_insar_block_score(
                            ins_arr,
                            ins_valid,
                            scene_median,
                            robust_scale,
                            coh_arr,
                            effective_config,
                        )
        finally:
            if coh_ds is not None:
                coh_ds.close()
            else:
                pass
    else:
        pass

    if sar_pre_path is not None and sar_post_path is not None:
        sar_score_grid = compute_bitemporal_sar_block_grid(
            sar_pre_path,
            sar_post_path,
            optical_meta,
            heatmap_rows,
            heatmap_cols,
            effective_config,
        )
    else:
        pass

    if prior_mode == "dem_insar":
        # 陡坡与形变协同触发，同时允许强 InSAR 形变异常在缓坡隐蔽区独立触发。
        weighted_sum = (
            effective_config.dem_score_weight * dem_score_grid
            + effective_config.insar_score_weight * insar_score_grid
        )
        prior_heatmap = np.maximum(weighted_sum, 0.85 * insar_score_grid)
    elif prior_mode == "dem_plus_sar_proxy":
        weighted_sum = (
            effective_config.dem_score_weight * dem_score_grid
            + effective_config.insar_score_weight * sar_score_grid
        )
        prior_heatmap = np.maximum(weighted_sum, 0.85 * sar_score_grid)
    elif prior_mode == "bitemporal_sar_proxy":
        prior_heatmap = sar_score_grid
    elif prior_mode == "dem_only":
        prior_heatmap = dem_score_grid
    else:
        prior_heatmap = insar_score_grid

    prior_heatmap = np.where(valid_block_mask, np.clip(prior_heatmap, 0.0, 1.0), 0.0).astype(
        np.float32
    )
    active_blocks = prior_heatmap >= effective_config.score_threshold
    if effective_config.morph_close_iterations > 0 and active_blocks.any():
        closed_blocks = ndimage.binary_closing(
            active_blocks,
            structure=np.ones((3, 3), dtype=np.bool_),
            iterations=effective_config.morph_close_iterations,
        )
        active_blocks = closed_blocks & valid_block_mask
    else:
        pass

    labeled_blocks, component_count = ndimage.label(
        active_blocks, structure=np.ones((3, 3), dtype=np.int32)
    )
    rois: list[PriorRegionOfInterest] = []
    selected_block_mask = np.zeros_like(active_blocks)
    candidate_records: list[tuple[float, int, list[int], int, float, float, list[float]]] = []

    for comp_id in range(1, component_count + 1):
        comp_mask = labeled_blocks == comp_id
        comp_block_count = int(comp_mask.sum())
        peak_score = float(prior_heatmap[comp_mask].max())
        mean_score = float(prior_heatmap[comp_mask].mean())
        if (
            comp_block_count < effective_config.min_component_blocks
            and peak_score < effective_config.high_confidence_block_threshold
        ):
            continue
        else:
            pass
        selected_block_mask |= comp_mask
        ys, xs = np.nonzero(comp_mask)
        x0 = int(xs.min()) * block_size
        y0 = int(ys.min()) * block_size
        x1 = min(image_width, (int(xs.max()) + 1) * block_size)
        y1 = min(image_height, (int(ys.max()) + 1) * block_size)
        combined_score = 0.6 * peak_score + 0.4 * mean_score
        mean_slope = float(dem_slope_grid[comp_mask].mean()) if dem_path is not None else 0.0
        max_relief = float(dem_relief_grid[comp_mask].max()) if dem_path is not None else 0.0
        grad_vec = (
            [float(dem_grad_x_grid[comp_mask].mean()), float(dem_grad_y_grid[comp_mask].mean())]
            if dem_path is not None
            else [0.0, 0.0]
        )
        candidate_records.append(
            (combined_score, comp_block_count, [x0, y0, x1 - x0, y1 - y0], comp_id, mean_slope, max_relief, grad_vec)
        )

    candidate_records.sort(key=lambda record: (-record[0], record[2][1], record[2][0]))
    for idx, record in enumerate(candidate_records, start=1):
        score_val, block_cnt, core_xywh, _, mean_slope, max_relief, grad_vec = record
        pixel_xyxy = [
            core_xywh[0],
            core_xywh[1],
            core_xywh[0] + core_xywh[2],
            core_xywh[1] + core_xywh[3],
        ]
        rois.append(
            PriorRegionOfInterest(
                roi_id=f"roi_{idx:03d}",
                core_window_xywh=core_xywh,
                prior_score=round(score_val, 4),
                prior_sources=list(prior_sources),
                wgs84_bbox=extract_wgs84_bbox(pixel_xyxy, optical_meta),
                prior_mode=prior_mode,
                block_count=block_cnt,
                mean_slope_degrees=mean_slope,
                relief_meters=max_relief,
                dominant_gradient_xy=grad_vec,
            )
        )

    total_valid_blocks = int(valid_block_mask.sum())
    selected_blocks = int(selected_block_mask.sum())
    skipped_ratio = (
        1.0 - (selected_blocks / total_valid_blocks)
        if total_valid_blocks > 0
        else 1.0
    )
    logger.info(
        f"物理先验粗筛完成: prior_mode={prior_mode} rois={len(rois)} "
        f"skipped_block_ratio={skipped_ratio:.3f}"
    )
    return PriorScreeningResult(
        prior_mode=prior_mode,
        prior_sources=prior_sources,
        block_size_pixels=block_size,
        heatmap_rows=heatmap_rows,
        heatmap_cols=heatmap_cols,
        prior_heatmap=prior_heatmap,
        valid_block_mask=valid_block_mask,
        skipped_block_ratio=round(float(skipped_ratio), 4),
        rois=rois,
    )
