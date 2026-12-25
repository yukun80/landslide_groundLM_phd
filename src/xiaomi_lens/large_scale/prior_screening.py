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
from xiaomi_lens.rag.observations import Layer, align, terrain, metric_basis
from rasterio.warp import transform as project

logger = logging.getLogger(__name__)

PriorMode = Literal[
    "dem_insar",
    "dem_plus_sar_proxy",
    "bitemporal_sar_proxy",
    "dem_only",
    "insar_only","optical_only","other_aux",
]

METERS_PER_DEGREE = 111320.0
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
    downslope_aspect_deg: float | None = None
    mean_slope_degrees: float | None = None
    relief_meters: float | None = None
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
            "downslope_aspect_deg": self.downslope_aspect_deg,
            "mean_slope_degrees": self.mean_slope_degrees,
            "relief_meters": self.relief_meters,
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
    active_modalities: tuple[str,...] = ("RGB",)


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
        return "optical_only", ["optical_thumbnail_contrast"]


def grid_layer(meta,window,values,valid):
    transform=Affine(*meta["transform"])*Affine.translation(*window[:2]) if meta["transform"] and meta["crs"] else None
    return Layer(values=values,valid_mask=valid,transform=transform,crs=meta["crs"])


def read_registered(dataset,meta,window,*,bands=(1,)):
    """仅读取覆盖目标的带一像元邻域的源窗口，按有效权重投影到主图。"""
    x,y,w,h=window
    empty=np.zeros((h,w),bool)
    rgb=grid_layer(meta,window,empty,empty)
    if rgb.transform is None or not dataset.crs:
        if dataset.shape!=(meta["height"],meta["width"]) or bool(dataset.crs)!=bool(meta["crs"]):
            raise ValueError("无配准依据")
        crop=Window(x,y,w,h)
    else:
        corners=[rgb.transform*xy for xy in ((0,0),(w,0),(0,h),(w,h))]
        xx,yy=project(rgb.crs,dataset.crs,*zip(*corners))
        xs,ys=zip(*[~dataset.transform*xy for xy in zip(xx,yy)])
        left,top=max(0,math.floor(min(xs))-1),max(0,math.floor(min(ys))-1)
        right,bottom=min(dataset.width,math.ceil(max(xs))+1),min(dataset.height,math.ceil(max(ys))+1)
        if right<=left or bottom<=top:
            return rgb
        crop=Window(left,top,right-left,bottom-top)
    data=dataset.read(list(bands),window=crop,masked=True)
    tags=dataset.tags()
    values=data.data[0] if len(bands)==1 else np.moveaxis(data.data,0,-1)
    layer=Layer(values=values.astype("f") if len(bands)==1 else values,
        valid_mask=~np.ma.getmaskarray(data).any(0),
        crs=dataset.crs.to_wkt() if dataset.crs else None,
        transform=dataset.window_transform(crop) if dataset.crs else None,
        unit=tags.get("unit") or dataset.units[0],direction=tags.get("direction"),
        scale=float(tags["scale"]) if tags.get("scale") else None)
    return align(layer,rgb)


def slope_direction(layer):
    basis=metric_basis(layer)
    _,slope,aspect=terrain(layer,basis)
    valid=np.isfinite(aspect)
    if not valid.any():
        return None,[0.,0.]
    east,north=np.sin(aspect[valid]).mean(),np.cos(aspect[valid]).mean()
    if np.hypot(east,north)<.1:
        return None,[0.,0.]
    vector=np.linalg.solve(basis,[east,north])
    return float(np.degrees(np.arctan2(east,north))%360),(vector/np.linalg.norm(vector)).tolist()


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


def auxiliary_score(name,layer,config):
    values=layer.values[layer.valid_mask].astype(float)
    if not values.size:
        return 0.
    if name=="DEM" and layer.unit=="m":
        relief=np.ptp(values)/config.relief_saturation_meters
        slope=terrain(layer,metric_basis(layer))[1]
        finite=slope[np.isfinite(slope)]
        if not finite.size:
            return float(min(1.,relief))
        angles=np.degrees(finite)
        if np.percentile(angles,90)<config.flat_slope_p90_degrees and np.ptp(values)<config.flat_relief_meters:
            return 0.
        # 保留原地形筛选权重，统一到有效邻域的梯度。
        steep=min(1.,np.mean(angles>25)/config.steep_ratio_saturation)
        slope_term=min(1.,angles.mean()/config.slope_saturation_degrees)
        return float(.45*slope_term+.30*min(1.,relief)+.25*steep)
    if name=="InSAR" and layer.velocity:
        return float(min(1.,np.percentile(np.abs(values*layer.scale),95)/40))
    # 未定量的产品只用局地纹理差，不解释为速度或高差。
    lo,hi=np.percentile(values,[5,95])
    return float((hi-lo)/(abs(lo)+abs(hi)+1e-6))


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
    *, ir_path=None, rgb_pre_path=None, prompt="",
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

    from contextlib import ExitStack
    valid=compute_optical_valid_block_mask(optical_path,optical_meta,heatmap_rows,heatmap_cols,effective_config)
    scores={}
    supplied={"DEM":dem_path,"InSAR":insar_path,"IR":ir_path,"RGB_pre":rgb_pre_path}
    with ExitStack() as stack:
        datasets={k:stack.enter_context(rasterio.open(v)) for k,v in supplied.items() if v is not None}
        coherence=stack.enter_context(rasterio.open(coherence_path)) if coherence_path and insar_path else None
        for name,dataset in datasets.items():
            grid=np.zeros(valid.shape,np.float32)
            available=False
            for i,j in zip(*valid.nonzero()):
                x,y=int(j)*block_size,int(i)*block_size
                window=(x,y,min(image_width-x,block_size),min(image_height-y,block_size))
                try:
                    layer=read_registered(dataset,optical_meta,window,bands=(1,2,3) if name=="RGB_pre" else (1,))
                    if name=="InSAR" and coherence:
                        quality=read_registered(coherence,optical_meta,window)
                        layer.valid_mask &= quality.valid_mask & (quality.values>=effective_config.coherence_min_threshold)
                except (ValueError,IndexError) as exc:
                    logger.warning("%s 配准或质量依据不足 %s",name,exc)
                    break
                if not layer.valid_mask.any():
                    continue
                available=True
                if name=="RGB_pre":
                    after,mask=read_window(optical_path,optical_meta,window=window)
                    kept=mask & layer.valid_mask
                    if kept.any():
                        change=np.abs(np.asarray(after,dtype=float)-layer.values)
                        grid[i,j]=min(1.,np.percentile(change[kept],95)/100.)
                else:
                    grid[i,j]=auxiliary_score(name,layer,effective_config)
            if available:
                scores[name]=grid
    if sar_pre_path and sar_post_path:
        scores["SAR_change"]=compute_bitemporal_sar_block_grid(
            sar_pre_path,sar_post_path,optical_meta,heatmap_rows,heatmap_cols,effective_config)
    prior_mode,sources=resolve_prior_mode(dem_path if "DEM" in scores else None,
        insar_path if "InSAR" in scores else None,sar_pre_path,sar_post_path)
    if scores and prior_mode=="optical_only":
        prior_mode="other_aux"
    union=np.zeros_like(valid,dtype=np.float32)
    selected=np.zeros_like(valid)
    rois=[]
    if not scores:
        from .pipeline import screen_optical_thumbnail_rois,OpticalScreeningConfig
        rois=screen_optical_thumbnail_rois(optical_path,optical_meta,OpticalScreeningConfig(),prompt=prompt)
        for roi in rois:
            x,y,w,h=roi.core_window_xywh
            where=np.s_[y//block_size:math.ceil((y+h)/block_size),x//block_size:math.ceil((x+w)/block_size)]
            union[where]=np.maximum(union[where],roi.prior_score)
            selected[where]=True
    for name,grid in scores.items():
        grid=np.where(valid,grid,0.)
        union=np.maximum(union,grid)
        active=valid & (grid>=effective_config.score_threshold)
        if effective_config.morph_close_iterations>0:
            active |= ndimage.binary_closing(active,iterations=effective_config.morph_close_iterations)&valid
        labels,count=ndimage.label(active,np.ones((3,3)))
        for number,slices in enumerate(ndimage.find_objects(labels),1):
            component=labels[slices]==number
            peak=float(grid[slices][component].max())
            if component.sum()<effective_config.min_component_blocks and peak<effective_config.high_confidence_block_threshold:
                continue
            selected[slices] |= component
            sy,sx=slices
            x,y=sx.start*block_size,sy.start*block_size
            right,bottom=min(image_width,sx.stop*block_size),min(image_height,sy.stop*block_size)
            rois.append(PriorRegionOfInterest(roi_id=f"{name}_{number:04d}",prior_score=peak,
                core_window_xywh=[x,y,right-x,bottom-y],prior_sources=[name],prior_mode=prior_mode,
                wgs84_bbox=extract_wgs84_bbox([x,y,right,bottom],optical_meta),block_count=int(component.sum())))
    return PriorScreeningResult(prior_mode=prior_mode,prior_sources=list(scores) or sources,
        block_size_pixels=block_size,heatmap_rows=heatmap_rows,heatmap_cols=heatmap_cols,
        prior_heatmap=union,valid_block_mask=valid,rois=rois,
        active_modalities=("RGB",*scores),skipped_block_ratio=1-float((selected&valid).sum())/max(1,valid.sum()))
