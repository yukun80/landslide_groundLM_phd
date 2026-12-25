"""大尺幅遥感滑坡解译统一管线：支持三方案公平对比、统一评测与零边缘指标守卫。"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
import re
from .dynamic_window import model_dependencies
from .prior_screening import read_registered,slope_direction
from ..rag.observations import fingerprint,file_sha
import json
import logging
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np
import rasterio
from scipy import ndimage

from xiaomi_lens.large_scale.dynamic_window import (
    DynamicWindowConfig,
    ExpandedWindowPlan,
    WindowInterpretationRecord,
    expand_roi_window,
    interpret_window_plans,
    merge_overlapping_window_plans,
)
from xiaomi_lens.large_scale.geo_aggregator import (
    GeoAggregationConfig,
    GeoGridAggregator,
    build_master_valid_mask,
    export_hazards_and_cards,
    roundtrip_geojson_pixel_error,
    write_fused_mask_geotiff,
)
from xiaomi_lens.large_scale.prior_screening import (
    OpticalImageMetadata,
    PriorRegionOfInterest,
    ScreeningConfig,
    extract_wgs84_bbox,
    inspect_optical_metadata,
    screen_physical_priors,
)
from xiaomi_lens.local_demo.geoio import read_window
from xiaomi_lens.local_demo.geojob import axis_windows
from xiaomi_lens.model.base_interpreter import (
    BaseLandslideInterpreter,
    JsonValue,
    build_interpreter,
)
from xiaomi_lens.rag.retriever import BimodalRetriever

logger = logging.getLogger(__name__)

StrategyName = Literal[
    "brute_force_sliding_window",
    "optical_coarse_to_fine",
    "physical_prior_coarse_to_fine",
]

FORBIDDEN_EDGE_METRIC_TOKENS: tuple[str, ...] = (
    "boundary",
    "edge",
    "bf1",
    "hausdorff",
)


@dataclass(kw_only=True)
class LargeScaleScene:
    """单景大尺幅遥感测试场景路径定义，兼容配准 DEM+InSAR 与缺失高程 GVLM 代理场景。"""

    scene_id: str
    optical_path: Path
    dem_path: Path | None = None
    insar_path: Path | None = None
    coherence_path: Path | None = None
    sar_pre_path: Path | None = None
    sar_post_path: Path | None = None
    label_path: Path | None = None
    hidden_label_path: Path | None = None
    description: str = ""
    ir_path: Path | None = None
    rgb_pre_path: Path | None = None
    roads_path: Path | None = None

    @classmethod
    def from_gvlm_scene_dir(cls, scene_dir: Path) -> LargeScaleScene:
        """从 GVLM_1.1_8bit 场景目录自动装配灾后高分光学图与双时相 SAR 代理通道（缺 DEM）。"""
        resolved = scene_dir.resolve()
        optical = resolved / "img2_HR.tif"
        sar_pre = resolved / "img1_SAR.tif"
        sar_post = resolved / "img2_SAR.tif"
        label = resolved / "label.tif"
        if not optical.exists():
            raise FileNotFoundError(f"GVLM 场景缺少灾后光学主图: {optical}")
        else:
            pass
        return cls(
            scene_id=resolved.name,
            optical_path=optical,
            dem_path=None,
            insar_path=None,
            coherence_path=None,
            sar_pre_path=sar_pre if sar_pre.exists() else None,
            sar_post_path=sar_post if sar_post.exists() else None,
            label_path=label if label.exists() else None,
            hidden_label_path=None,
            description="GVLM 1.1 大尺幅实景（高程 DEM 与 InSAR 缺失，采用双时相 SAR 代理先验）",
        )


@dataclass(kw_only=True)
class OpticalScreeningConfig:
    """纯光学低倍率缩略图粗筛对照组超参数。"""

    preview_max_pixels: int = 1024
    score_threshold: float = 0.58
    min_component_pixels: int = 12
    morph_close_iterations: int = 1
    zscore_saturation: float = 4.0


@dataclass(kw_only=True)
class LargeScalePipelineConfig:
    """大尺幅由粗到精管线与三方案对比统一超参数。"""

    brute_force_tile_pixels: int = 512
    brute_force_overlap_pixels: int = 128
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)
    optical_screening: OpticalScreeningConfig = field(default_factory=OpticalScreeningConfig)
    dynamic_window: DynamicWindowConfig = field(default_factory=DynamicWindowConfig)
    aggregation: GeoAggregationConfig = field(default_factory=GeoAggregationConfig)
    min_gt_component_pixels: int = 16
    target_recall_overlap_threshold: float = 0.15
    hidden_optical_contrast_threshold: float = 32.0


@dataclass(kw_only=True)
class StrategyRunResult:
    """单个大景策略运行后的产物路径与指标摘要。"""

    strategy_name: StrategyName
    prior_mode: str
    prior_sources: list[str]
    rois_count: int
    windows_executed: int
    brute_force_windows_total: int
    screening_seconds: float
    inference_seconds: float
    fusion_seconds: float
    total_seconds: float
    fused_mask_path: Path
    hazards_geojson_path: Path
    hazard_cards_path: Path
    roi_logs_path: Path
    geojson_roundtrip_error_pixels: float
    metrics: dict[str, JsonValue]


def assert_no_edge_metrics(payload: object, path_prefix: str = "") -> None:
    """递归检查输出指标结构，严格禁止包含任何边缘检测定量指标键。"""
    if isinstance(payload, dict):
        for raw_key, value in payload.items():
            key_text = str(raw_key)
            lowered = key_text.lower()
            full_key = f"{path_prefix}.{key_text}" if path_prefix else key_text
            for forbidden in FORBIDDEN_EDGE_METRIC_TOKENS:
                if forbidden in lowered:
                    raise AssertionError(
                        f"违反评测红线：检测到禁止的边缘指标键 {full_key!r} (命中 {forbidden!r})"
                    )
                else:
                    pass
            assert_no_edge_metrics(value, full_key)
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            assert_no_edge_metrics(item, f"{path_prefix}[{idx}]")
    else:
        pass


def build_brute_force_plans(
    optical_meta: OpticalImageMetadata,
    master_valid_mask: np.ndarray,
    config: LargeScalePipelineConfig,
) -> list[ExpandedWindowPlan]:
    """策略 1：复用 geojob.axis_windows 生成全图机械滑窗扫描计划。"""
    x_slices = axis_windows(
        optical_meta["width"],
        edge=config.brute_force_tile_pixels,
        overlap=config.brute_force_overlap_pixels,
    )
    y_slices = axis_windows(
        optical_meta["height"],
        edge=config.brute_force_tile_pixels,
        overlap=config.brute_force_overlap_pixels,
    )
    plans: list[ExpandedWindowPlan] = []
    tile_index = 0
    for win_y, win_h, _, _ in y_slices:
        for win_x, win_w, _, _ in x_slices:
            if not master_valid_mask[win_y : win_y + win_h, win_x : win_x + win_w].any():
                continue
            else:
                pass
            tile_index += 1
            win_xywh = [int(win_x), int(win_y), int(win_w), int(win_h)]
            win_xyxy = [win_x, win_y, win_x + win_w, win_y + win_h]
            plans.append(
                ExpandedWindowPlan(
                    roi_id=f"bf_{tile_index:04d}",
                    core_window_xywh=list(win_xywh),
                    expanded_window_xywh=list(win_xywh),
                    sub_windows_xywh=[win_xywh],
                    prior_score=1.0,
                    prior_sources=["brute_force_grid"],
                    prior_mode="brute_force_grid",
                    wgs84_bbox=extract_wgs84_bbox(win_xyxy, optical_meta),
                    expansion_direction_xy=[0.0, 0.0],
                )
            )
    return plans


def screen_optical_thumbnail_rois(
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    config: OpticalScreeningConfig,
    prompt: str = "",
) -> list[PriorRegionOfInterest]:
    """策略 2：仅依赖低倍率光学 RGB 缩略图的色调裸露反差与纹理粗筛，不使用物理先验。"""
    thumb_image, thumb_valid = read_window(
        optical_path,
        optical_meta,
        preview_edge=config.preview_max_pixels,
    )
    rgb = np.asarray(thumb_image, dtype=np.float32)
    thumb_h, thumb_w = rgb.shape[:2]
    if not thumb_valid.any():
        return []
    else:
        pass
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    gray = rgb.mean(axis=2)
    # 仅使用纯光学裸土色度反差与局部灰度异常，隐蔽植被覆盖滑坡在此信号下较弱。
    bare_soil_index = (red - green) + 0.5 * (red - blue)
    valid_bare = bare_soil_index[thumb_valid]
    bare_median = float(np.median(valid_bare))
    bare_mad = max(1.4826 * float(np.median(np.abs(valid_bare - bare_median))), 6.0)
    bare_z = np.clip((bare_soil_index - bare_median) / (bare_mad * config.zscore_saturation), 0.0, 1.0)

    valid_gray = gray[thumb_valid]
    gray_median = float(np.median(valid_gray))
    gray_mad = max(1.4826 * float(np.median(np.abs(valid_gray - gray_median))), 8.0)
    bright_z = np.clip((gray - gray_median) / (gray_mad * config.zscore_saturation), 0.0, 1.0)

    local_mean = ndimage.uniform_filter(gray, size=7, mode="nearest")
    local_sq_mean = ndimage.uniform_filter(gray * gray, size=7, mode="nearest")
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
    valid_std = local_std[thumb_valid]
    std_median = float(np.median(valid_std))
    std_mad = max(1.4826 * float(np.median(np.abs(valid_std - std_median))), 4.0)
    texture_z = np.clip((local_std - std_median) / (std_mad * config.zscore_saturation), 0.0, 1.0)

    # 明亮裸露、低反差纹理、承灾体语境采用预先指定的不同的特征权重。
    weights=(.55,.30,.15)
    if re.search("隐蔽|低反差|植被|暗色",prompt):
        weights=(.20,.10,.70)
    elif re.search("道路|房屋|居民|建筑|河流",prompt):
        weights=(.30,.45,.25)
    score=weights[0]*bare_z+weights[1]*bright_z+weights[2]*texture_z
    score_map=np.where(thumb_valid,score,0.).astype(np.float32)
    for scale in (2,4):
        # 低分辨率金字塔逐层补回聚集弱响应，保持原始候选。
        small=ndimage.uniform_filter(score_map,size=scale,mode="nearest")[::scale,::scale]
        projected=small.repeat(scale,0).repeat(scale,1)[:thumb_h,:thumb_w]
        score_map=np.maximum(score_map,np.where(thumb_valid,projected,0))
    active = score_map >= config.score_threshold
    if config.morph_close_iterations > 0 and active.any():
        active |= (
            ndimage.binary_closing(
                active,
                structure=np.ones((5, 5), dtype=np.bool_),
                iterations=config.morph_close_iterations,
            )
            & thumb_valid
        )
    else:
        pass
    labeled, comp_count = ndimage.label(active, structure=np.ones((3, 3), dtype=np.int32))
    scale_x = optical_meta["width"] / float(thumb_w)
    scale_y = optical_meta["height"] / float(thumb_h)

    rois: list[PriorRegionOfInterest] = []
    candidates: list[tuple[float, list[int], int]] = []
    for comp_id in range(1, comp_count + 1):
        comp_mask = labeled == comp_id
        comp_pixels = int(comp_mask.sum())
        if comp_pixels < config.min_component_pixels:
            continue
        else:
            pass
        ys, xs = np.nonzero(comp_mask)
        x0 = max(0, int(math.floor(float(xs.min()) * scale_x)))
        y0 = max(0, int(math.floor(float(ys.min()) * scale_y)))
        x1 = min(optical_meta["width"], int(math.ceil(float(xs.max() + 1) * scale_x)))
        y1 = min(optical_meta["height"], int(math.ceil(float(ys.max() + 1) * scale_y)))
        peak_score = float(score_map[comp_mask].max())
        candidates.append((peak_score, [x0, y0, max(1, x1 - x0), max(1, y1 - y0)], comp_pixels))

    candidates.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
    for idx, (score_val, core_xywh, comp_pixels) in enumerate(candidates, start=1):
        xyxy = [
            core_xywh[0],
            core_xywh[1],
            core_xywh[0] + core_xywh[2],
            core_xywh[1] + core_xywh[3],
        ]
        rois.append(
            PriorRegionOfInterest(
                roi_id=f"opt_{idx:03d}",
                core_window_xywh=core_xywh,
                prior_score=round(score_val, 4),
                prior_sources=["optical_thumbnail_contrast"],
                wgs84_bbox=extract_wgs84_bbox(xyxy, optical_meta),
                prior_mode="optical_only",
                block_count=comp_pixels,
            )
        )
    return rois


def read_ground_truth_mask(label_path: Path, expected_shape: tuple[int, int]) -> np.ndarray:
    """读取二值真值滑坡栅格（兼容缺失 CRS 头的 GVLM label.tif）。"""
    with rasterio.open(label_path) as dataset:
        raw = dataset.read(1)
    assert raw.shape == expected_shape, (
        f"真值标签尺寸 {raw.shape} 与光学主图 {expected_shape} 不一致"
    )
    return (raw > 0).astype(np.bool_)


def classify_hidden_gt_components(
    gt_mask: np.ndarray,
    valid_mask: np.ndarray,
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    hidden_label_path: Path | None,
    config: LargeScalePipelineConfig,
) -> tuple[list[tuple[int, np.ndarray, bool, float]], str]:
    """隐蔽目标只读取独立标注，低反差不产生真值。"""
    if hidden_label_path is None or not hidden_label_path.is_file():
        return [],"N/A，缺少独立隐蔽标注"
    labels,n=ndimage.label(gt_mask&valid_mask,np.ones((3,3)))
    hidden=read_ground_truth_mask(hidden_label_path,gt_mask.shape)
    regions=[]
    for i in range(1,n+1):
        region=labels==i
        if region.sum()>=config.min_gt_component_pixels:
            regions.append((i,region,bool((region&hidden).any()),0.))
    return regions,"explicit"


def compute_large_scale_metrics(
    fused_mask: np.ndarray,
    master_valid_mask: np.ndarray,
    scene: LargeScaleScene,
    optical_meta: OpticalImageMetadata,
    total_seconds: float,
    screening_seconds: float,
    inference_seconds: float,
    fusion_seconds: float,
    windows_executed: int,
    brute_force_windows_total: int,
    config: LargeScalePipelineConfig,
) -> dict[str, JsonValue]:
    """严格计算大尺幅核心评测指标，绝不包含任何边缘检测指标。"""
    skipped_tile_ratio = (
        max(0.0, 1.0 - (windows_executed / float(brute_force_windows_total)))
        if brute_force_windows_total > 0
        else 0.0
    )

    metrics: dict[str, JsonValue] = {
        "total_seconds": round(float(total_seconds), 4),
        "screening_seconds": round(float(screening_seconds), 4),
        "inference_seconds": round(float(inference_seconds), 4),
        "fusion_seconds": round(float(fusion_seconds), 4),
        "windows_executed": int(windows_executed),
        "brute_force_windows_total": int(brute_force_windows_total),
        "skipped_tile_ratio": round(float(skipped_tile_ratio), 4),
        "predicted_positive_pixels": int((fused_mask == 1).sum()),
    }

    if scene.label_path is not None and scene.label_path.exists():
        gt_mask = read_ground_truth_mask(scene.label_path, fused_mask.shape)
        pred_mask = (fused_mask == 1) & master_valid_mask
        truth_mask = gt_mask & master_valid_mask
        tp = int((pred_mask & truth_mask).sum())
        fp = int((pred_mask & ~truth_mask).sum())
        fn = int((~pred_mask & truth_mask).sum())
        union=tp+fp+fn
        components,criterion=classify_hidden_gt_components(
            gt_mask,master_valid_mask,scene.optical_path,optical_meta,scene.hidden_label_path,config)
        hidden=[region for _,region,is_hidden,_ in components if is_hidden]
        hits=sum((pred_mask&region).sum()/region.sum()>=config.target_recall_overlap_threshold for region in hidden)
        metrics.update(overall_mIoU=round(tp/union,4) if union else None,
                       overall_F1=round(2*tp/(2*tp+fp+fn),4) if union else None,
                       hidden_landslide_recall=round(hits/len(hidden),4) if hidden else None,
                       hidden_target_criterion=criterion if hidden else "N/A，缺少独立标注或分母为空")
    else:
        metrics.update(overall_mIoU=None,overall_F1=None,hidden_landslide_recall=None,
                       missing="N/A，无独立参考标注")
    assert_no_edge_metrics(metrics)
    return metrics


def run_large_scale_strategy(
    scene: LargeScaleScene,
    strategy_name: StrategyName,
    interpreter: BaseLandslideInterpreter | None,
    output_dir: Path,
    config: LargeScalePipelineConfig | None = None,
    retriever: BimodalRetriever | None = None,
    prompt_override: str = "",
    eval_only: bool = False,
    *, model_identity=None,
) -> StrategyRunResult:
    """运行单个大景解译策略并导出 GeoTIFF、GeoJSON、隐患卡片与公平评测指标。"""
    effective_config = config if config is not None else LargeScalePipelineConfig()
    strategy_dir = output_dir / strategy_name
    if not eval_only:
        strategy_dir.mkdir(parents=True,exist_ok=True)
    t_screen_start=time.monotonic()
    task=effective_config.dynamic_window.task
    if re.search("道路|房屋|承灾体|村庄|居民|建筑|周边环境|河流",prompt_override):
        task="T3" if re.search("小于|大于|超过|筛选",prompt_override) else "T5"
    dynamic=replace(effective_config.dynamic_window,task=task,coherence_min=effective_config.screening.coherence_min_threshold)
    optical_meta = inspect_optical_metadata(scene.optical_path)
    master_valid_mask = build_master_valid_mask(
        scene.optical_path,
        optical_meta,
        tile_pixels=effective_config.aggregation.valid_read_tile_pixels,
    )
    if not 0<=effective_config.brute_force_overlap_pixels<effective_config.brute_force_tile_pixels:
        raise ValueError("逐窗扫描需要合理的重叠宽度")
    brute_force_plans = build_brute_force_plans(optical_meta, master_valid_mask, effective_config)
    brute_force_total = len(brute_force_plans)

    coarse_mode="optical_only"
    if strategy_name=="brute_force_sliding_window":
        window_plans=brute_force_plans
        prior_mode="brute_force_grid"
        prior_sources=["brute_force_grid"]
    elif strategy_name in ("optical_coarse_to_fine","physical_prior_coarse_to_fine"):
        rois=screen_optical_thumbnail_rois(scene.optical_path,optical_meta,effective_config.optical_screening,prompt_override)
        prior_sources=["optical_thumbnail_contrast"]
        prior_mode="optical_only"
        if strategy_name=="physical_prior_coarse_to_fine" and any(
                [scene.dem_path,scene.insar_path,scene.ir_path,scene.rgb_pre_path,scene.sar_pre_path and scene.sar_post_path]):
            result=screen_physical_priors(scene.optical_path,scene.dem_path,scene.insar_path,scene.coherence_path,
                scene.sar_pre_path,scene.sar_post_path,effective_config.screening,
                ir_path=scene.ir_path,rgb_pre_path=scene.rgb_pre_path,prompt=prompt_override)
            if result.prior_mode!="optical_only":
                coarse_mode="optical_plus_aux_union"
                prior_mode=result.prior_mode
                prior_sources+=result.prior_sources
                rois.extend(result.rois)
        window_plans=[]
        for roi in rois:
            if (coarse_mode=="optical_plus_aux_union" and task in ("T3","T4","T5") and "DEM" in prior_sources):
                with rasterio.open(scene.dem_path) as dem:
                    layer=read_registered(dem,optical_meta,roi.core_window_xywh)
                    roi.downslope_aspect_deg,roi.dominant_gradient_xy=slope_direction(layer)
            # 独立外扩与分块，不作全局候选截断。精细预测在母图聚合。
            plan=expand_roi_window(roi,optical_meta,dynamic)
            plan.coarse_mode=coarse_mode
            window_plans.append(plan)
    else:
        raise ValueError(f"未知筛选策略 {strategy_name}")
    rois_count=len(window_plans)
    screening_seconds=time.monotonic()-t_screen_start

    t_infer_start = time.monotonic()
    window_records: list[WindowInterpretationRecord] = interpret_window_plans(
        strategy_name=strategy_name,
        window_plans=window_plans,
        optical_path=scene.optical_path,
        optical_meta=optical_meta,
        interpreter=interpreter,
        output_dir=strategy_dir,
        dem_path=scene.dem_path,
        insar_path=scene.insar_path,
        coherence_path=scene.coherence_path,
        sar_pre_path=scene.sar_pre_path,
        sar_post_path=scene.sar_post_path,
        retriever=retriever,
        config=dynamic,ir_path=scene.ir_path,rgb_pre_path=scene.rgb_pre_path,roads_path=scene.roads_path,
        policy=asdict(effective_config),model_identity=model_identity,
        prompt_override=prompt_override,
        eval_only=eval_only,
    )
    wall_infer_seconds = time.monotonic() - t_infer_start
    has_cached=eval_only or any(rec.from_cache for rec in window_records)
    inference_seconds=wall_infer_seconds
    plans_path=strategy_dir/"roi_plans.json"
    by_roi = {}
    for rec in window_records:
        for roi_id in rec.evidence["roi_ids"]:
            by_roi.setdefault(roi_id, set()).update(rec.evidence["active_modalities"])
    for plan in window_plans:
        plan.active_modalities = sorted(by_roi[plan.roi_id])
    payload=[plan.to_contract_dict() for plan in window_plans]
    if eval_only:
        if payload!=json.loads(plans_path.read_text()):
            raise ValueError("视窗证据与本次输入不一致")
    else:
        plans_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    t_fuse_start = time.monotonic()
    aggregator = GeoGridAggregator(
        optical_meta=optical_meta,
        master_valid_mask=master_valid_mask,
        config=effective_config.aggregation,
    )
    for rec in window_records:
        prob_map = np.load(rec.prob_map_path).astype(np.float32)
        aggregator.add_window_prediction(rec.window_xywh, prob_map)
    fused_prob, fused_mask = aggregator.finalize()
    fused_mask_path=strategy_dir/"fused_mask.tif"
    hazards_geojson_path=strategy_dir/"hazards.geojson"
    hazard_cards_path=strategy_dir/"hazard_cards.json"
    if not eval_only:
        write_fused_mask_geotiff(fused_mask,optical_meta,fused_mask_path)
        hazards_geojson_path,hazard_cards_path,_=export_hazards_and_cards(
            fused_mask,fused_prob,optical_meta,window_records,strategy_dir,config=effective_config.aggregation)
    else:
        with rasterio.open(fused_mask_path) as ds:
            if not np.array_equal(ds.read(1),fused_mask):
                raise ValueError("母图回拼与已保存结果不同")
    files=[hazards_geojson_path,hazard_cards_path,fused_mask_path,plans_path]
    receipt=strategy_dir/"aggregation.json"
    checks={p.name:file_sha(p) for p in files}
    if eval_only and json.loads(receipt.read_text())!=checks:
        raise ValueError("合并成果受损")
    if not eval_only:
        receipt.write_text(json.dumps(checks))
    roundtrip_err=roundtrip_geojson_pixel_error(hazards_geojson_path,optical_meta) if optical_meta["crs"] else None
    fusion_seconds = time.monotonic() - t_fuse_start
    total_seconds = screening_seconds + inference_seconds + fusion_seconds

    metrics = compute_large_scale_metrics(
        fused_mask=fused_mask,
        master_valid_mask=master_valid_mask,
        scene=scene,
        optical_meta=optical_meta,
        total_seconds=total_seconds,
        screening_seconds=screening_seconds,
        inference_seconds=inference_seconds,
        fusion_seconds=fusion_seconds,
        windows_executed=len(window_records),
        brute_force_windows_total=brute_force_total,
        config=effective_config,
    )
    metrics.update(coarse_mode=coarse_mode,formal_metrics_eligible=False,cache_replay=has_cached,
                   empty_reason=None if window_plans else "有效区内无候选",
                   score_sha=fingerprint([checks,asdict(effective_config),
                       [file_sha(p) if p and p.exists() else None for p in (scene.label_path,scene.hidden_label_path)]]))
    if has_cached:
        for key in ("total_seconds","screening_seconds","inference_seconds","fusion_seconds"):
            metrics[key]=None
    metrics["prior_mode"] = prior_mode
    metrics["prior_sources"] = list(prior_sources)
    metrics["rois_count"] = int(rois_count)
    metrics["geojson_roundtrip_error_pixels"] = roundtrip_err
    assert_no_edge_metrics(metrics)

    return StrategyRunResult(
        strategy_name=strategy_name,
        prior_mode=prior_mode,
        prior_sources=prior_sources,
        rois_count=rois_count,
        windows_executed=len(window_records),
        brute_force_windows_total=brute_force_total,
        screening_seconds=round(screening_seconds, 4),
        inference_seconds=round(inference_seconds, 4),
        fusion_seconds=round(fusion_seconds, 4),
        total_seconds=round(total_seconds, 4),
        fused_mask_path=fused_mask_path,
        hazards_geojson_path=hazards_geojson_path,
        hazard_cards_path=hazard_cards_path,
        roi_logs_path=strategy_dir / "roi_logs.jsonl",
        geojson_roundtrip_error_pixels=roundtrip_err,
        metrics=metrics,
    )


def run_three_strategy_comparison(
    scene: LargeScaleScene,
    interpreter: BaseLandslideInterpreter | None,
    output_dir: Path,
    strategies: list[StrategyName] | None = None,
    config: LargeScalePipelineConfig | None = None,
    retriever: BimodalRetriever | None = None,
    prompt_override: str = "",
    eval_only: bool = False,
    *,model_identity=None,
) -> dict[str, JsonValue]:
    """在同一大景、同一解释器底座与同一后处理口径下公平执行三方案对比并落盘结果。"""
    active_strategies: list[StrategyName] = (
        strategies
        if strategies is not None
        else [
            "brute_force_sliding_window",
            "optical_coarse_to_fine",
            "physical_prior_coarse_to_fine",
        ]
    )
    scene_out = output_dir / scene.scene_id
    if not eval_only:
        scene_out.mkdir(parents=True, exist_ok=True)
    optical_meta = inspect_optical_metadata(scene.optical_path)

    strategy_summaries: dict[str, JsonValue] = {}
    resolved_model_name = interpreter.model_name if interpreter is not None else ""
    identity=model_identity or (model_dependencies(interpreter) if interpreter is not None else None)
    for strategy in active_strategies:
        run_result = run_large_scale_strategy(
            scene=scene,
            strategy_name=strategy,
            interpreter=interpreter,
            output_dir=scene_out,
            config=config,
            retriever=retriever,
            prompt_override=prompt_override,
            eval_only=eval_only, model_identity=identity,
        )
        if not resolved_model_name and run_result.roi_logs_path.exists():
            first_line = run_result.roi_logs_path.read_text(encoding="utf-8").splitlines()
            if first_line:
                resolved_model_name = str(json.loads(first_line[0]).get("model_name", ""))
            else:
                pass
        else:
            pass
        strategy_summaries[strategy] = {
            **run_result.metrics,
            "artifacts": {
                "fused_mask_tif": str(run_result.fused_mask_path),
                "hazards_geojson": str(run_result.hazards_geojson_path),
                "hazard_cards_json": str(run_result.hazard_cards_path),
                "roi_logs_jsonl": str(run_result.roi_logs_path),
            },
        }

    reference=strategy_summaries.get("brute_force_sliding_window",{}).get("total_seconds")
    for row in strategy_summaries.values():
        elapsed=row["total_seconds"]
        row["speedup"]=round(reference/elapsed,4) if reference and elapsed else None
    comparison_payload: dict[str, JsonValue] = {
        "formal_metrics_eligible":False,
        "schema_version": "large_scale_comparison_v1",
        "scene_id": scene.scene_id,
        "scene_description": scene.description,
        "optical_path": str(scene.optical_path),
        "dem_present": scene.dem_path is not None,
        "insar_present": scene.insar_path is not None,
        "bitemporal_sar_present": (
            scene.sar_pre_path is not None and scene.sar_post_path is not None
        ),
        "image_width_pixels": int(optical_meta["width"]),
        "image_height_pixels": int(optical_meta["height"]),
        "crs_name": optical_meta["crs_name"],
        "model_name": resolved_model_name if resolved_model_name else "cached_model",
        "strategies": strategy_summaries,
    }
    assert_no_edge_metrics(comparison_payload)
    metrics_path = scene_out / "comparison_metrics.json"
    if eval_only:
        return comparison_payload
    metrics_path.write_text(
        json.dumps(comparison_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(f"三方案大尺幅对比结果已落盘: {metrics_path}")
    return comparison_payload


def create_interpreter_from_backend(
    backend: str,
    checkpoint: str | Path | None = None,
    max_new_tokens: int = 320,
    max_seq_len: int = 4096,
    rgb_only: bool = False,
) -> BaseLandslideInterpreter:
    """统一通过 BaseLandslideInterpreter 工厂构造底座，支持 B 训练后一键热切换。"""
    normalized = backend.strip().lower()
    if normalized == "xiaomi_lens":
        return build_interpreter(
            "xiaomi_lens",
            checkpoint=checkpoint,
            rgb_only=rgb_only,
            max_new_tokens=max_new_tokens,
            max_seq_len=max_seq_len,
            lazy_load=True,
        )
    elif normalized == "qwen35_sam2":
        interpreter=build_interpreter("qwen35_sam2",checkpoint=checkpoint)
        interpreter.config.max_new_tokens=max_new_tokens
        interpreter.config.max_seq_len=max_seq_len
        return interpreter
    else:
        raise ValueError(f"不支持的大尺幅解释器后端: {backend!r}")


def preview_crop(layers, backend, directory, seed=42, *, eval_only=False):
    """把同一真实裁剪的有效观测转到光学网格。固定问题，分开比较两种输入下的三种策略。"""
    from PIL import Image, ImageDraw
    from .dynamic_window import model_dependencies

    paths={}
    for name,layer in layers.items():
        if name not in ("RGB","DEM","InSAR","IR","RGB_pre"):
            continue
        path=directory/(name+".tif")
        paths[name]=path
        if eval_only:
            if not path.exists():
                raise FileNotFoundError(path)
            continue
        directory.mkdir(parents=True,exist_ok=True)
        values=layer.values
        bands=values[None] if values.ndim==2 else values.transpose(2,0,1)
        if name=="RGB":
            bands=np.concatenate([bands,layer.valid_mask.astype("uint8")[None]*255])
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(path,"w",driver="GTiff",height=values.shape[0],width=values.shape[1],
                    count=len(bands),dtype=values.dtype,crs=layer.crs,transform=layer.transform) as dst:
                dst.write(bands)
                if name=="RGB":
                    from rasterio.enums import ColorInterp
                    dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
                else:
                    dst.write_mask(layer.valid_mask.astype("uint8")*255)
                dst.update_tags(**{k:str(v) for k,v in vars(layer).items()
                                   if k in ("unit","direction","scale") and v is not None})
    groups={"RGB":{}}
    if len(paths)>1:
        groups["multi"]={key.lower()+"_path":path for key,path in paths.items() if key!="RGB"}
    results={}
    cfg=LargeScalePipelineConfig()
    cfg.dynamic_window.seed=seed
    primary="physical_prior_coarse_to_fine"
    if eval_only:
        first = directory/"RGB"/"brute_force_sliding_window"/"window_run.json"
        identity = model_dependencies(None, json.loads(first.read_text())["model"])
    else:
        identity = model_dependencies(backend)
    for name,extra in groups.items():
        scene=LargeScaleScene(scene_id=name,optical_path=paths["RGB"],description="小样本裁剪区",**extra)
        comparison=run_three_strategy_comparison(scene,backend,directory,config=cfg,eval_only=eval_only,
                            prompt_override="请分割光学图中可见的滑坡",model_identity=identity)
        image=Image.fromarray(layers["RGB"].values)
        draw=ImageDraw.Draw(image)
        for strategy,row in comparison["strategies"].items():
            for key in ("hazards_geojson","hazard_cards_json"):
                json.loads(Path(row["artifacts"][key]).read_text())
            with rasterio.open(row["artifacts"]["fused_mask_tif"]) as src:
                if not set(np.unique(src.read(1)))<={0,1,255} or src.shape!=layers["RGB"].valid_mask.shape:
                    raise ValueError("母图掩膜编码或网格异常")
        plans=json.loads((directory/name/primary/"roi_plans.json").read_text())
        for plan in plans:
            for field,color in (("expanded_window_xywh","#3cfce6"),("core_window_xywh","#ffae43")):
                x,y,w,h=plan[field]
                draw.rectangle((x,y,x+w-1,y+h-1),outline=color,width=1)
        if not eval_only:
            image.save(directory/(name+".png"))
        results[name]={"count":len(plans),"rows":comparison["strategies"]}
    return results
