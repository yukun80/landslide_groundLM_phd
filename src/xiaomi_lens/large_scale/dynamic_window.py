"""兼顾周边承灾体的动态视窗自适应外扩、多源窗口组装与零耦合精细解译模块。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import tempfile

from affine import Affine
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from xiaomi_lens.large_scale.prior_screening import (
    OpticalImageMetadata,
    PriorRegionOfInterest,
    extract_wgs84_bbox,
    is_same_raster_grid,
)
from xiaomi_lens.local_demo.geoio import read_window
from xiaomi_lens.local_demo.geojob import axis_windows
from xiaomi_lens.model.base_interpreter import (
    BaseLandslideInterpreter,
    JsonValue,
    RagCaseItem,
    RagContextPayload,
    RagRuleItem,
)
from xiaomi_lens.rag.case_store import StatValue
from xiaomi_lens.rag.retriever import BimodalRetriever
from xiaomi_lens.train.data.domain import (
    compute_physical_stats_from_arrays,
    format_physical_summary,
)

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class DynamicWindowConfig:
    """动态视窗外扩与子视窗切分超参数。"""

    min_window_edge_pixels: int = 512
    max_single_window_edge_pixels: int = 1024
    context_margin_ratio: float = 0.35
    min_context_margin_pixels: int = 96
    downslope_extra_margin_pixels: int = 64
    sub_window_edge_pixels: int = 512
    sub_window_overlap_pixels: int = 128
    use_phys_summary: bool = True
    use_rule_rag: bool = False
    use_case_rag: bool = False
    top_k_rules: int = 3
    top_k_cases: int = 2
    structured_output: bool = True


@dataclass(kw_only=True)
class ExpandedWindowPlan:
    """经周边承灾体缓冲外扩后的精细解译视窗计划。"""

    roi_id: str
    core_window_xywh: list[int]
    expanded_window_xywh: list[int]
    sub_windows_xywh: list[list[int]]
    prior_score: float
    prior_sources: list[str]
    prior_mode: str
    wgs84_bbox: list[float] | None
    expansion_direction_xy: list[float]

    def to_contract_dict(self) -> dict[str, JsonValue]:
        wgs84_value: JsonValue = (
            [float(val) for val in self.wgs84_bbox]
            if self.wgs84_bbox is not None
            else None
        )
        return {
            "roi_id": self.roi_id,
            "core_window_xywh": [int(val) for val in self.core_window_xywh],
            "expanded_window_xywh": [int(val) for val in self.expanded_window_xywh],
            "sub_windows_xywh": [[int(v) for v in win] for win in self.sub_windows_xywh],
            "prior_score": round(float(self.prior_score), 4),
            "prior_sources": list(self.prior_sources),
            "prior_mode": self.prior_mode,
            "wgs84_bbox": wgs84_value,
            "expansion_direction_xy": [
                round(float(self.expansion_direction_xy[0]), 4),
                round(float(self.expansion_direction_xy[1]), 4),
            ],
        }


@dataclass(kw_only=True)
class WindowInterpretationRecord:
    """单个精细视窗的解译输出与落盘缓存索引记录。"""

    window_id: str
    roi_id: str
    window_xywh: list[int]
    core_window_xywh: list[int]
    expanded_window_xywh: list[int]
    prior_score: float
    prior_sources: list[str]
    prior_mode: str
    wgs84_bbox: list[float] | None
    model_name: str
    seconds: float
    prompt_tokens: int
    generated_tokens: int
    mask_count: int
    predicted_pixels: int
    answer: str
    raw_answer: str
    physical_summary: str
    physical_stats: dict[str, JsonValue]
    prob_map_path: str
    mask_path: str
    from_cache: bool = False

    def to_json_dict(self) -> dict[str, JsonValue]:
        wgs84_value: JsonValue = (
            [float(val) for val in self.wgs84_bbox]
            if self.wgs84_bbox is not None
            else None
        )
        return {
            "window_id": self.window_id,
            "roi_id": self.roi_id,
            "window_xywh": [int(val) for val in self.window_xywh],
            "core_window_xywh": [int(val) for val in self.core_window_xywh],
            "expanded_window_xywh": [int(val) for val in self.expanded_window_xywh],
            "prior_score": round(float(self.prior_score), 4),
            "prior_sources": list(self.prior_sources),
            "prior_mode": self.prior_mode,
            "wgs84_bbox": wgs84_value,
            "model_name": self.model_name,
            "seconds": round(float(self.seconds), 4),
            "prompt_tokens": int(self.prompt_tokens),
            "generated_tokens": int(self.generated_tokens),
            "mask_count": int(self.mask_count),
            "predicted_pixels": int(self.predicted_pixels),
            "answer": self.answer,
            "raw_answer": self.raw_answer,
            "physical_summary": self.physical_summary,
            "physical_stats": dict(self.physical_stats),
            "prob_map_path": self.prob_map_path,
            "mask_path": self.mask_path,
            "from_cache": bool(self.from_cache),
        }


def clamp_window_to_image(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    image_width: int,
    image_height: int,
    min_width: int,
    min_height: int,
) -> list[int]:
    """将外扩窗口约束在主图范围内并保证达到最小上下文边长。"""
    target_min_w = min(image_width, min_width)
    target_min_h = min(image_height, min_height)
    width = x1 - x0
    height = y1 - y0
    if width < target_min_w:
        pad = target_min_w - width
        x0 -= pad // 2
        x1 += pad - pad // 2
    else:
        pass
    if height < target_min_h:
        pad = target_min_h - height
        y0 -= pad // 2
        y1 += pad - pad // 2
    else:
        pass
    if x0 < 0:
        x1 = min(image_width, x1 - x0)
        x0 = 0
    else:
        pass
    if y0 < 0:
        y1 = min(image_height, y1 - y0)
        y0 = 0
    else:
        pass
    if x1 > image_width:
        x0 = max(0, x0 - (x1 - image_width))
        x1 = image_width
    else:
        pass
    if y1 > image_height:
        y0 = max(0, y0 - (y1 - image_height))
        y1 = image_height
    else:
        pass
    return [int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))]


def split_expanded_window(
    expanded_window_xywh: list[int],
    config: DynamicWindowConfig,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> list[list[int]]:
    """当外扩视窗超过单次推理上限时，复用 geojob.axis_windows 拆分为重叠子视窗并裁剪空白角块。"""
    exp_x, exp_y, exp_w, exp_h = expanded_window_xywh
    if (
        exp_w <= config.max_single_window_edge_pixels
        and exp_h <= config.max_single_window_edge_pixels
    ):
        return [[exp_x, exp_y, exp_w, exp_h]]
    else:
        x_slices = axis_windows(
            exp_w,
            edge=config.sub_window_edge_pixels,
            overlap=config.sub_window_overlap_pixels,
        )
        y_slices = axis_windows(
            exp_h,
            edge=config.sub_window_edge_pixels,
            overlap=config.sub_window_overlap_pixels,
        )
        sub_windows: list[list[int]] = []
        margin_blocks = max(1, int(math.ceil(config.min_context_margin_pixels / float(block_size_pixels))))
        for sub_y, sub_h, _, _ in y_slices:
            for sub_x, sub_w, _, _ in x_slices:
                win_x = exp_x + sub_x
                win_y = exp_y + sub_y
                if active_block_mask is not None and active_block_mask.size > 0:
                    rows, cols = active_block_mask.shape
                    r0 = max(0, (win_y // block_size_pixels) - margin_blocks)
                    r1 = min(rows, int(math.ceil((win_y + sub_h) / float(block_size_pixels))) + margin_blocks)
                    c0 = max(0, (win_x // block_size_pixels) - margin_blocks)
                    c1 = min(cols, int(math.ceil((win_x + sub_w) / float(block_size_pixels))) + margin_blocks)
                    if not active_block_mask[r0:r1, c0:c1].any():
                        continue
                    else:
                        pass
                else:
                    pass
                sub_windows.append([win_x, win_y, sub_w, sub_h])
        if not sub_windows:
            return [[exp_x, exp_y, min(exp_w, config.sub_window_edge_pixels), min(exp_h, config.sub_window_edge_pixels)]]
        else:
            return sub_windows


def merge_overlapping_window_plans(
    plans: list[ExpandedWindowPlan],
    optical_meta: OpticalImageMetadata,
    config: DynamicWindowConfig,
    overlap_merge_threshold: float = 0.45,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> list[ExpandedWindowPlan]:
    """合并高度重叠的外扩候选视窗，避免相邻碎斑反复触发冗余推理。"""
    if len(plans) <= 1:
        return plans
    else:
        ordered = sorted(plans, key=lambda p: (-p.prior_score, p.expanded_window_xywh[1], p.expanded_window_xywh[0]))
        merged: list[ExpandedWindowPlan] = []
        for candidate in ordered:
            cx0, cy0, cw, ch = candidate.expanded_window_xywh
            cx1 = cx0 + cw
            cy1 = cy0 + ch
            cand_area = max(1, cw * ch)
            merged_idx: int | None = None
            for idx, existing in enumerate(merged):
                ex0, ey0, ew, eh = existing.expanded_window_xywh
                ex1 = ex0 + ew
                ey1 = ey0 + eh
                ix0 = max(cx0, ex0)
                iy0 = max(cy0, ey0)
                ix1 = min(cx1, ex1)
                iy1 = min(cy1, ey1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                else:
                    pass
                inter = (ix1 - ix0) * (iy1 - iy0)
                exist_area = max(1, ew * eh)
                overlap_ratio = inter / float(min(cand_area, exist_area))
                if overlap_ratio >= overlap_merge_threshold:
                    merged_idx = idx
                    break
                else:
                    pass
            if merged_idx is None:
                merged.append(candidate)
            else:
                existing = merged[merged_idx]
                ex0, ey0, ew, eh = existing.expanded_window_xywh
                nx0 = min(cx0, ex0)
                ny0 = min(cy0, ey0)
                nx1 = max(cx1, ex0 + ew)
                ny1 = max(cy1, ey0 + eh)
                new_exp = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                ec0, er0, ecw, ech = existing.core_window_xywh
                cc0, cr0, ccw, cch = candidate.core_window_xywh
                ncx0 = min(ec0, cc0)
                ncy0 = min(er0, cr0)
                ncx1 = max(ec0 + ecw, cc0 + ccw)
                ncy1 = max(er0 + ech, cr0 + cch)
                new_core = [ncx0, ncy0, ncx1 - ncx0, ncy1 - ncy0]
                merged[merged_idx] = ExpandedWindowPlan(
                    roi_id=existing.roi_id,
                    core_window_xywh=new_core,
                    expanded_window_xywh=new_exp,
                    sub_windows_xywh=split_expanded_window(
                        new_exp,
                        config,
                        active_block_mask=active_block_mask,
                        block_size_pixels=block_size_pixels,
                    ),
                    prior_score=max(existing.prior_score, candidate.prior_score),
                    prior_sources=list(dict.fromkeys(existing.prior_sources + candidate.prior_sources)),
                    prior_mode=existing.prior_mode,
                    wgs84_bbox=extract_wgs84_bbox([nx0, ny0, nx1, ny1], optical_meta),
                    expansion_direction_xy=list(existing.expansion_direction_xy),
                )
        return merged


def expand_roi_window(
    roi: PriorRegionOfInterest,
    optical_meta: OpticalImageMetadata,
    config: DynamicWindowConfig | None = None,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> ExpandedWindowPlan:
    """结合滑体主轴、下坡坡向缓冲与最小上下文保障，将核心 ROI 外扩为精细视窗。"""
    effective_config = config if config is not None else DynamicWindowConfig()
    core_x, core_y, core_w, core_h = roi.core_window_xywh
    major_edge = max(core_w, core_h)
    base_margin_x = max(
        effective_config.min_context_margin_pixels,
        int(round(effective_config.context_margin_ratio * core_w)),
    )
    base_margin_y = max(
        effective_config.min_context_margin_pixels,
        int(round(effective_config.context_margin_ratio * core_h)),
    )
    # 短轴适当加宽，避免狭长滑坡周边道路、房屋、水系等承灾体被机械截断。
    minor_axis_bonus = int(round(0.20 * major_edge))
    if core_w < core_h:
        base_margin_x = max(base_margin_x, minor_axis_bonus)
    elif core_h < core_w:
        base_margin_y = max(base_margin_y, minor_axis_bonus)
    else:
        pass

    grad_x = float(roi.dominant_gradient_xy[0]) if len(roi.dominant_gradient_xy) >= 2 else 0.0
    grad_y = float(roi.dominant_gradient_xy[1]) if len(roi.dominant_gradient_xy) >= 2 else 0.0
    grad_norm = math.hypot(grad_x, grad_y)
    extra_left = 0
    extra_right = 0
    extra_top = 0
    extra_bottom = 0
    direction_xy = [0.0, 0.0]
    if grad_norm > 1e-4:
        unit_x = grad_x / grad_norm
        unit_y = grad_y / grad_norm
        direction_xy = [unit_x, unit_y]
        if unit_x > 0.0:
            extra_right = int(round(effective_config.downslope_extra_margin_pixels * unit_x))
        else:
            extra_left = int(round(effective_config.downslope_extra_margin_pixels * (-unit_x)))
        if unit_y > 0.0:
            extra_bottom = int(round(effective_config.downslope_extra_margin_pixels * unit_y))
        else:
            extra_top = int(round(effective_config.downslope_extra_margin_pixels * (-unit_y)))
    else:
        pass

    expanded_xywh = clamp_window_to_image(
        x0=core_x - base_margin_x - extra_left,
        y0=core_y - base_margin_y - extra_top,
        x1=core_x + core_w + base_margin_x + extra_right,
        y1=core_y + core_h + base_margin_y + extra_bottom,
        image_width=optical_meta["width"],
        image_height=optical_meta["height"],
        min_width=effective_config.min_window_edge_pixels,
        min_height=effective_config.min_window_edge_pixels,
    )
    sub_windows = split_expanded_window(
        expanded_xywh,
        effective_config,
        active_block_mask=active_block_mask,
        block_size_pixels=block_size_pixels,
    )
    exp_xyxy = [
        expanded_xywh[0],
        expanded_xywh[1],
        expanded_xywh[0] + expanded_xywh[2],
        expanded_xywh[1] + expanded_xywh[3],
    ]
    return ExpandedWindowPlan(
        roi_id=roi.roi_id,
        core_window_xywh=list(roi.core_window_xywh),
        expanded_window_xywh=expanded_xywh,
        sub_windows_xywh=sub_windows,
        prior_score=roi.prior_score,
        prior_sources=list(roi.prior_sources),
        prior_mode=roi.prior_mode,
        wgs84_bbox=extract_wgs84_bbox(exp_xyxy, optical_meta),
        expansion_direction_xy=direction_xy,
    )


def read_resampled_single_band_crop(
    raster_path: Path,
    same_grid_flag: bool,
    optical_meta: OpticalImageMetadata,
    window_xywh: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """读取与光学窗口像素级对齐的 DEM 或 InSAR 单波段裁剪数组。"""
    win_x, win_y, win_w, win_h = window_xywh
    with rasterio.open(raster_path) as dataset:
        if same_grid_flag:
            read_win = Window(win_x, win_y, win_w, win_h)
            arr = dataset.read(1, window=read_win).astype(np.float32)
            valid = (dataset.read_masks(1, window=read_win) > 0) & np.isfinite(arr)
        else:
            assert optical_meta["transform"] is not None
            affine_opt = Affine(*optical_meta["transform"])
            left_x, top_y = affine_opt * (win_x, win_y)
            right_x, bottom_y = affine_opt * (win_x + win_w, win_y + win_h)
            src_win = from_bounds(
                min(left_x, right_x),
                min(top_y, bottom_y),
                max(left_x, right_x),
                max(top_y, bottom_y),
                transform=dataset.transform,
            )
            arr = dataset.read(
                1,
                window=src_win,
                out_shape=(win_h, win_w),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0.0,
            ).astype(np.float32)
            valid = (
                dataset.read_masks(
                    1,
                    window=src_win,
                    out_shape=(win_h, win_w),
                    resampling=Resampling.nearest,
                    boundless=True,
                )
                > 0
            ) & np.isfinite(arr)
        if dataset.nodata is not None and math.isfinite(float(dataset.nodata)):
            valid &= arr != float(dataset.nodata)
        else:
            pass
    return arr, valid


def read_bitemporal_sar_proxy_crop(
    sar_pre_path: Path,
    sar_post_path: Path,
    same_grid_flag: bool,
    optical_meta: OpticalImageMetadata,
    window_xywh: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """将双时相 SAR 后向散射绝对差分重采样至光学视窗尺寸，作为缺失 InSAR 时的代理通道。"""
    win_x, win_y, win_w, win_h = window_xywh
    with rasterio.open(sar_pre_path) as pre_ds, rasterio.open(sar_post_path) as post_ds:
        band_count = min(int(pre_ds.count), int(post_ds.count))
        band_indexes = list(range(1, band_count + 1))
        if same_grid_flag:
            read_win = Window(win_x, win_y, win_w, win_h)
            pre_arr = pre_ds.read(band_indexes, window=read_win).astype(np.float32)
            post_arr = post_ds.read(band_indexes, window=read_win).astype(np.float32)
            pre_valid = (pre_ds.read_masks(band_indexes, window=read_win) > 0).all(axis=0)
            post_valid = (post_ds.read_masks(band_indexes, window=read_win) > 0).all(axis=0)
        else:
            assert optical_meta["transform"] is not None
            affine_opt = Affine(*optical_meta["transform"])
            left_x, top_y = affine_opt * (win_x, win_y)
            right_x, bottom_y = affine_opt * (win_x + win_w, win_y + win_h)
            src_win = from_bounds(
                min(left_x, right_x),
                min(top_y, bottom_y),
                max(left_x, right_x),
                max(top_y, bottom_y),
                transform=pre_ds.transform,
            )
            pre_arr = pre_ds.read(
                band_indexes,
                window=src_win,
                out_shape=(band_count, win_h, win_w),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0.0,
            ).astype(np.float32)
            post_arr = post_ds.read(
                band_indexes,
                window=src_win,
                out_shape=(band_count, win_h, win_w),
                resampling=Resampling.bilinear,
                boundless=True,
                fill_value=0.0,
            ).astype(np.float32)
            pre_valid = (
                pre_ds.read_masks(
                    band_indexes,
                    window=src_win,
                    out_shape=(band_count, win_h, win_w),
                    resampling=Resampling.nearest,
                    boundless=True,
                )
                > 0
            ).all(axis=0)
            post_valid = (
                post_ds.read_masks(
                    band_indexes,
                    window=src_win,
                    out_shape=(band_count, win_h, win_w),
                    resampling=Resampling.nearest,
                    boundless=True,
                )
                > 0
            ).all(axis=0)
    diff_map = np.abs(post_arr - pre_arr).mean(axis=0).astype(np.float32)
    valid = pre_valid & post_valid & np.isfinite(diff_map)
    return diff_map, valid


def load_cached_window_records(log_path: Path) -> dict[str, WindowInterpretationRecord]:
    """从增量 JSONL 缓存加载已完成且概率图文件存在的精细视窗记录。"""
    cached: dict[str, WindowInterpretationRecord] = {}
    if not log_path.exists():
        return cached
    else:
        for raw_line in log_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            else:
                pass
            item = json.loads(stripped)
            prob_path = Path(str(item["prob_map_path"]))
            if not prob_path.exists():
                continue
            else:
                pass
            wgs84_raw = item.get("wgs84_bbox")
            wgs84_bbox = (
                [float(v) for v in wgs84_raw]
                if isinstance(wgs84_raw, list)
                else None
            )
            record = WindowInterpretationRecord(
                window_id=str(item["window_id"]),
                roi_id=str(item["roi_id"]),
                window_xywh=[int(v) for v in item["window_xywh"]],
                core_window_xywh=[int(v) for v in item["core_window_xywh"]],
                expanded_window_xywh=[int(v) for v in item["expanded_window_xywh"]],
                prior_score=float(item["prior_score"]),
                prior_sources=[str(v) for v in item["prior_sources"]],
                prior_mode=str(item["prior_mode"]),
                wgs84_bbox=wgs84_bbox,
                model_name=str(item["model_name"]),
                seconds=float(item["seconds"]),
                prompt_tokens=int(item["prompt_tokens"]),
                generated_tokens=int(item["generated_tokens"]),
                mask_count=int(item["mask_count"]),
                predicted_pixels=int(item["predicted_pixels"]),
                answer=str(item["answer"]),
                raw_answer=str(item["raw_answer"]),
                physical_summary=str(item["physical_summary"]),
                physical_stats=dict(item.get("physical_stats", {})),
                prob_map_path=str(prob_path),
                mask_path=str(item["mask_path"]),
                from_cache=True,
            )
            cached[record.window_id] = record
        return cached


def compute_window_cache_id(
    strategy_name: str,
    roi_id: str,
    window_xywh: list[int],
    model_name: str,
) -> str:
    """生成稳定可读的视窗缓存键，确保断点续跑与跨策略缓存隔离。"""
    coord_tag = f"{window_xywh[0]}_{window_xywh[1]}_{window_xywh[2]}_{window_xywh[3]}"
    digest = hashlib.sha1(
        f"{strategy_name}|{roi_id}|{coord_tag}|{model_name}".encode("utf-8")
    ).hexdigest()[:10]
    return f"{roi_id}_{coord_tag}_{digest}"


def build_rag_payload_for_window(
    physical_stats: dict[str, StatValue],
    physical_summary: str,
    rgb_image: Image.Image,
    wgs84_bbox: list[float] | None,
    window_id: str,
    retriever: BimodalRetriever | None,
    config: DynamicWindowConfig,
) -> RagContextPayload:
    """组装当前视窗的双模态 RAG 上下文，严格通过纯文本与元数据解耦。"""
    rules_payload: list[RagRuleItem] = []
    cases_payload: list[RagCaseItem] = []
    abstention_gated = False
    if retriever is not None and (config.use_rule_rag or config.use_case_rag):
        with tempfile.TemporaryDirectory(prefix="large_scale_rag_") as temp_dir:
            temp_rgb = Path(temp_dir) / f"{window_id}.png"
            rgb_image.save(temp_rgb)
            retrieval_result = retriever.retrieve(
                physical_stats,
                [temp_rgb],
                use_rule_rag=config.use_rule_rag,
                use_case_rag=config.use_case_rag,
                top_k_rules=config.top_k_rules,
                top_k_cases=config.top_k_cases,
                query_id=window_id,
                query_footprint=wgs84_bbox,
            )
        abstention_gated = bool(retrieval_result.abstention_gated)
        for rule_item in retrieval_result.rules:
            rules_payload.append(
                {
                    "rule_id": str(rule_item.get("rule_id", "RULE")),
                    "title": str(rule_item.get("title", "")),
                    "rule_text": str(rule_item.get("rule_text", "")),
                }
            )
        for case_item in retrieval_result.cases:
            cases_payload.append(
                {
                    "case_id": str(case_item.get("case_id", "CASE")),
                    "case_type": str(case_item.get("case_type", "")),
                    "summary_text": str(case_item.get("summary_text", "")),
                }
            )
    else:
        pass
    return {
        "physical_summary": physical_summary,
        "retrieved_rules": rules_payload,
        "retrieved_cases": cases_payload,
        "use_phys_summary": config.use_phys_summary,
        "use_rule_rag": config.use_rule_rag and bool(rules_payload),
        "use_case_rag": config.use_case_rag and bool(cases_payload),
        "structured_output": config.structured_output,
        "abstention_gated": abstention_gated,
    }


def interpret_window_plans(
    strategy_name: str,
    window_plans: list[ExpandedWindowPlan],
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    interpreter: BaseLandslideInterpreter | None,
    output_dir: Path,
    dem_path: Path | None = None,
    insar_path: Path | None = None,
    coherence_path: Path | None = None,
    sar_pre_path: Path | None = None,
    sar_post_path: Path | None = None,
    retriever: BimodalRetriever | None = None,
    config: DynamicWindowConfig | None = None,
    prompt_override: str = "",
    eval_only: bool = False,
) -> list[WindowInterpretationRecord]:
    """逐视窗读取多源对齐输入、调用统一解释器接口并增量缓存推理日志与概率图。"""
    effective_config = config if config is not None else DynamicWindowConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    windows_dir = output_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "roi_logs.jsonl"

    model_name = interpreter.model_name if interpreter is not None else "cached_model"
    cached_records = load_cached_window_records(log_path)
    cached_by_roi_window: dict[tuple[str, tuple[int, int, int, int]], WindowInterpretationRecord] = {
        (
            rec.roi_id,
            (rec.window_xywh[0], rec.window_xywh[1], rec.window_xywh[2], rec.window_xywh[3]),
        ): rec
        for rec in cached_records.values()
    }
    is_same_dem = is_same_raster_grid(optical_meta, dem_path) if dem_path is not None else False
    is_same_insar = (
        is_same_raster_grid(optical_meta, insar_path) if insar_path is not None else False
    )
    is_same_coh = (
        is_same_raster_grid(optical_meta, coherence_path)
        if coherence_path is not None
        else False
    )
    is_same_sar = (
        is_same_raster_grid(optical_meta, sar_pre_path)
        if (sar_pre_path is not None and sar_post_path is not None)
        else False
    )

    records: list[WindowInterpretationRecord] = []
    for plan in window_plans:
        for sub_window in plan.sub_windows_xywh:
            window_id = compute_window_cache_id(
                strategy_name, plan.roi_id, sub_window, model_name
            )
            roi_win_key = (plan.roi_id, (sub_window[0], sub_window[1], sub_window[2], sub_window[3]))
            if window_id in cached_records:
                records.append(cached_records[window_id])
                continue
            elif eval_only and roi_win_key in cached_by_roi_window:
                records.append(cached_by_roi_window[roi_win_key])
                continue
            else:
                pass
            if eval_only:
                raise FileNotFoundError(
                    f"eval_only 模式下缺少缓存视窗 {window_id}，请先运行推理生成 {log_path}"
                )
            else:
                pass
            if interpreter is None:
                raise ValueError("非 eval_only 模式下必须提供 BaseLandslideInterpreter 实例")
            else:
                pass

            rgb_image, optical_valid = read_window(optical_path, optical_meta, window=sub_window)
            rgb_array = np.asarray(rgb_image, dtype=np.float32)

            dem_crop: np.ndarray | None = None
            dem_valid: np.ndarray | None = None
            if dem_path is not None:
                dem_crop, dem_valid = read_resampled_single_band_crop(
                    dem_path, is_same_dem, optical_meta, sub_window
                )
            else:
                pass

            insar_crop: np.ndarray | None = None
            insar_valid: np.ndarray | None = None
            insar_unit = "编码相对值（0-255，非绝对mm/yr速率）"
            if insar_path is not None:
                insar_crop, insar_valid = read_resampled_single_band_crop(
                    insar_path, is_same_insar, optical_meta, sub_window
                )
                insar_unit = "外置InSAR栅格相对值（非绝对mm/yr速率）"
            elif sar_pre_path is not None and sar_post_path is not None:
                insar_crop, insar_valid = read_bitemporal_sar_proxy_crop(
                    sar_pre_path, sar_post_path, is_same_sar, optical_meta, sub_window
                )
                insar_unit = "双时相SAR后向散射绝对差代理值（dB，非InSAR形变）"
            else:
                pass

            coh_crop: np.ndarray | None = None
            if coherence_path is not None:
                coh_crop, _ = read_resampled_single_band_crop(
                    coherence_path, is_same_coh, optical_meta, sub_window
                )
            else:
                pass

            raw_stats = compute_physical_stats_from_arrays(
                rgb_array,
                dem=dem_crop,
                insar=insar_crop,
                optical_valid=optical_valid,
                dem_valid=dem_valid,
                insar_valid=insar_valid,
                geotransform=optical_meta["transform"],
                insar_unit=insar_unit,
                coherence=coh_crop,
            )
            physical_summary = format_physical_summary(raw_stats)
            stats_for_rag: dict[str, StatValue] = {
                str(k): v
                for k, v in raw_stats.items()
                if isinstance(v, (str, int, float, bool))
            }
            stats_for_json: dict[str, JsonValue] = {
                str(k): v
                for k, v in raw_stats.items()
                if isinstance(v, (str, int, float, bool)) or v is None
            }
            sub_xyxy = [
                sub_window[0],
                sub_window[1],
                sub_window[0] + sub_window[2],
                sub_window[1] + sub_window[3],
            ]
            sub_wgs84 = extract_wgs84_bbox(sub_xyxy, optical_meta)
            rag_context = build_rag_payload_for_window(
                physical_stats=stats_for_rag,
                physical_summary=physical_summary,
                rgb_image=rgb_image,
                wgs84_bbox=sub_wgs84,
                window_id=window_id,
                retriever=retriever,
                config=effective_config,
            )

            if not optical_valid.any():
                prob_map = np.zeros((sub_window[3], sub_window[2]), dtype=np.float32)
                mask_bool = np.zeros((sub_window[3], sub_window[2]), dtype=np.bool_)
                answer_text = "该视窗全为无效像元，已跳过推理。"
                raw_answer_text = answer_text
                elapsed_seconds = 0.0
                prompt_tokens = 0
                generated_tokens = 0
                mask_count = 0
            else:
                prediction = interpreter.predict(
                    rgb=rgb_image,
                    dem=dem_crop,
                    insar=insar_crop,
                    rag_context=rag_context,
                    prompt=prompt_override,
                )
                prob_map = np.where(optical_valid, prediction.prob_map, 0.0).astype(np.float32)
                mask_bool = prediction.mask & optical_valid
                answer_text = prediction.answer
                raw_answer_text = prediction.raw_answer
                elapsed_seconds = float(prediction.seconds)
                prompt_tokens = int(prediction.prompt_tokens)
                generated_tokens = int(prediction.generated_tokens)
                mask_count = int(prediction.mask_count)

            prob_path = windows_dir / f"{window_id}_prob.npy"
            mask_path = windows_dir / f"{window_id}_mask.png"
            np.save(prob_path, prob_map.astype(np.float16))
            Image.fromarray(mask_bool.astype(np.uint8) * 255).save(mask_path)

            record = WindowInterpretationRecord(
                window_id=window_id,
                roi_id=plan.roi_id,
                window_xywh=list(sub_window),
                core_window_xywh=list(plan.core_window_xywh),
                expanded_window_xywh=list(plan.expanded_window_xywh),
                prior_score=plan.prior_score,
                prior_sources=list(plan.prior_sources),
                prior_mode=plan.prior_mode,
                wgs84_bbox=sub_wgs84,
                model_name=model_name,
                seconds=elapsed_seconds,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                mask_count=mask_count,
                predicted_pixels=int(mask_bool.sum()),
                answer=answer_text,
                raw_answer=raw_answer_text,
                physical_summary=physical_summary,
                physical_stats=stats_for_json,
                prob_map_path=str(prob_path),
                mask_path=str(mask_path),
                from_cache=False,
            )
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.to_json_dict(), ensure_ascii=False) + "\n")
            records.append(record)
            logger.info(
                f"视窗解译完成: strategy={strategy_name} window_id={window_id} "
                f"pixels={record.predicted_pixels} seconds={record.seconds:.2f}"
            )
    return records
