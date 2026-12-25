"""地理对齐融合、GeoTIFF 导出与独立滑坡多边形及隐患卡片聚合模块。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
from typing import Literal

from affine import Affine
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import shapes
from rasterio.warp import transform_geom
from scipy import ndimage
from shapely.geometry import mapping, shape

from xiaomi_lens.domain_evaluation import parse_structured_answer
from xiaomi_lens.large_scale.dynamic_window import WindowInterpretationRecord
from xiaomi_lens.large_scale.prior_screening import OpticalImageMetadata
from xiaomi_lens.local_demo.geoio import geographic_box, read_window
from xiaomi_lens.model.base_interpreter import JsonValue

logger = logging.getLogger(__name__)

FusionMode = Literal["gaussian_weighted", "max"]

EXPOSURE_ELEMENT_LEXICON: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("道路", ("道路", "公路", "村道", "路基", "省道", "国道")),
    ("房屋", ("房屋", "建筑", "居民点", "村落", "聚落", "民房")),
    ("水系", ("水系", "河流", "河谷", "溪流", "沟谷", "河道", "水体")),
    ("农田", ("农田", "梯田", "耕地", "果园")),
)

NEGATION_PREFIXES: tuple[str, ...] = (
    "未见",
    "无明显",
    "没有",
    "不含",
    "未发现",
    "无法辨认",
)


@dataclass(kw_only=True)
class GeoAggregationConfig:
    """地理融合与隐患多边形聚合超参数。"""

    fusion_mode: FusionMode = "gaussian_weighted"
    probability_threshold: float = 0.5
    gaussian_sigma_ratio: float = 0.35
    min_hazard_area_pixels: int = 32
    valid_read_tile_pixels: int = 1024


def build_gaussian_window_weight(
    window_height: int,
    window_width: int,
    sigma_ratio: float,
) -> np.ndarray:
    """构造中心峰值 1.0、边缘平滑衰减的 2D 高斯融合权重图以消除拼接缝。"""
    y_coords = np.linspace(-1.0, 1.0, num=window_height, dtype=np.float32)
    x_coords = np.linspace(-1.0, 1.0, num=window_width, dtype=np.float32)
    sigma = max(0.15, float(sigma_ratio) * 2.0)
    weight_y = np.exp(-0.5 * (y_coords / sigma) ** 2)
    weight_x = np.exp(-0.5 * (x_coords / sigma) ** 2)
    return np.outer(weight_y, weight_x).astype(np.float32)


def build_master_valid_mask(
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    tile_pixels: int = 1024,
) -> np.ndarray:
    """分块读取光学主图有效像元掩码，避免整景加载 RGB 数组。"""
    height = optical_meta["height"]
    width = optical_meta["width"]
    master_valid = np.zeros((height, width), dtype=np.bool_)
    for y0 in range(0, height, tile_pixels):
        tile_h = min(tile_pixels, height - y0)
        for x0 in range(0, width, tile_pixels):
            tile_w = min(tile_pixels, width - x0)
            _, tile_valid = read_window(optical_path, optical_meta, window=(x0, y0, tile_w, tile_h))
            master_valid[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile_valid
    return master_valid


class GeoGridAggregator:
    """将多视窗概率图映射回母图地理网格并执行无接缝融合。"""

    def __init__(
        self,
        optical_meta: OpticalImageMetadata,
        master_valid_mask: np.ndarray,
        config: GeoAggregationConfig | None = None,
    ) -> None:
        self.optical_meta = optical_meta
        self.master_valid_mask = np.asarray(master_valid_mask, dtype=np.bool_)
        self.config = config if config is not None else GeoAggregationConfig()
        height = optical_meta["height"]
        width = optical_meta["width"]
        assert self.master_valid_mask.shape == (height, width), (
            f"有效掩码尺寸 {self.master_valid_mask.shape} 与主图 {(height, width)} 不一致"
        )
        self.weighted_prob_sum = np.zeros((height, width), dtype=np.float32)
        self.weight_sum = np.zeros((height, width), dtype=np.float32)
        self.max_prob_map = np.zeros((height, width), dtype=np.float32)
        self.weight_cache: dict[tuple[int, int], np.ndarray] = {}

    def add_window_prediction(
        self,
        window_xywh: list[int],
        prob_map: np.ndarray,
        window_valid_mask: np.ndarray | None = None,
    ) -> None:
        """将一个精细视窗的概率图按地理坐标写入母图融合缓冲区。"""
        win_x, win_y, win_w, win_h = window_xywh
        prob_f32 = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
        assert prob_f32.shape == (win_h, win_w), (
            f"视窗概率图尺寸 {prob_f32.shape} 与窗口 {(win_h, win_w)} 不一致"
        )
        if window_valid_mask is None:
            valid = self.master_valid_mask[win_y : win_y + win_h, win_x : win_x + win_w]
        else:
            valid = (
                np.asarray(window_valid_mask, dtype=np.bool_)
                & self.master_valid_mask[win_y : win_y + win_h, win_x : win_x + win_w]
            )
        cache_key = (win_h, win_w)
        if cache_key not in self.weight_cache:
            self.weight_cache[cache_key] = build_gaussian_window_weight(
                win_h, win_w, self.config.gaussian_sigma_ratio
            )
        else:
            pass
        gaussian_weight = np.where(valid, self.weight_cache[cache_key], 0.0)
        y_slice = slice(win_y, win_y + win_h)
        x_slice = slice(win_x, win_x + win_w)
        self.weighted_prob_sum[y_slice, x_slice] += prob_f32 * gaussian_weight
        self.weight_sum[y_slice, x_slice] += gaussian_weight
        masked_prob = np.where(valid, prob_f32, 0.0)
        np.maximum(
            self.max_prob_map[y_slice, x_slice],
            masked_prob,
            out=self.max_prob_map[y_slice, x_slice],
        )

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """输出融合概率图与 uint8 掩码（0 背景、1 滑坡、255 无效）。"""
        if self.config.fusion_mode == "max":
            fused_prob = self.max_prob_map.copy()
        else:
            fused_prob = np.zeros_like(self.weighted_prob_sum)
            covered = self.weight_sum > 1e-8
            fused_prob[covered] = self.weighted_prob_sum[covered] / self.weight_sum[covered]
        fused_prob = np.where(self.master_valid_mask, np.clip(fused_prob, 0.0, 1.0), 0.0)
        fused_mask = np.where(
            self.master_valid_mask,
            (fused_prob >= self.config.probability_threshold).astype(np.uint8),
            np.uint8(255),
        )
        return fused_prob.astype(np.float32), fused_mask.astype(np.uint8)


def write_fused_mask_geotiff(
    fused_mask: np.ndarray,
    optical_meta: OpticalImageMetadata,
    destination: Path,
) -> Path:
    """导出严格继承母图 CRS 与 Affine 的 uint8 融合掩码 GeoTIFF。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    profile: dict[str, object] = {
        "driver": "GTiff",
        "width": optical_meta["width"],
        "height": optical_meta["height"],
        "count": 1,
        "dtype": "uint8",
        "nodata": 255,
        "compress": "deflate",
        "tiled": True,
        "BIGTIFF": "IF_SAFER",
    }
    if optical_meta["transform"] is not None:
        profile["transform"] = Affine(*optical_meta["transform"])
    else:
        pass
    if optical_meta["crs"] is not None:
        profile["crs"] = optical_meta["crs"]
    else:
        pass
    with rasterio.open(destination, "w", **profile) as dataset:
        dataset.write(fused_mask.astype(np.uint8), 1)
        dataset.update_tags(
            value_0="background",
            value_1="landslide",
            value_255="invalid",
        )
    return destination


def extract_exposure_elements(text: str) -> list[str]:
    """从五段式周边环境文本中提取肯定提及的承灾体清单，排除带否定前缀的词条。"""
    found: list[str] = []
    for element_name, keywords in EXPOSURE_ELEMENT_LEXICON:
        is_present = False
        for keyword in keywords:
            pos = text.find(keyword)
            if pos < 0:
                continue
            else:
                pass
            prefix = text[max(0, pos - 6) : pos]
            if not any(neg in prefix for neg in NEGATION_PREFIXES):
                is_present = True
                break
            else:
                pass
        if is_present:
            found.append(element_name)
        else:
            pass
    return found


def polygonize_component_wgs84(
    component_mask: np.ndarray,
    pixel_bbox_xyxy: list[int],
    optical_meta: OpticalImageMetadata,
) -> tuple[dict[str, JsonValue] | None, dict[str, object]]:
    """使用 rasterio.features.shapes 与 geoio.geographic_box 精确矢量化独立滑坡多边形。"""
    x0, y0, x1, y1 = pixel_bbox_xyxy
    geo_box = geographic_box(pixel_bbox_xyxy, optical_meta)
    if optical_meta["transform"] is None or optical_meta["crs"] is None:
        return None, geo_box
    else:
        sub_mask = component_mask[y0:y1, x0:x1].astype(np.uint8)
        master_affine = Affine(*optical_meta["transform"])
        sub_affine = master_affine * Affine.translation(x0, y0)
        polygons = [
            shape(geom)
            for geom, val in shapes(sub_mask, mask=(sub_mask == 1), transform=sub_affine)
            if int(val) == 1
        ]
        if not polygons:
            return None, geo_box
        else:
            merged = polygons[0]
            for extra_poly in polygons[1:]:
                merged = merged.union(extra_poly)
            native_geom = mapping(merged)
            src_crs = CRS.from_wkt(optical_meta["crs"])
            dst_crs = CRS.from_epsg(4326)
            if src_crs == dst_crs:
                wgs84_geom = native_geom
            else:
                wgs84_geom = transform_geom(src_crs, dst_crs, native_geom)
            return json.loads(json.dumps(wgs84_geom)), geo_box


def windows_overlap_bbox(window_xywh: list[int], bbox_xyxy: list[int]) -> bool:
    """判断精细视窗与独立滑坡外接框是否存在空间交叠。"""
    wx0, wy0, ww, wh = window_xywh
    wx1 = wx0 + ww
    wy1 = wy0 + wh
    bx0, by0, bx1, by1 = bbox_xyxy
    return not (wx1 <= bx0 or bx1 <= wx0 or wy1 <= by0 or by1 <= wy0)


def export_hazards_and_cards(
    fused_mask: np.ndarray,
    fused_prob: np.ndarray,
    optical_meta: OpticalImageMetadata,
    window_records: list[WindowInterpretationRecord],
    output_dir: Path,
    config: GeoAggregationConfig | None = None,
) -> tuple[Path, Path, list[dict[str, JsonValue]]]:
    """提取独立滑坡多边形并聚合局部五段式描述、物理摘要与周边承灾体清单。"""
    effective_config = config if config is not None else GeoAggregationConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    positive_mask = fused_mask == 1
    labeled, component_count = ndimage.label(
        positive_mask, structure=np.ones((3, 3), dtype=np.int32)
    )

    geojson_features: list[dict[str, JsonValue]] = []
    hazard_cards: list[dict[str, JsonValue]] = []
    hazard_index = 0

    for comp_id in range(1, component_count + 1):
        comp_mask = labeled == comp_id
        area_pixels = int(comp_mask.sum())
        if area_pixels < effective_config.min_hazard_area_pixels:
            continue
        else:
            pass
        hazard_index += 1
        hazard_id = f"hazard_{hazard_index:04d}"
        ys, xs = np.nonzero(comp_mask)
        pixel_xyxy = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        mean_prob = float(fused_prob[comp_mask].mean())
        peak_prob = float(fused_prob[comp_mask].max())

        wgs84_geom, geo_box = polygonize_component_wgs84(comp_mask, pixel_xyxy, optical_meta)
        wgs84_parts = geo_box.get("wgs84_bounds_parts")
        wgs84_bbox: list[float] | None = (
            [round(float(val), 6) for val in wgs84_parts[0]]
            if isinstance(wgs84_parts, list) and wgs84_parts
            else None
        )

        overlapping_records = [
            rec for rec in window_records if windows_overlap_bbox(rec.window_xywh, pixel_xyxy)
        ]
        overlapping_records.sort(key=lambda rec: (-rec.predicted_pixels, -rec.prior_score))

        merged_sections: dict[str, str] = {}
        exposure_elements: list[str] = []
        prior_sources_set: list[str] = []
        physical_summaries: list[str] = []
        source_window_ids: list[str] = []
        for rec in overlapping_records:
            source_window_ids.append(rec.window_id)
            if rec.physical_summary and rec.physical_summary not in physical_summaries:
                physical_summaries.append(rec.physical_summary)
            else:
                pass
            for src in rec.prior_sources:
                if src not in prior_sources_set:
                    prior_sources_set.append(src)
                else:
                    pass
            parsed = parse_structured_answer(
                rec.raw_answer,
                mask_count=rec.mask_count,
                predicted_pixels=rec.predicted_pixels,
            )
            sections_raw = parsed.get("sections")
            if isinstance(sections_raw, dict):
                for section_key, section_text in sections_raw.items():
                    if section_key not in merged_sections and str(section_text).strip():
                        merged_sections[str(section_key)] = str(section_text).strip()
                    else:
                        pass
            else:
                pass
            env_text = merged_sections.get("周边环境", rec.answer)
            for element in extract_exposure_elements(env_text):
                if element not in exposure_elements:
                    exposure_elements.append(element)
                else:
                    pass

        primary_answer = overlapping_records[0].answer if overlapping_records else ""
        wgs84_bbox_json: JsonValue = (
            [float(v) for v in wgs84_bbox] if wgs84_bbox is not None else None
        )
        card: dict[str, JsonValue] = {
            "hazard_id": hazard_id,
            "pixel_bbox_xyxy": [int(v) for v in pixel_xyxy],
            "wgs84_bbox": wgs84_bbox_json,
            "area_pixels": area_pixels,
            "mean_probability": round(mean_prob, 4),
            "peak_probability": round(peak_prob, 4),
            "prior_sources": list(prior_sources_set),
            "source_window_ids": list(source_window_ids),
            "evidence":[{"window_id":rec.window_id,"roi_ids":rec.evidence.get("roi_ids",[rec.roi_id]),
                         "summary":rec.physical_summary,
                         "modalities":rec.evidence.get("active_modalities",[]),
                         "citations":rec.evidence.get("detail",{}).get("prompt_meta",{}).get("citations",[])}
                        for rec in overlapping_records],
            "surrounding_elements_at_risk": list(exposure_elements),
            "five_section_summary": {k: v for k, v in merged_sections.items()},
            "primary_answer": primary_answer,
            "physical_summary": physical_summaries[0] if physical_summaries else "",
            "geographic_status": str(geo_box.get("geographic_status", "无地理信息")),
        }
        hazard_cards.append(card)

        geometry_for_feature = wgs84_geom
        if geometry_for_feature is None:
            fallback_geom = geo_box.get("wgs84_geometry")
            if isinstance(fallback_geom, dict):
                geometry_for_feature = json.loads(json.dumps(fallback_geom))
            else:
                pass
        else:
            pass
        if geometry_for_feature is not None:
            geojson_features.append(
                {
                    "type": "Feature",
                    "geometry": geometry_for_feature,
                    "properties": {
                        "hazard_id": hazard_id,
                        "area_pixels": area_pixels,
                        "mean_probability": round(mean_prob, 4),
                        "peak_probability": round(peak_prob, 4),
                        "pixel_bbox_xyxy": [int(v) for v in pixel_xyxy],
                        "wgs84_bbox": wgs84_bbox_json,
                        "surrounding_elements_at_risk": list(exposure_elements),
                        "prior_sources": list(prior_sources_set),
                        "source_window_ids": list(source_window_ids),
                        "primary_answer": primary_answer,
                    },
                }
            )
        else:
            pass

    geojson_path = output_dir / "hazards.geojson"
    cards_path = output_dir / "hazard_cards.json"
    geojson_payload: dict[str, JsonValue] = {
        "type": "FeatureCollection",
        "features": geojson_features,
    }
    geojson_path.write_text(
        json.dumps(geojson_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    cards_path.write_text(
        json.dumps(hazard_cards, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        f"地理聚合与隐患卡片导出完成: hazards={len(hazard_cards)} "
        f"geojson_features={len(geojson_features)}"
    )
    return geojson_path, cards_path, hazard_cards


def roundtrip_geojson_pixel_error(
    geojson_path: Path,
    optical_meta: OpticalImageMetadata,
) -> float:
    """将导出的 WGS84 GeoJSON 反投影回母图像素网格，计算最大外接框往返误差（像素）。"""
    if optical_meta["transform"] is None or optical_meta["crs"] is None:
        return 0.0
    else:
        payload = json.loads(geojson_path.read_text(encoding="utf-8"))
        features = payload.get("features", [])
        if not features:
            return 0.0
        else:
            inv_affine = ~Affine(*optical_meta["transform"])
            target_crs = CRS.from_wkt(optical_meta["crs"])
            src_crs = CRS.from_epsg(4326)
            max_error = 0.0
            for feature in features:
                geom = feature["geometry"]
                if src_crs == target_crs:
                    native_geom = geom
                else:
                    native_geom = transform_geom(src_crs, target_crs, geom)
                poly = shape(native_geom)
                polygons=poly.geoms if poly.geom_type=="MultiPolygon" else [poly]
                px_coords=[inv_affine*pt[:2] for part in polygons for pt in part.exterior.coords]
                reproj_xyxy = [
                    min(pt[0] for pt in px_coords),
                    min(pt[1] for pt in px_coords),
                    max(pt[0] for pt in px_coords),
                    max(pt[1] for pt in px_coords),
                ]
                orig_xyxy = [float(v) for v in feature["properties"]["pixel_bbox_xyxy"]]
                for a, b in zip(reproj_xyxy, orig_xyxy):
                    err = abs(a - b)
                    if math.isfinite(err):
                        max_error = max(max_error, err)
                    else:
                        pass
            return round(float(max_error), 4)
