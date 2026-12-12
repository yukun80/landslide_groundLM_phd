"""大尺幅遥感影像三方案公平对比命令行入口，支持地理子景裁剪、增量缓存与纯 CPU 复算。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
import rasterio
from rasterio.windows import Window
import yaml

from xiaomi_lens.large_scale.dynamic_window import DynamicWindowConfig
from xiaomi_lens.large_scale.geo_aggregator import GeoAggregationConfig
from xiaomi_lens.large_scale.pipeline import (
    LargeScalePipelineConfig,
    LargeScaleScene,
    OpticalScreeningConfig,
    StrategyName,
    create_interpreter_from_backend,
    run_three_strategy_comparison,
)
from xiaomi_lens.large_scale.prior_screening import ScreeningConfig
from xiaomi_lens.model.base_interpreter import BaseLandslideInterpreter, JsonValue
from xiaomi_lens.rag.case_store import CaseStore
from xiaomi_lens.rag.retriever import BimodalRetriever
from xiaomi_lens.rag.rule_store import RuleStore
from xiaomi_lens.train.data.domain import ROOT

logger = logging.getLogger(__name__)


class InterpreterYamlConfig(BaseModel):
    backend: str = "xiaomi_lens"
    checkpoint: str | None = "outputs/full-merged-finetune-prefetch1/best.pt"
    rgb_only: bool = False
    max_new_tokens: int = 240
    max_seq_len: int = 4096


class RagYamlConfig(BaseModel):
    enabled: bool = False
    use_phys_summary: bool = True
    use_rule_rag: bool = True
    use_case_rag: bool = True
    structured_output: bool = True
    rules_path: str = "datasets/formal_benchmark_v2/rag/rules.json"
    cases_path: str = "datasets/formal_benchmark_v2/rag/cases.json"
    top_k_rules: int = 3
    top_k_cases: int = 2
    weight_phys: float = 0.55
    weight_vis: float = 0.45


class PipelineYamlConfig(BaseModel):
    brute_force_tile_pixels: int = 512
    brute_force_overlap_pixels: int = 128
    min_gt_component_pixels: int = 16
    target_recall_overlap_threshold: float = 0.15
    hidden_optical_contrast_threshold: float = 32.0


class ScreeningYamlConfig(BaseModel):
    block_size_pixels: int = 128
    score_threshold: float = 0.36
    high_confidence_block_threshold: float = 0.48
    min_component_blocks: int = 2
    morph_close_iterations: int = 1
    min_valid_coverage_ratio: float = 0.35


class OpticalScreeningYamlConfig(BaseModel):
    preview_max_pixels: int = 1024
    score_threshold: float = 0.58
    min_component_pixels: int = 12
    morph_close_iterations: int = 1


class DynamicWindowYamlConfig(BaseModel):
    min_window_edge_pixels: int = 512
    max_single_window_edge_pixels: int = 1024
    context_margin_ratio: float = 0.35
    min_context_margin_pixels: int = 96
    downslope_extra_margin_pixels: int = 64
    sub_window_edge_pixels: int = 512
    sub_window_overlap_pixels: int = 128


class AggregationYamlConfig(BaseModel):
    fusion_mode: Literal["gaussian_weighted", "max"] = "gaussian_weighted"
    probability_threshold: float = 0.5
    gaussian_sigma_ratio: float = 0.35
    min_hazard_area_pixels: int = 32


class SceneEntryYamlConfig(BaseModel):
    gvlm_dir: str | None = None
    optical_path: str | None = None
    dem_path: str | None = None
    insar_path: str | None = None
    coherence_path: str | None = None
    sar_pre_path: str | None = None
    sar_post_path: str | None = None
    label_path: str | None = None
    hidden_label_path: str | None = None
    description: str = ""


class LargeScaleEvalYamlConfig(BaseModel):
    output_dir: str = "outputs/large_scale_comparison"
    default_scene: str = "Enshi_China"
    interpreter: InterpreterYamlConfig = Field(default_factory=InterpreterYamlConfig)
    rag: RagYamlConfig = Field(default_factory=RagYamlConfig)
    pipeline: PipelineYamlConfig = Field(default_factory=PipelineYamlConfig)
    screening: ScreeningYamlConfig = Field(default_factory=ScreeningYamlConfig)
    optical_screening: OpticalScreeningYamlConfig = Field(
        default_factory=OpticalScreeningYamlConfig
    )
    dynamic_window: DynamicWindowYamlConfig = Field(default_factory=DynamicWindowYamlConfig)
    aggregation: AggregationYamlConfig = Field(default_factory=AggregationYamlConfig)
    scenes: dict[str, SceneEntryYamlConfig] = Field(default_factory=dict)


def resolve_repo_path(path_text: str | None) -> Path | None:
    """将配置中的相对路径解析为仓库绝对路径。"""
    if path_text is None:
        return None
    else:
        candidate = Path(path_text)
        return candidate if candidate.is_absolute() else (ROOT / candidate)


def build_scene_from_entry(scene_id: str, entry: SceneEntryYamlConfig) -> LargeScaleScene:
    """将 YAML 场景配置项转换为 LargeScaleScene 对象。"""
    if entry.gvlm_dir is not None:
        gvlm_root = resolve_repo_path(entry.gvlm_dir)
        assert gvlm_root is not None
        scene = LargeScaleScene.from_gvlm_scene_dir(gvlm_root)
        scene.scene_id = scene_id
        if entry.dem_path is not None:
            scene.dem_path = resolve_repo_path(entry.dem_path)
        else:
            pass
        if entry.insar_path is not None:
            scene.insar_path = resolve_repo_path(entry.insar_path)
        else:
            pass
        return scene
    else:
        optical_path = resolve_repo_path(entry.optical_path)
        if optical_path is None:
            raise ValueError(f"场景 {scene_id} 缺少 gvlm_dir 或 optical_path 配置")
        else:
            pass
        return LargeScaleScene(
            scene_id=scene_id,
            optical_path=optical_path,
            dem_path=resolve_repo_path(entry.dem_path),
            insar_path=resolve_repo_path(entry.insar_path),
            coherence_path=resolve_repo_path(entry.coherence_path),
            sar_pre_path=resolve_repo_path(entry.sar_pre_path),
            sar_post_path=resolve_repo_path(entry.sar_post_path),
            label_path=resolve_repo_path(entry.label_path),
            hidden_label_path=resolve_repo_path(entry.hidden_label_path),
            description=entry.description,
        )


def crop_geotiff_to_window(
    source_path: Path,
    crop_xywh: list[int],
    destination_path: Path,
    fallback_crs_wkt: str | None = None,
) -> Path:
    """按像元窗口裁剪同网格 GeoTIFF 并严格更新仿射变换矩阵。"""
    x0, y0, width, height = crop_xywh
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(source_path) as src:
        win = Window(x0, y0, width, height)
        data = src.read(window=win)
        profile = src.profile.copy()
        new_transform = src.window_transform(win)
        profile.update(
            width=width,
            height=height,
            transform=new_transform,
            compress="deflate",
        )
        if profile.get("crs") is None and fallback_crs_wkt is not None:
            profile["crs"] = fallback_crs_wkt
        else:
            pass
        with rasterio.open(destination_path, "w", **profile) as dst:
            dst.write(data)
            dst.colorinterp = src.colorinterp
    return destination_path


def prepare_cropped_scene(
    scene: LargeScaleScene,
    crop_xywh: list[int],
    crop_cache_dir: Path,
) -> LargeScaleScene:
    """生成带完整地理坐标的子景 GeoTIFF，供显存安全冒烟对比与复算使用。"""
    x0, y0, width, height = crop_xywh
    tag = f"{scene.scene_id}_crop_{x0}_{y0}_{width}_{height}"
    target_dir = crop_cache_dir / tag
    target_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(scene.optical_path) as opt_ds:
        opt_crs_wkt = opt_ds.crs.to_wkt() if opt_ds.crs is not None else None
        opt_width = int(opt_ds.width)
        opt_height = int(opt_ds.height)
    assert 0 <= x0 < x0 + width <= opt_width, f"裁剪 x 范围越界: {crop_xywh} vs {opt_width}"
    assert 0 <= y0 < y0 + height <= opt_height, f"裁剪 y 范围越界: {crop_xywh} vs {opt_height}"

    cropped_optical = crop_geotiff_to_window(
        scene.optical_path, crop_xywh, target_dir / "optical.tif"
    )
    cropped_label = (
        crop_geotiff_to_window(
            scene.label_path, crop_xywh, target_dir / "label.tif", fallback_crs_wkt=opt_crs_wkt
        )
        if scene.label_path is not None
        else None
    )
    cropped_dem: Path | None = None
    if scene.dem_path is not None:
        with rasterio.open(scene.dem_path) as d_ds:
            if d_ds.width == opt_width and d_ds.height == opt_height:
                cropped_dem = crop_geotiff_to_window(
                    scene.dem_path, crop_xywh, target_dir / "dem.tif"
                )
            else:
                cropped_dem = scene.dem_path
    else:
        pass
    cropped_insar: Path | None = None
    if scene.insar_path is not None:
        with rasterio.open(scene.insar_path) as i_ds:
            if i_ds.width == opt_width and i_ds.height == opt_height:
                cropped_insar = crop_geotiff_to_window(
                    scene.insar_path, crop_xywh, target_dir / "insar.tif"
                )
            else:
                cropped_insar = scene.insar_path
    else:
        pass

    return LargeScaleScene(
        scene_id=tag,
        optical_path=cropped_optical,
        dem_path=cropped_dem,
        insar_path=cropped_insar,
        coherence_path=scene.coherence_path,
        # 低分辨率地理配准 SAR 栅格天然通过地理范围窗口对齐，无需重裁剪破坏原始像元统计。
        sar_pre_path=scene.sar_pre_path,
        sar_post_path=scene.sar_post_path,
        label_path=cropped_label,
        hidden_label_path=None,
        description=f"{scene.description} | 地理裁剪子景 xywh={crop_xywh}",
    )


def format_comparison_markdown(comparison: dict[str, JsonValue]) -> str:
    """将 comparison_metrics.json 格式化为简明 Markdown 三方案对比表。"""
    strategies_raw = comparison.get("strategies", {})
    assert isinstance(strategies_raw, dict)
    lines = [
        f"# 大尺幅三方案公平对比：{comparison['scene_id']}",
        "",
        f"- 影像尺寸：`{comparison['image_width_pixels']} x {comparison['image_height_pixels']}` | 坐标系：`{comparison['crs_name']}`",
        f"- 解释器底座：`{comparison['model_name']}` | DEM：`{comparison['dem_present']}` | InSAR：`{comparison['insar_present']}` | 双时相 SAR：`{comparison['bitemporal_sar_present']}`",
        "",
        "| 策略 | 先验模式 | 执行窗口 / 暴力总数 | 跳过比例 | 总耗时 (s) | 有效 FPS (tiles/s) | 整体 mIoU | 整体 F1 | 目标召回率 | 隐蔽滑坡召回率 | GeoJSON 误差 (px) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in strategies_raw.items():
        assert isinstance(item, dict)
        lines.append(
            f"| `{name}` | `{item.get('prior_mode')}` | "
            f"{item.get('windows_executed')} / {item.get('brute_force_windows_total')} | "
            f"{item.get('skipped_tile_ratio')} | {item.get('total_seconds')} | "
            f"{item.get('effective_fps')} | {item.get('overall_mIoU')} | "
            f"{item.get('overall_F1')} | {item.get('target_recall')} | "
            f"{item.get('hidden_landslide_recall')} | {item.get('geojson_roundtrip_error_pixels')} |"
        )
    return "\n".join(lines) + "\n"


def build_retriever_from_config(rag_cfg: RagYamlConfig) -> BimodalRetriever | None:
    """按配置按需构建双模态检索器。"""
    if not rag_cfg.enabled:
        return None
    else:
        rule_store: RuleStore | None = None
        case_store: CaseStore | None = None
        if rag_cfg.use_rule_rag:
            rules_path = resolve_repo_path(rag_cfg.rules_path)
            assert rules_path is not None and rules_path.exists(), f"未找到规则库: {rules_path}"
            rule_store = RuleStore.from_json(rules_path)
        else:
            pass
        if rag_cfg.use_case_rag:
            cases_path = resolve_repo_path(rag_cfg.cases_path)
            assert cases_path is not None and cases_path.exists(), f"未找到案例库: {cases_path}"
            case_store = CaseStore.from_json(cases_path)
        else:
            pass
        return BimodalRetriever(
            rule_store=rule_store,
            case_store=case_store,
            weight_phys=rag_cfg.weight_phys,
            weight_vis=rag_cfg.weight_vis,
            repo_root=ROOT,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行大尺幅遥感影像三方案公平对比实验")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/large_scale_eval.yaml",
        help="对比实验 YAML 配置文件路径",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="配置中的场景名（默认读取 default_scene）",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="覆盖配置中的解释器后端（xiaomi_lens 或 qwen35_sam2）",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="覆盖配置中的模型权重路径",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="brute_force_sliding_window,optical_coarse_to_fine,physical_prior_coarse_to_fine",
        help="逗号分隔的对比策略列表",
    )
    parser.add_argument(
        "--crop-xywh",
        type=int,
        nargs=4,
        default=None,
        metavar=("X", "Y", "W", "H"),
        help="可选地理裁剪子景像素窗口 [x, y, w, h]，严格保留地理坐标",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="覆盖输出目录",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="纯 CPU 从已有 roi_logs.jsonl 与概率图缓存重算融合与对比指标",
    )
    parser.add_argument(
        "--enable-rag",
        action="store_true",
        help="强制启用双模态 RAG 上下文注入",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    raw_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg = LargeScaleEvalYamlConfig.model_validate(raw_yaml)

    scene_name = args.scene if args.scene is not None else cfg.default_scene
    if scene_name not in cfg.scenes:
        raise ValueError(f"配置中未找到场景 {scene_name!r}，可选: {sorted(cfg.scenes.keys())}")
    else:
        pass
    scene = build_scene_from_entry(scene_name, cfg.scenes[scene_name])
    output_dir = (
        args.output.resolve()
        if args.output is not None
        else resolve_repo_path(cfg.output_dir)
    )
    assert output_dir is not None
    if args.crop_xywh is not None:
        scene = prepare_cropped_scene(scene, list(args.crop_xywh), output_dir / "_cropped_scenes")
    else:
        pass

    if args.enable_rag:
        cfg.rag.enabled = True
    else:
        pass

    pipeline_cfg = LargeScalePipelineConfig(
        brute_force_tile_pixels=cfg.pipeline.brute_force_tile_pixels,
        brute_force_overlap_pixels=cfg.pipeline.brute_force_overlap_pixels,
        screening=ScreeningConfig(
            block_size_pixels=cfg.screening.block_size_pixels,
            score_threshold=cfg.screening.score_threshold,
            high_confidence_block_threshold=cfg.screening.high_confidence_block_threshold,
            min_component_blocks=cfg.screening.min_component_blocks,
            morph_close_iterations=cfg.screening.morph_close_iterations,
            min_valid_coverage_ratio=cfg.screening.min_valid_coverage_ratio,
        ),
        optical_screening=OpticalScreeningConfig(
            preview_max_pixels=cfg.optical_screening.preview_max_pixels,
            score_threshold=cfg.optical_screening.score_threshold,
            min_component_pixels=cfg.optical_screening.min_component_pixels,
            morph_close_iterations=cfg.optical_screening.morph_close_iterations,
        ),
        dynamic_window=DynamicWindowConfig(
            min_window_edge_pixels=cfg.dynamic_window.min_window_edge_pixels,
            max_single_window_edge_pixels=cfg.dynamic_window.max_single_window_edge_pixels,
            context_margin_ratio=cfg.dynamic_window.context_margin_ratio,
            min_context_margin_pixels=cfg.dynamic_window.min_context_margin_pixels,
            downslope_extra_margin_pixels=cfg.dynamic_window.downslope_extra_margin_pixels,
            sub_window_edge_pixels=cfg.dynamic_window.sub_window_edge_pixels,
            sub_window_overlap_pixels=cfg.dynamic_window.sub_window_overlap_pixels,
            use_phys_summary=cfg.rag.use_phys_summary,
            use_rule_rag=cfg.rag.enabled and cfg.rag.use_rule_rag,
            use_case_rag=cfg.rag.enabled and cfg.rag.use_case_rag,
            top_k_rules=cfg.rag.top_k_rules,
            top_k_cases=cfg.rag.top_k_cases,
            structured_output=cfg.rag.structured_output,
        ),
        aggregation=GeoAggregationConfig(
            fusion_mode=cfg.aggregation.fusion_mode,
            probability_threshold=cfg.aggregation.probability_threshold,
            gaussian_sigma_ratio=cfg.aggregation.gaussian_sigma_ratio,
            min_hazard_area_pixels=cfg.aggregation.min_hazard_area_pixels,
        ),
        min_gt_component_pixels=cfg.pipeline.min_gt_component_pixels,
        target_recall_overlap_threshold=cfg.pipeline.target_recall_overlap_threshold,
        hidden_optical_contrast_threshold=cfg.pipeline.hidden_optical_contrast_threshold,
    )

    valid_strategies: set[str] = {
        "brute_force_sliding_window",
        "optical_coarse_to_fine",
        "physical_prior_coarse_to_fine",
    }
    strategies: list[StrategyName] = []
    for raw_name in args.strategies.split(","):
        cleaned = raw_name.strip()
        if not cleaned:
            continue
        elif cleaned not in valid_strategies:
            raise ValueError(f"不支持的策略: {cleaned!r}")
        else:
            strategies.append(cleaned)  # type: ignore[arg-type]

    backend_name = args.backend if args.backend is not None else cfg.interpreter.backend
    checkpoint_path = resolve_repo_path(
        args.checkpoint if args.checkpoint is not None else cfg.interpreter.checkpoint
    )
    interpreter: BaseLandslideInterpreter | None = None
    if not args.eval_only:
        interpreter = create_interpreter_from_backend(
            backend=backend_name,
            checkpoint=checkpoint_path,
            max_new_tokens=cfg.interpreter.max_new_tokens,
            max_seq_len=cfg.interpreter.max_seq_len,
            rgb_only=cfg.interpreter.rgb_only,
        )
    else:
        pass
    retriever = build_retriever_from_config(cfg.rag)

    comparison = run_three_strategy_comparison(
        scene=scene,
        interpreter=interpreter,
        output_dir=output_dir,
        strategies=strategies,
        config=pipeline_cfg,
        retriever=retriever,
        eval_only=args.eval_only,
    )
    summary_md = format_comparison_markdown(comparison)
    summary_path = output_dir / scene.scene_id / "comparison_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print(summary_md)
    print(f"完整对比指标已保存至: {output_dir / scene.scene_id / 'comparison_metrics.json'}")


if __name__ == "__main__":
    main()
