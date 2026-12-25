"""创新点三大尺幅由粗到精管线纯 CPU 回归与验收测试脚本。"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
import tempfile

from affine import Affine
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp

from xiaomi_lens.large_scale.dynamic_window import DynamicWindowConfig, expand_roi_window
from xiaomi_lens.large_scale.geo_aggregator import (
    GeoAggregationConfig,
    GeoGridAggregator,
    roundtrip_geojson_pixel_error,
)
from xiaomi_lens.large_scale.pipeline import (
    LargeScalePipelineConfig,
    LargeScaleScene,
    OpticalScreeningConfig,
    assert_no_edge_metrics,
    run_three_strategy_comparison,
)
from xiaomi_lens.large_scale.prior_screening import (
    PriorRegionOfInterest,
    ScreeningConfig,
    inspect_optical_metadata,
    screen_physical_priors,
)
from xiaomi_lens.model.base_interpreter import (
    BaseLandslideInterpreter,
    ImageInput,
    InterpreterPrediction,
    RagContextInput,
    load_rgb_array,
    load_single_channel_array,
)
from xiaomi_lens.train.data.domain import ROOT

logger = logging.getLogger(__name__)

FORBIDDEN_TOP_LEVEL_IMPORTS: set[str] = {
    "torch",
    "transformers",
    "peft",
    "modeling_xiaomi_lens",
    "qwen35_sam2_interpreter",
    "xiaomi_lens_interpreter",
}


class SyntheticMultiSourceInterpreter(BaseLandslideInterpreter):
    """纯 CPU 合成多源验证解译器，仅用于单元测试验证管线契约，绝不用于正式科研指标。"""

    def __init__(self) -> None:
        self.model_name = "cpu_synthetic_oracle_for_unit_test"

    def predict(
        self,
        rgb: ImageInput,
        dem: ImageInput | None = None,
        insar: ImageInput | None = None,
        rag_context: RagContextInput = None,
        prompt: str = "",
    ) -> InterpreterPrediction:
        rgb_arr = load_rgb_array(rgb).astype(np.float32)
        dem_arr = load_single_channel_array(dem)
        insar_arr = load_single_channel_array(insar)
        height, width = rgb_arr.shape[:2]

        # 常规裸土滑坡特征（RGB 高反差）与隐蔽滑坡特征（DEM 陡坡 + InSAR 连片形变）
        bare_soil_cue = (rgb_arr[:, :, 0] > 175.0) & (rgb_arr[:, :, 1] > 125.0) & (rgb_arr[:, :, 2] < 140.0)
        phys_cue = np.zeros((height, width), dtype=np.bool_)
        if dem_arr is not None and insar_arr is not None:
            grad_y, grad_x = np.gradient(dem_arr)
            slope_proxy = np.hypot(grad_x, grad_y)
            phys_cue = (slope_proxy > 0.35) & (np.abs(insar_arr) > 15.0)
        else:
            pass

        pred_mask = (bare_soil_cue | phys_cue).astype(np.bool_)
        prob_map = np.where(pred_mask, 0.92, 0.04).astype(np.float32)

        # 周边承灾体检测：道路（浅灰条带）与房屋（蓝灰矩形块）位于滑体坡脚外围
        has_road = bool(
            (
                (np.abs(rgb_arr[:, :, 0] - 200.0) < 12.0)
                & (np.abs(rgb_arr[:, :, 1] - 200.0) < 12.0)
                & (np.abs(rgb_arr[:, :, 2] - 200.0) < 12.0)
            ).sum()
            >= 40
        )
        has_house = bool(
            (
                (rgb_arr[:, :, 2] > 195.0)
                & (rgb_arr[:, :, 0] < 90.0)
                & (rgb_arr[:, :, 1] < 110.0)
            ).sum()
            >= 40
        )
        env_items: list[str] = []
        if has_road:
            env_items.append("坡脚邻近一条清晰可见的道路")
        else:
            pass
        if has_house:
            env_items.append("道路旁分布若干房屋建筑")
        else:
            pass
        env_text = "，".join(env_items) + "。" if env_items else "周边未见明显人工设施或无法辨认。"

        if pred_mask.any():
            status_text = "可判断：检测到滑坡"
            loc_text = "<bbox>[200, 200, 800, 800]</bbox><|mask|>"
            mask_count = 1
        else:
            status_text = "可判断：未检测到滑坡"
            loc_text = "无"
            mask_count = 0

        raw_answer = (
            f"[形态部位] 视窗内{'识别出连续块状滑坡体' if pred_mask.any() else '未见滑坡形态'}。\n"
            f"[周边环境] {env_text}\n"
            f"[证据依据] 结合光学色调与 DEM/InSAR 地形形变综合研判（prompt_len={len(prompt)}, has_rag={rag_context is not None}）。\n"
            f"[判断状态] {status_text}\n"
            f"[定位区域] {loc_text}"
        )
        return InterpreterPrediction(
            mask=pred_mask,
            prob_map=prob_map,
            answer=raw_answer.replace(loc_text, "").strip() if mask_count else raw_answer,
            raw_answer=raw_answer,
            mask_count=mask_count,
            prompt_tokens=64,
            generated_tokens=48,
            seconds=0.05,
            model_name=self.model_name,
            extra={"synthetic_unit_test": True},
        )


def build_synthetic_multisource_scene(root_dir: Path) -> LargeScaleScene:
    """构造含平坦区、常规滑坡+周边承灾体、低光学对比度隐蔽滑坡与无效边界的多源合成 GeoTIFF。"""
    root_dir.mkdir(parents=True, exist_ok=True)
    width = 2048
    height = 2048
    crs = CRS.from_epsg(32648)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 3400000.0)
    rng = np.random.default_rng(20261209)

    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(48 + rng.integers(-4, 5, size=(height, width)), 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(86 + rng.integers(-4, 5, size=(height, width)), 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(52 + rng.integers(-4, 5, size=(height, width)), 0, 255).astype(np.uint8)
    alpha = np.full((height, width), 255, dtype=np.uint8)
    # 左侧 128 列设为透明无效边缘区，验证 fused_mask.tif 的 255 无效编码。
    alpha[:, :128] = 0

    dem = (500.0 + rng.normal(0.0, 0.3, size=(height, width))).astype(np.float32)
    insar = rng.normal(0.0, 0.8, size=(height, width)).astype(np.float32)
    label = np.zeros((height, width), dtype=np.uint8)
    hidden_label = np.zeros((height, width), dtype=np.uint8)

    # 目标 1：常规滑坡（光学高反差裸土 + 东倾陡坡 + InSAR 形变 + 坡脚外围道路/房屋承灾体）
    reg_y0, reg_y1, reg_x0, reg_x1 = 520, 640, 540, 680
    rgb[reg_y0:reg_y1, reg_x0:reg_x1, 0] = 212
    rgb[reg_y0:reg_y1, reg_x0:reg_x1, 1] = 162
    rgb[reg_y0:reg_y1, reg_x0:reg_x1, 2] = 112
    slope_ramp_x = np.linspace(110.0, 0.0, num=220, dtype=np.float32)
    dem[reg_y0 - 20 : reg_y1 + 20, reg_x0 - 20 : reg_x0 + 200] += slope_ramp_x[None, :]
    insar[reg_y0:reg_y1, reg_x0:reg_x1] += 24.0
    label[reg_y0:reg_y1, reg_x0:reg_x1] = 255

    # 坡脚东侧外围承灾体（位于 core_window 东侧外部约 80 像素处，验证下坡动态外扩保留承灾体）
    road_x0, road_x1 = 790, 804
    rgb[490:670, road_x0:road_x1, :] = 200
    rgb[550:585, 815:850, 0] = 45
    rgb[550:585, 815:850, 1] = 65
    rgb[550:585, 815:850, 2] = 225

    # 目标 2：隐蔽滑坡（光学与周边森林几乎一致，仅 DEM 陡坡与 InSAR 形变显著）
    hid_y0, hid_y1, hid_x0, hid_x1 = 1440, 1560, 1460, 1600
    rgb[hid_y0:hid_y1, hid_x0:hid_x1, 0] = 50
    rgb[hid_y0:hid_y1, hid_x0:hid_x1, 1] = 88
    rgb[hid_y0:hid_y1, hid_x0:hid_x1, 2] = 54
    hid_ramp_y = np.linspace(125.0, 0.0, num=160, dtype=np.float32)
    dem[hid_y0 - 20 : hid_y0 + 140, hid_x0 - 20 : hid_x1 + 20] += hid_ramp_y[:, None]
    insar[hid_y0:hid_y1, hid_x0:hid_x1] += 30.0
    label[hid_y0:hid_y1, hid_x0:hid_x1] = 255
    hidden_label[hid_y0:hid_y1, hid_x0:hid_x1] = 255

    dem[:, :128] = -9999.0
    insar[:, :128] = -9999.0

    opt_path = root_dir / "synthetic_optical.tif"
    with rasterio.open(
        opt_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint8",
        crs=crs,
        transform=transform,
        compress="deflate",
    ) as dst:
        dst.write(rgb[:, :, 0], 1)
        dst.write(rgb[:, :, 1], 2)
        dst.write(rgb[:, :, 2], 3)
        dst.write(alpha, 4)
        dst.colorinterp = (
            ColorInterp.red,
            ColorInterp.green,
            ColorInterp.blue,
            ColorInterp.alpha,
        )

    def write_single(path: Path, array: np.ndarray, dtype: str, nodata: float | None) -> None:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            compress="deflate",
        ) as dst:
            dst.write(array, 1)

    dem_path = root_dir / "synthetic_dem.tif"
    insar_path = root_dir / "synthetic_insar.tif"
    label_path = root_dir / "synthetic_label.tif"
    hidden_path = root_dir / "synthetic_hidden_label.tif"
    write_single(dem_path, dem, "float32", -9999.0)
    write_single(insar_path, insar, "float32", -9999.0)
    with rasterio.open(dem_path,"r+") as src:
        src.update_tags(unit="m")
    with rasterio.open(insar_path,"r+") as src:
        src.update_tags(unit="mm/yr",scale="1",direction="toward")
    write_single(label_path, label, "uint8", None)
    write_single(hidden_path, hidden_label, "uint8", None)

    return LargeScaleScene(
        scene_id="synthetic_multisource_2048",
        optical_path=opt_path,
        dem_path=dem_path,
        insar_path=insar_path,
        label_path=label_path,
        hidden_label_path=hidden_path,
        description="纯 CPU 多源合成大景（含平坦区、常规滑坡+坡脚承灾体、低对比度隐蔽滑坡与无效边缘）",
    )


def test_zero_torch_and_model_coupling_ast() -> None:
    """断言 src/xiaomi_lens/large_scale 零顶层 torch/模型张量耦合。"""
    pkg_dir = ROOT / "src/xiaomi_lens/large_scale"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 5, f"large_scale 模块文件不完整: {py_files}"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                        f"{py_file.name} 违规导入 {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                parts = set(module_name.split("."))
                hit = parts & FORBIDDEN_TOP_LEVEL_IMPORTS
                assert not hit, f"{py_file.name} 违规从 {module_name} 导入 {hit}"
            else:
                pass
    print("[PASS] 1/4 零 torch 与特定模型张量耦合 AST 断言通过")


def test_synthetic_multisource_three_strategy_comparison() -> None:
    """验证物理粗筛检出隐蔽目标而纯光学漏检、承灾体保留、地理往返 < 1px 及无边缘指标红线。"""
    with tempfile.TemporaryDirectory(prefix="check_large_scale_") as temp_root:
        temp_path = Path(temp_root)
        scene = build_synthetic_multisource_scene(temp_path / "scene")
        interpreter = SyntheticMultiSourceInterpreter()
        config = LargeScalePipelineConfig(
            screening=ScreeningConfig(
                block_size_pixels=128,
                score_threshold=0.35,
                high_confidence_block_threshold=0.45,
                min_component_blocks=1,
            ),
            optical_screening=OpticalScreeningConfig(
                preview_max_pixels=512,
                score_threshold=0.55,
                min_component_pixels=8,
            ),
            dynamic_window=DynamicWindowConfig(
                min_window_edge_pixels=512,
                max_single_window_edge_pixels=1024,
                context_margin_ratio=0.35,
                min_context_margin_pixels=96,
                downslope_extra_margin_pixels=80,
                task="T5",
            ),
        )
        out_dir = temp_path / "out"
        comparison = run_three_strategy_comparison(
            scene=scene,
            interpreter=interpreter,
            output_dir=out_dir,
            config=config,
        )
        assert_no_edge_metrics(comparison)
        try:
            assert_no_edge_metrics({"boundary_f1": 0.5})
            raise RuntimeError("边缘指标守卫未能拦截 boundary_f1")
        except AssertionError:
            pass

        strategies = comparison["strategies"]
        assert isinstance(strategies, dict)
        bf = strategies["brute_force_sliding_window"]
        opt = strategies["optical_coarse_to_fine"]
        phys = strategies["physical_prior_coarse_to_fine"]
        assert isinstance(bf, dict) and isinstance(opt, dict) and isinstance(phys, dict)

        # 验收 1：物理先验粗筛检出隐蔽滑坡而纯光学粗筛漏检，且跳过大面积平坦区
        assert phys["prior_mode"] == "dem_insar", f"意外 prior_mode: {phys['prior_mode']}"
        assert phys["hidden_landslide_recall"] == 1.0, f"物理粗筛未召回隐蔽滑坡: {phys}"
        assert opt["hidden_landslide_recall"] == 0.0, f"纯光学粗筛不应召回零对比度隐蔽目标: {opt}"
        assert float(phys["skipped_tile_ratio"]) > 0.5, f"未有效跳过平坦区: {phys}"
        assert float(phys["overall_mIoU"]) > 0.75, f"物理粗筛整体 mIoU 偏低: {phys}"
        assert float(phys["overall_F1"]) > 0.85, f"物理粗筛整体 F1 偏低: {phys}"

        # 验收 2：动态视窗保留坡脚周边道路与房屋承灾体
        phys_dir = out_dir / scene.scene_id / "physical_prior_coarse_to_fine"
        cards = json.loads((phys_dir / "hazard_cards.json").read_text(encoding="utf-8"))
        assert len(cards) == 2, f"应聚合出 2 处独立滑坡卡片，实际 {len(cards)}"
        all_exposure = {
            elem for card in cards for elem in card.get("surrounding_elements_at_risk", [])
        }
        assert "道路" in all_exposure and "房屋" in all_exposure, (
            f"动态视窗未能保留坡脚道路/房屋承灾体: {all_exposure}"
        )
        roi_plans = json.loads((phys_dir / "roi_plans.json").read_text(encoding="utf-8"))
        optical_plans=json.loads((phys_dir.parent/"optical_coarse_to_fine"/"roi_plans.json").read_text())
        assert {tuple(p["core_window_xywh"]) for p in optical_plans}<={tuple(p["core_window_xywh"]) for p in roi_plans}
        assert any("InSAR" in p["prior_sources"] for p in roi_plans)
        reg_plan = min(roi_plans, key=lambda p: p["core_window_xywh"][0])
        core_x, _, core_w, _ = reg_plan["core_window_xywh"]
        exp_x, _, exp_w, _ = reg_plan["expanded_window_xywh"]
        assert exp_x + exp_w >= 850, (
            f"下坡外扩窗口未覆盖东侧承灾体带: expanded={reg_plan['expanded_window_xywh']}"
        )
        assert (exp_x + exp_w - (core_x + core_w)) >= (core_x - exp_x), (
            f"下坡方向缓冲未大于或等于上坡方向: core={reg_plan['core_window_xywh']} exp={reg_plan['expanded_window_xywh']}"
        )

        # 验收 3：fused_mask.tif 与 hazards.geojson 地理坐标继承与往返误差 < 1 像素
        fused_path = phys_dir / "fused_mask.tif"
        optical_meta = inspect_optical_metadata(scene.optical_path)
        with rasterio.open(fused_path) as dst:
            assert dst.dtypes == ("uint8",)
            assert dst.crs == CRS.from_wkt(str(optical_meta["crs"]))
            assert np.allclose(list(dst.transform)[:6], optical_meta["transform"], atol=1e-9)
            fused_arr = dst.read(1)
            unique_vals = set(np.unique(fused_arr).tolist())
            assert unique_vals <= {0, 1, 255}, f"fused_mask 含非法类别码: {unique_vals}"
            assert bool((fused_arr[:, :128] == 255).all()), "无效边界未正确编码为 255"
        roundtrip_err = roundtrip_geojson_pixel_error(phys_dir / "hazards.geojson", optical_meta)
        assert roundtrip_err < 1.0, f"GeoJSON 地理往返误差超限: {roundtrip_err} px"

        # 验收 4：eval_only 纯 CPU 缓存复算结果逐项一致
        replay = run_three_strategy_comparison(
            scene=scene,
            interpreter=None,
            output_dir=out_dir,
            config=config,
            eval_only=True,
        )
        replay_phys = replay["strategies"]["physical_prior_coarse_to_fine"]
        assert isinstance(replay_phys, dict)
        assert replay_phys["overall_mIoU"] == phys["overall_mIoU"]
        assert replay_phys["overall_F1"] == phys["overall_F1"]
        assert replay_phys["hidden_landslide_recall"] == phys["hidden_landslide_recall"]

    print(
        "[PASS] 2/4 多源合成 GeoTIFF 三方案对比通过 "
        f"(phys_hidden_recall=1.0 vs opt_hidden_recall=0.0, "
        f"skipped_ratio={phys['skipped_tile_ratio']}, roundtrip_err={roundtrip_err}px)"
    )


def test_oversized_roi_subdivision_and_fusion_modes() -> None:
    """验证超大 ROI 重叠子视窗拆分及高斯加权/最大值融合消除接缝。"""
    optical_meta = {
        "width": 2048,
        "height": 2048,
        "tif": True,
        "crs": None,
        "crs_name": None,
        "transform": None,
        "units": None,
        "rgb_indexes": [1, 2, 3],
    }
    huge_roi = PriorRegionOfInterest(
        roi_id="roi_huge",
        core_window_xywh=[256, 256, 900, 900],
        prior_score=0.88,
        prior_sources=["dem_slope_relief", "insar_relative_deviation"],
        wgs84_bbox=None,
        prior_mode="dem_insar",
        block_count=49,
    )
    plan = expand_roi_window(
        huge_roi,
        optical_meta,  # type: ignore[arg-type]
        DynamicWindowConfig(max_single_window_edge_pixels=1024, sub_window_edge_pixels=512, sub_window_overlap_pixels=128),
    )
    assert len(plan.sub_windows_xywh) >= 4, f"超大 ROI 未拆分为重叠子视窗: {plan.sub_windows_xywh}"

    valid = np.ones((2048, 2048), dtype=np.bool_)
    gauss_agg = GeoGridAggregator(
        optical_meta,  # type: ignore[arg-type]
        valid,
        GeoAggregationConfig(fusion_mode="gaussian_weighted", probability_threshold=0.5),
    )
    max_agg = GeoGridAggregator(
        optical_meta,  # type: ignore[arg-type]
        valid,
        GeoAggregationConfig(fusion_mode="max", probability_threshold=0.5),
    )
    win_a = [100, 100, 512, 512]
    win_b = [484, 100, 512, 512]
    prob_a = np.full((512, 512), 0.8, dtype=np.float32)
    prob_b = np.full((512, 512), 0.2, dtype=np.float32)
    gauss_agg.add_window_prediction(win_a, prob_a)
    gauss_agg.add_window_prediction(win_b, prob_b)
    max_agg.add_window_prediction(win_a, prob_a)
    max_agg.add_window_prediction(win_b, prob_b)
    g_prob, _ = gauss_agg.finalize()
    m_prob, _ = max_agg.finalize()
    # 重叠区靠近 win_a 中心处高斯加权概率应高于靠近 win_b 中心处，平滑过渡无突变阶跃
    assert float(g_prob[350, 495]) > float(g_prob[350, 600])
    assert abs(float(m_prob[350, 540]) - 0.8) < 1e-4
    print("[PASS] 3/4 超大 ROI 子视窗拆分与高斯/最大值融合验证通过")


def test_gvlm_missing_dem_bitemporal_sar_proxy() -> None:
    """验证真实 GVLM_1.1_8bit 缺失高程场景下的多分辨率双时相 SAR 代理粗筛。"""
    gvlm_scene_dir = ROOT / "datasets/GVLM_1.1_8bit/Enshi_China"
    assert gvlm_scene_dir.exists(), f"未找到本地 GVLM 场景目录: {gvlm_scene_dir}"
    scene = LargeScaleScene.from_gvlm_scene_dir(gvlm_scene_dir)
    assert scene.dem_path is None and scene.insar_path is None
    assert scene.sar_pre_path is not None and scene.sar_post_path is not None
    result = screen_physical_priors(
        optical_path=scene.optical_path,
        dem_path=scene.dem_path,
        insar_path=scene.insar_path,
        sar_pre_path=scene.sar_pre_path,
        sar_post_path=scene.sar_post_path,
        config=ScreeningConfig(block_size_pixels=256, score_threshold=0.35),
    )
    assert result.prior_mode == "bitemporal_sar_proxy", f"意外 prior_mode: {result.prior_mode}"
    assert result.rois, "GVLM Enshi_China 双时相 SAR 粗筛未产出候选 ROI"
    assert 0.0 < result.skipped_block_ratio < 1.0, (
        f"GVLM 跳过比例异常: {result.skipped_block_ratio}"
    )
    first_contract = result.rois[0].to_contract_dict()
    for required_key in ("roi_id", "core_window_xywh", "prior_score", "prior_sources", "wgs84_bbox"):
        assert required_key in first_contract, f"ROI 契约缺字段: {required_key}"
    print(
        "[PASS] 4/4 GVLM Enshi_China 高程缺失双时相 SAR 代理粗筛通过 "
        f"(rois={len(result.rois)}, skipped_block_ratio={result.skipped_block_ratio:.3f})"
    )


def test_rgb_prompt_cache_and_rotation():
    from xiaomi_lens.large_scale.pipeline import run_large_scale_strategy,screen_optical_thumbnail_rois
    from xiaomi_lens.large_scale.prior_screening import resolve_prior_mode,slope_direction
    from xiaomi_lens.rag.observations import Layer
    from PIL import Image
    assert resolve_prior_mode(None,None,None,None)[0]=="optical_only"
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        pixels=np.full((128,128,3),90,np.uint8)
        rgb=root/"rgb.png"
        Image.fromarray(pixels).save(rgb)
        backend=SyntheticMultiSourceInterpreter()
        strategy="physical_prior_coarse_to_fine"
        scene=LargeScaleScene(scene_id="optical",optical_path=rgb)
        config=LargeScalePipelineConfig()
        def run(model=backend,**options):
            return run_large_scale_strategy(scene,strategy,model,root/"runs",config=config,**options)
        empty=run()
        assert not empty.windows_executed and empty.metrics["empty_reason"]
        assert json.loads(empty.hazards_geojson_path.read_text())["features"]==[]
        pixels[0:32,0:40]=[230,152,85]
        # 与裸土块分离的无色纹理，专门检验不同提示能否改变候选。
        pixels[78:101,78:101]=(35+80*(np.indices((23,23)).sum(0)%2))[...,None]
        Image.fromarray(pixels).save(rgb)
        meta=inspect_optical_metadata(rgb)
        bare=screen_optical_thumbnail_rois(rgb,meta,config.optical_screening,"裸土")
        dark=screen_optical_thumbnail_rois(rgb,meta,config.optical_screening,"低反差")
        assert bare and [r.core_window_xywh for r in bare]!=[r.core_window_xywh for r in dark]
        result=run()
        plans=json.loads((result.fused_mask_path.parent/"roi_plans.json").read_text())
        assert [p["core_window_xywh"] for p in plans]==[r.core_window_xywh for r in bare]
        assert all(p["downslope_aspect_deg"] is None and p["coarse_mode"]=="optical_only" for p in plans)
        assert result.windows_executed and result.metrics["overall_F1"] is None
        assert run(None,eval_only=True).metrics["total_seconds"] is None
        pixels[40:60,80:100]=[230,152,85]
        Image.fromarray(pixels).save(rgb)
        repeated=run()
        linked=json.loads((repeated.fused_mask_path.parent/"roi_plans.json").read_text())
        assert len(linked)>1 and repeated.windows_executed==1
        recent=json.loads(repeated.roi_logs_path.read_text().splitlines()[-1])
        assert set(recent["evidence"]["roi_ids"])=={p["roi_id"] for p in linked}
        assert run(None,eval_only=True).metrics["total_seconds"] is None
        def reject(**kwargs):
            try:
                run(None,eval_only=True,**kwargs)
            except (ValueError,FileNotFoundError):
                return
            raise AssertionError("复算误用旧缓存")
        reject(prompt_override="另一个提示")
        config.dynamic_window.knowledge_version="changed"
        reject()
        config.dynamic_window.knowledge_version=""
        pixels[-1,-1]=85
        Image.fromarray(pixels).save(rgb)
        reject()
        weights=root/"weights.bin"
        weights.write_bytes(b"one")
        backend.checkpoint=weights
        run()
        weights.write_bytes(b"two")
        reject()
        dem=root/"dem.tif"
        transform=Affine.translation(500000,3400000)*Affine.scale(2,-2)
        def raster(path,data):
            with rasterio.open(path,"w",driver="GTiff",height=128,width=128,count=1,dtype="float32",
                               nodata=-9999,transform=transform,crs="EPSG:32648") as dst:
                dst.write(data.astype("f"),1)
                dst.update_tags(unit="m")
        x=np.indices((128,128))[1]
        raster(dem,-x)
        with rasterio.open(root/"rgb.tif","w",driver="GTiff",height=128,width=128,count=3,dtype="uint8",
                           transform=transform,crs="EPSG:32648") as dst:
            dst.write(pixels.transpose(2,0,1))
        scene.optical_path=root/"rgb.tif"
        scene.dem_path=dem
        config.dynamic_window.task="T5"
        result=run()
        assert result.metrics["coarse_mode"]=="optical_plus_aux_union"
        plans=json.loads((result.fused_mask_path.parent/"roi_plans.json").read_text())
        assert abs(plans[0]["downslope_aspect_deg"]-90)<1
        scene.dem_path=None
        reject()
        result=run()
        last=json.loads(result.roi_logs_path.read_text().splitlines()[-1])
        assert "高程" not in last["physical_summary"] and last["evidence"]["active_modalities"]==["RGB"]
        Path(last["mask_path"]).write_bytes(b"incomplete")
        reject()
        for grid in (transform,transform*Affine.rotation(90),transform*Affine.scale(-1,1)):
            yy,xx=np.indices(x.shape)
            height=-(grid.a*xx+grid.b*yy)
            aspect,direction=slope_direction(Layer(values=height,valid_mask=x>=0,unit="m",transform=grid,crs="EPSG:32648"))
            assert abs(aspect-90)<1 and grid.a*direction[0]+grid.b*direction[1]>0
        pre=np.ones((128,128))
        after=pre.copy()
        after[32:96,32:96]=50
        raster(root/"pre.tif",pre)
        raster(root/"post.tif",after)
        sar=screen_physical_priors(scene.optical_path,sar_pre_path=root/"pre.tif",sar_post_path=root/"post.tif",
                                    config=ScreeningConfig(block_size_pixels=16))
        assert sar.prior_mode=="bitemporal_sar_proxy" and "InSAR" not in sar.active_modalities and sar.rois
        print("[PASS] R07/R08 RGB、空结果、提示、旋转翻转、双时相 SAR、切换观测和复算拒绝")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    import sys
    if "--gvlm-compat" in sys.argv:
        test_gvlm_missing_dem_bitemporal_sar_proxy()
        return
    test_zero_torch_and_model_coupling_ast()
    test_rgb_prompt_cache_and_rotation()
    test_synthetic_multisource_three_strategy_comparison()
    test_oversized_roi_subdivision_and_fusion_modes()
    print("SKIP GVLM，留出兼容检查使用 --gvlm-compat 单独启动")
    print("ALL_LARGE_SCALE_CHECKS_PASSED")


if __name__ == "__main__":
    main()
