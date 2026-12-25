"""纯 CPU 自动化自检：验证统一模型基类、物理适配器、Qwen3.5+SAM-2 链路、RAG 零耦合集成与地理隔离。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from xiaomi_lens.model.base_interpreter import (
    BaseLandslideInterpreter,
    InterpreterPrediction,
    build_interpreter,
)
from xiaomi_lens.model.physical_adapter import (
    PhysicalModalityAdapter,
    build_physical_feature_tensor,
)
from xiaomi_lens.model.qwen35_sam2_interpreter import (
    LightProxyVlm,
    Qwen35Sam2Config,
    Qwen35Sam2Interpreter,
    Qwen35Sam2LandslideModel,
    rgb_array_to_sam2_tensor,
)
from xiaomi_lens.model.xiaomi_lens_interpreter import XiaomiLensInterpreter
from xiaomi_lens.rag import BimodalRetriever, CasePrototype, CaseStore, RuleCard, RuleStore
from xiaomi_lens.train.qwen35_sam2_train import (
    build_cosine_warmup_scheduler,
    build_optimizer,
    build_structured_training_pair,
    evaluate_stage2_validation,
    prepare_mask_target_tensors,
    prepare_vlm_training_tensors,
    save_stage_checkpoint,
    select_balanced_positive_rows,
    split_supplement_train_val,
    validate_training_rows_isolation,
)


@dataclass(kw_only=True)
class StubMaskOutput:
    pred_masks: torch.Tensor


class StubXiaomiLensModule(torch.nn.Module):
    """用于纯 CPU 验证 XiaomiLensInterpreter 钩子概率提取的最小桩模块。"""

    def forward(self, logits: torch.Tensor) -> StubMaskOutput:
        return StubMaskOutput(pred_masks=logits)


class ModelInterpretersChecks(unittest.TestCase):
    def test_import_does_not_initialize_cuda(self) -> None:
        """导入模型基类、适配器与解释器模块绝不可提前初始化 CUDA。"""
        self.assertFalse(torch.cuda.is_initialized())

    def test_factory_and_prediction_contract(self) -> None:
        """工厂函数支持热切换，且 InterpreterPrediction 严格校验输出契约。"""
        xl_interp = build_interpreter("xiaomi_lens", lazy_load=True)
        qs_interp = build_interpreter(
            "qwen35_sam2",
            llm_backend="light_proxy",
            sam2_backend="light_proxy",
            device="cpu",
            lazy_load=True,
        )
        self.assertIsInstance(xl_interp, BaseLandslideInterpreter)
        self.assertIsInstance(xl_interp, XiaomiLensInterpreter)
        self.assertIsInstance(qs_interp, BaseLandslideInterpreter)
        self.assertIsInstance(qs_interp, Qwen35Sam2Interpreter)
        with self.assertRaises(ValueError):
            build_interpreter("unknown_backend")

        with self.assertRaises(ValueError):
            InterpreterPrediction(
                mask=np.zeros((8, 8), dtype=np.uint8),
                prob_map=np.zeros((8, 8), dtype=np.float32),
                answer="",
                raw_answer="",
                mask_count=0,
                prompt_tokens=0,
                generated_tokens=0,
                seconds=0.1,
                model_name="test",
            )

    def test_xiaomi_lens_wrapper_reuses_runtime_and_captures_prob_map(self) -> None:
        """验证过渡底座封装按 [InSAR, DEM, RGB] 顺序调用并精确捕获连续概率图。"""
        stub_model = StubXiaomiLensModule()
        recorded_rows: list[dict[str, object]] = []
        recorded_prompts: list[str] = []

        def fake_runtime_predict(
            model: object,
            _processor: object,
            row: dict[str, object],
            _outdir: Path,
            _rgb_only: bool,
            _max_tokens: int | None,
            prompt: str | None,
            _max_seq_len: int | None,
        ) -> tuple[np.ndarray, dict[str, object]]:
            recorded_rows.append(row)
            recorded_prompts.append(str(prompt or ""))
            raw_logits = torch.full((1, 1, 16, 16), -4.0, dtype=torch.float32)
            raw_logits[:, :, 4:12, 4:12] = 4.0
            assert isinstance(model, StubXiaomiLensModule)
            _out = model(raw_logits)
            probs = raw_logits[0].sigmoid().amax(dim=0)
            resized = torch.nn.functional.interpolate(
                probs[None, None], size=(32, 32), mode="bilinear", align_corners=False
            )[0, 0]
            union = resized.numpy() >= 0.5
            return union, {
                "answer": "[判断状态] 可判断：检测到滑坡",
                "raw_answer": "[判断状态] 可判断：检测到滑坡\n[定位区域] <bbox>[250, 250, 750, 750]</bbox><|mask|>",
                "mask_count": 1,
                "prompt_tokens": 120,
                "generated_tokens": 24,
                "seconds": 0.05,
                "truncated": False,
                "text_mask_conflict": False,
            }

        interp = XiaomiLensInterpreter(
            preloaded_model=stub_model,
            preloaded_processor=object(),
            predict_fn=fake_runtime_predict,
        )
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        dem = np.linspace(1000.0, 1200.0, 32 * 32, dtype=np.float32).reshape(32, 32)
        insar = np.full((32, 32), 128.0, dtype=np.float32)
        pred = interp.predict(
            rgb=rgb,
            dem=dem,
            insar=insar,
            rag_context={
                "physical_summary": "地形陡峭测试摘要",
                "use_phys_summary": True,
                "use_rule_rag": False,
                "use_case_rag": False,
            },
        )
        self.assertEqual(len(recorded_rows), 1)
        images_arg = recorded_rows[0]["images"]
        assert isinstance(images_arg, list)
        self.assertEqual(len(images_arg), 3)
        self.assertIn("insar.png", str(images_arg[0]))
        self.assertIn("dem.png", str(images_arg[1]))
        self.assertIn("rgb.png", str(images_arg[2]))
        self.assertIn("【显式物理统计摘要】", recorded_prompts[0])
        self.assertEqual(pred.mask.shape, (32, 32))
        self.assertEqual(pred.prob_map.dtype, np.float32)
        self.assertEqual(pred.extra["prob_map_source"], "captured_mask_logits")
        self.assertTrue(np.array_equal(pred.prob_map >= 0.5, pred.mask))

    def test_physical_adapter_shapes_missing_modality_zero_residual_and_gradients(self) -> None:
        """验证物理适配器多尺度尺寸对齐、缺失模态严格零残差与单双模态反向传播梯度。"""
        adapter = PhysicalModalityAdapter(high_res_channels=(32, 64), embed_dim=256, base_channels=32)
        feat_s0 = torch.randn(1, 32, 32, 32)
        feat_s1 = torch.randn(1, 64, 16, 16)
        image_embed = torch.randn(1, 256, 8, 8)

        # 情况 1：双模态均为 None 时严格恒等直通。
        mod_none, hr_none = adapter.modulate_features(image_embed, [feat_s0, feat_s1], physical_batch=None)
        self.assertEqual(float((mod_none - image_embed).abs().max().item()), 0.0)
        self.assertEqual(float((hr_none[0] - feat_s0).abs().max().item()), 0.0)
        self.assertEqual(float((hr_none[1] - feat_s1).abs().max().item()), 0.0)

        # 情况 2：传入全无效掩码时也必须严格退化为零残差。
        all_invalid_batch = build_physical_feature_tensor(
            target_height=128,
            target_width=128,
            dem_elevation_meters=np.full((128, 128), np.nan, dtype=np.float32),
            insar_encoded_values=np.full((128, 128), 128.0, dtype=np.float32),
            insar_valid=np.zeros((128, 128), dtype=np.bool_),
        )
        mod_inv, hr_inv = adapter.modulate_features(image_embed, [feat_s0, feat_s1], physical_batch=all_invalid_batch)
        self.assertEqual(float((mod_inv - image_embed).abs().max().item()), 0.0)
        self.assertEqual(float((hr_inv[0] - feat_s0).abs().max().item()), 0.0)

        # 情况 3：双模态有效输入产生对齐特征与有限非零梯度。
        yy, xx = np.mgrid[0:128, 0:128]
        dem = 1200.0 + yy.astype(np.float32) * 4.0 + xx.astype(np.float32) * 1.5
        insar = 128.0 + 30.0 * np.exp(-((yy - 64.0) ** 2 + (xx - 64.0) ** 2) / 300.0).astype(np.float32)
        valid_batch = build_physical_feature_tensor(
            target_height=128,
            target_width=128,
            dem_elevation_meters=dem,
            insar_encoded_values=insar,
        )
        # 验证噪声失相干区域的相干性代理低于平滑异常区。
        rng = np.random.default_rng(7)
        noisy_insar = rng.uniform(0.0, 255.0, size=(128, 128)).astype(np.float32)
        noisy_batch = build_physical_feature_tensor(
            target_height=128,
            target_width=128,
            insar_encoded_values=noisy_insar,
        )
        self.assertGreater(
            float(valid_batch.insar_tensor[0, 2].mean().item()),
            float(noisy_batch.insar_tensor[0, 2].mean().item()),
        )

        mod_valid, hr_valid = adapter.modulate_features(image_embed, [feat_s0, feat_s1], physical_batch=valid_batch)
        self.assertEqual(tuple(mod_valid.shape), tuple(image_embed.shape))
        self.assertEqual(tuple(hr_valid[0].shape), tuple(feat_s0.shape))
        self.assertEqual(tuple(hr_valid[1].shape), tuple(feat_s1.shape))
        self.assertGreater(float((mod_valid - image_embed).abs().max().item()), 0.0)

        loss = mod_valid.pow(2).mean() + hr_valid[0].pow(2).mean() + hr_valid[1].pow(2).mean()
        loss.backward()
        nonzero_grads = [
            name
            for name, param in adapter.named_parameters()
            if param.grad is not None and torch.isfinite(param.grad).all() and float(param.grad.abs().sum().item()) > 0.0
        ]
        self.assertGreater(len(nonzero_grads), 10)

    def test_qwen35_sam2_seg_token_positive_negative_abstain_and_rag_chain(self) -> None:
        """端到端验证 [SEG] 驱动正样本、无 [SEG] 负/拒答全零掩码，以及直接拼接 RAG 输出。"""
        config = Qwen35Sam2Config(
            llm_backend="light_proxy",
            sam2_backend="light_proxy",
            sam2_image_size=128,
            adapter_base_channels=32,
            device="cpu",
            dtype="float32",
        )
        interp = Qwen35Sam2Interpreter(config=config, lazy_load=False)
        model = interp.load_model()
        assert isinstance(model.vlm, LightProxyVlm)

        rules = RuleStore(
            [
                RuleCard(
                    "R_TEST_1",
                    "morphology_interpretation",
                    "陡坡裸露判别",
                    "陡坡区结合 InSAR 局部偏移定位滑坡。",
                    {"mean_slope_deg": {"gte": 15.0}},
                    priority=2.0,
                )
            ]
        )
        cases = CaseStore(
            [
                CasePrototype(
                    "C_TEST_1",
                    "train_sample_1",
                    "train",
                    "SiC",
                    "常规",
                    "陡坡浅褐色滑坡原型",
                    [1.0] * 8,
                    [1.0] * 20,
                    [100.0, 30.0, 100.1, 30.1],
                    "sha_c1",
                    "osha_c1",
                    0b11110000,
                )
            ]
        )
        retriever = BimodalRetriever(rule_store=rules, case_store=cases)

        rng = np.random.default_rng(123)
        rgb = rng.integers(30, 220, size=(96, 96, 3), dtype=np.uint8)
        yy, _ = np.mgrid[0:96, 0:96]
        dem = 1500.0 + yy.astype(np.float32) * 3.0
        insar = np.full((96, 96), 128.0, dtype=np.float32)
        insar[30:60, 30:60] = 190.0

        with tempfile.TemporaryDirectory() as tmp_dir:
            rgb_path = Path(tmp_dir) / "rgb.png"
            Image.fromarray(rgb).save(rgb_path)
            retrieval_result = retriever.retrieve(
                {"mean_slope_deg": 24.0, "p95_abs_los_deviation": 40.0},
                [rgb_path],
                use_rule_rag=True,
                use_case_rag=True,
                query_id="query_sample_99",
                available_modalities=("RGB","DEM","InSAR"),quantitative=("DEM",),
                preliminary_probability=.5,query_footprint=[81.,20.,81.1,20.1],
            )

        # 正样本模式：生成 [SEG] 并解码出有效 (96, 96) 概率图。
        model.vlm.proxy_generation_mode = "positive"
        from xiaomi_lens.rag.observations import Layer
        interp.pixel_resolution_meters=(10.,10.)
        calibrated_dem=Layer(values=dem,valid_mask=np.isfinite(dem),unit="m")
        pos_pred = interp.predict(rgb,calibrated_dem,insar,retrieval_result,"请分割滑坡")
        self.assertEqual(pos_pred.mask.shape, (96, 96))
        self.assertEqual(pos_pred.prob_map.shape, (96, 96))
        self.assertEqual(pos_pred.mask_count, 1)
        self.assertIn("[SEG]", pos_pred.raw_answer)
        self.assertNotIn("[SEG]", pos_pred.answer)
        self.assertFalse(bool(pos_pred.extra["formal_metrics_eligible"]))
        prompt_meta = pos_pred.extra["prompt_meta"]
        assert isinstance(prompt_meta, dict)
        self.assertEqual(prompt_meta["n_rules"], 1)
        self.assertEqual(prompt_meta["n_cases"], 1)

        # 负样本模式：不输出 [SEG]，掩码与概率图严格全零。
        model.vlm.proxy_generation_mode = "negative"
        neg_pred = interp.predict(rgb=rgb, dem=dem, insar=insar, rag_context=retrieval_result)
        self.assertEqual(neg_pred.mask_count, 0)
        self.assertEqual(int(neg_pred.mask.sum()), 0)
        self.assertEqual(float(neg_pred.prob_map.max()), 0.0)

        # 拒答模式：不输出 [SEG]，掩码与概率图严格全零。
        model.vlm.proxy_generation_mode = "abstain"
        abs_pred = interp.predict(rgb=rgb, dem=dem, insar=insar, rag_context=retrieval_result)
        self.assertEqual(abs_pred.mask_count, 0)
        self.assertEqual(int(abs_pred.mask.sum()), 0)
        self.assertEqual(float(abs_pred.prob_map.max()), 0.0)

    def test_stage1_and_stage2_training_gradients_and_tiny_target(self) -> None:
        """验证 Stage 1 冻结策略、Stage 2 联合微调与 25 像元极小目标的有限梯度反向传播。"""
        config = Qwen35Sam2Config(
            llm_backend="light_proxy",
            sam2_backend="light_proxy",
            sam2_image_size=128,
            adapter_base_channels=32,
            device="cpu",
            dtype="float32",
        )
        model = Qwen35Sam2LandslideModel(config)
        model.configure_training_stage(stage=1)

        # Stage 1 中 VLM 与 SAM-2 图像编码器必须保持冻结。
        self.assertFalse(any(p.requires_grad for p in model.vlm.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.sam2_module.image_encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.physical_adapter.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.seg_projector.parameters()))

        rgb = np.full((128, 128, 3), 100, dtype=np.uint8)
        yy, xx = np.mgrid[0:128, 0:128]
        dem = 1000.0 + yy.astype(np.float32) * 5.0
        insar = 128.0 + 20.0 * (yy > 60).astype(np.float32)
        tiny_mask = np.zeros((128, 128), dtype=np.bool_)
        tiny_mask[60:65, 60:65] = True  # 25 像元微弱目标
        valid = np.ones((128, 128), dtype=np.bool_)

        pos_row: dict[str, object] = {
            "id": "tiny_pos_train",
            "split": "train",
            "positive_pixels": 25,
            "answer": "检测到滑坡区域，位于图像中央。 <bbox>[460, 460, 510, 510]</bbox><|mask|>",
        }
        prompt_text, target_text, has_mask = build_structured_training_pair(pos_row, "[SEG]", False)
        self.assertTrue(has_mask)
        vlm_inputs, labels = prepare_vlm_training_tensors(model, rgb, prompt_text, target_text, torch.device("cpu"))
        rgb_tensor = rgb_array_to_sam2_tensor(rgb, 128, torch.device("cpu"), torch.float32)
        phys_batch = build_physical_feature_tensor(128, 128, dem_elevation_meters=dem, insar_encoded_values=insar)
        mask_target, mask_valid = prepare_mask_target_tensors(tiny_mask, valid, 128, torch.device("cpu"))

        out1 = model.forward_train(
            vlm_inputs=vlm_inputs,
            labels=labels,
            rgb_sam2_tensor=rgb_tensor,
            physical_batch=phys_batch,
            mask_target=mask_target,
            mask_valid=mask_valid,
            stage=1,
            lm_loss_weight=0.0,
            mask_loss_weight=1.0,
        )
        self.assertIsNone(out1.lm_loss)
        self.assertIsNotNone(out1.mask_loss)
        self.assertTrue(bool(torch.isfinite(out1.total_loss).item()))
        out1.total_loss.backward()
        self.assertFalse(
            any(
                p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                for p in model.physical_adapter.parameters()
            )
        )
        self.assertTrue(
            any(
                p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                for p in model.seg_projector.parameters()
            )
        )

        # Stage 2：正样本双损失 + 负样本纯语言损失均正常回传有限梯度。
        model.zero_grad(set_to_none=True)
        model.configure_training_stage(stage=2)
        out2_pos = model.forward_train(
            vlm_inputs=vlm_inputs,
            labels=labels,
            rgb_sam2_tensor=rgb_tensor,
            physical_batch=phys_batch,
            mask_target=mask_target,
            mask_valid=mask_valid,
            stage=2,
            lm_loss_weight=1.0,
            mask_loss_weight=1.0,
        )
        self.assertIsNotNone(out2_pos.lm_loss)
        self.assertIsNotNone(out2_pos.mask_loss)
        out2_pos.total_loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.physical_adapter.parameters()))

        model.zero_grad(set_to_none=True)
        neg_row: dict[str, object] = {
            "id": "neg_train_1",
            "split": "train",
            "is_negative": True,
            "positive_pixels": 0,
        }
        neg_prompt, neg_target, neg_has_mask = build_structured_training_pair(neg_row, "[SEG]", False)
        self.assertFalse(neg_has_mask)
        self.assertNotIn("[SEG]", neg_target)
        neg_inputs, neg_labels = prepare_vlm_training_tensors(model, rgb, neg_prompt, neg_target, torch.device("cpu"))
        out2_neg = model.forward_train(
            vlm_inputs=neg_inputs,
            labels=neg_labels,
            rgb_sam2_tensor=rgb_tensor,
            physical_batch=phys_batch,
            mask_target=None,
            mask_valid=None,
            stage=2,
            lm_loss_weight=1.0,
            mask_loss_weight=1.0,
        )
        self.assertIsNotNone(out2_neg.lm_loss)
        self.assertIsNone(out2_neg.mask_loss)
        self.assertEqual(out2_neg.seg_token_count, 0)
        out2_neg.total_loss.backward()

    def test_geographic_isolation_guard_rejects_test_split(self) -> None:
        """地理隔离红线：训练入口遇到非 train 划分样本必须立即拒绝。"""
        with self.assertRaises(ValueError):
            validate_training_rows_isolation(
                rows=[{"id": "leak_sample", "split": "test"}],
                benchmark_paths=[],
            )
        validate_training_rows_isolation(
            rows=[{"id": "clean_train_sample", "split": "train"}],
            benchmark_paths=[],
        )

    def test_preformatted_window_a_supplement_answer_preserved(self) -> None:
        """子窗口 A 补充集已含五段式 answer 时应原样保留，且拒答/负样本严禁出现 [SEG]。"""
        window_a_row: dict[str, object] = {
            "id": "train_abstain_demo",
            "split": "train",
            "is_negative": False,
            "should_abstain": True,
            "positive_pixels": 0,
            "physical_summary": "光学有效覆盖23.9%，InSAR失相干。",
            "answer": (
                "[形态部位] 光学影像受大面积遮挡。\n"
                "[周边环境] 无法辨认。\n"
                "[证据依据] 证据严重不足。\n"
                "[判断状态] 无法判断（证据不足）\n"
                "[定位区域] 无"
            ),
        }
        _prompt, target, has_mask = build_structured_training_pair(window_a_row, "[SEG]", True)
        self.assertFalse(has_mask)
        self.assertIn("光学影像受大面积遮挡", target)
        self.assertNotIn("[SEG]", target)

    def test_seg_embedding_delta_stage_gating_gradient_and_eval_sync(self) -> None:
        """验证 [SEG] 词嵌入增量在 Stage 1 冻结、Stage 2 有有限非零梯度且推理切换正确同步。"""
        config = Qwen35Sam2Config(
            llm_backend="light_proxy",
            sam2_backend="light_proxy",
            sam2_image_size=64,
            adapter_base_channels=32,
            device="cpu",
            dtype="float32",
        )
        model = Qwen35Sam2LandslideModel(config)
        model.configure_training_stage(stage=1)
        self.assertFalse(model.seg_token_embedding_delta.requires_grad)

        model.configure_training_stage(stage=2)
        self.assertTrue(model.seg_token_embedding_delta.requires_grad)
        model.train()

        rgb = np.full((64, 64, 3), 110, dtype=np.uint8)
        row: dict[str, object] = {
            "id": "seg_delta_pos",
            "split": "train",
            "positive_pixels": 40,
            "answer": "检测到滑坡区域。 <bbox>[200, 200, 600, 600]</bbox><|mask|>",
        }
        prompt_text, target_text, has_mask = build_structured_training_pair(row, "[SEG]", False)
        self.assertTrue(has_mask)
        vlm_inputs, labels = prepare_vlm_training_tensors(model, rgb, prompt_text, target_text, torch.device("cpu"))
        rgb_tensor = rgb_array_to_sam2_tensor(rgb, 64, torch.device("cpu"), torch.float32)
        mask = np.zeros((64, 64), dtype=np.bool_)
        mask[16:26, 16:26] = True
        valid = np.ones((64, 64), dtype=np.bool_)
        mask_target, mask_valid = prepare_mask_target_tensors(mask, valid, 64, torch.device("cpu"))

        out = model.forward_train(
            vlm_inputs=vlm_inputs,
            labels=labels,
            rgb_sam2_tensor=rgb_tensor,
            physical_batch=None,
            mask_target=mask_target,
            mask_valid=mask_valid,
            stage=2,
            lm_loss_weight=1.0,
            mask_loss_weight=1.0,
        )
        out.total_loss.backward()
        grad = model.seg_token_embedding_delta.grad
        self.assertIsNotNone(grad)
        assert grad is not None
        self.assertTrue(bool(torch.isfinite(grad).all().item()))
        self.assertGreater(float(grad.abs().sum().item()), 0.0)

        with torch.no_grad():
            model.seg_token_embedding_delta.fill_(0.25)
        base_before_eval = model.seg_token_base_embedding.clone()
        model.eval()
        embed_after_eval = model.get_vlm_input_embedding_module().weight[model.seg_token_id].detach().clone()
        self.assertAlmostEqual(float((embed_after_eval - (base_before_eval + 0.25)).abs().max().item()), 0.0, places=5)
        model.train()
        embed_after_train = model.get_vlm_input_embedding_module().weight[model.seg_token_id].detach().clone()
        self.assertAlmostEqual(float((embed_after_train - base_before_eval).abs().max().item()), 0.0, places=5)

    def test_balanced_sampling_and_leak_free_supplement_split(self) -> None:
        """验证方案 A 按来源均衡采样及 300->270/30 内部验证无泄漏切分。"""
        base_rows: list[dict[str, object]] = (
            [{"id": f"mm_{i}", "source": "multimodal-landslide-dataset", "split": "train"} for i in range(50)]
            + [{"id": f"gd_{i}", "source": "GDCLD", "split": "train"} for i in range(40)]
            + [{"id": f"l4_{i}", "source": "landslide4sense", "split": "train"} for i in range(30)]
        )
        balanced = select_balanced_positive_rows(
            base_rows,
            max_samples_per_source={"GDCLD": 15, "landslide4sense": 10},
            seed=42,
        )
        counts = {
            src: sum(1 for item in balanced if item["source"] == src)
            for src in ("multimodal-landslide-dataset", "GDCLD", "landslide4sense")
        }
        self.assertEqual(counts["multimodal-landslide-dataset"], 50)
        self.assertEqual(counts["GDCLD"], 15)
        self.assertEqual(counts["landslide4sense"], 10)

        supp_rows: list[dict[str, object]] = []
        for idx in range(60):
            is_neg = idx < 36
            region = ("Loess", "SiC", "XiZ")[idx % 3]
            supp_rows.append(
                {
                    "id": f"supp_{idx}",
                    "split": "train",
                    "region_id": region,
                    "scene_type": "negative_confusion" if is_neg else "evidence_insufficient",
                    "is_negative": is_neg,
                    "should_abstain": not is_neg,
                }
            )
        train_supp, val_supp = split_supplement_train_val(supp_rows, val_count=10, seed=42)
        self.assertEqual(len(val_supp), 10)
        self.assertEqual(len(train_supp), 50)
        self.assertFalse({str(r["id"]) for r in train_supp} & {str(r["id"]) for r in val_supp})

    def test_checkpoint_resume_and_stage2_internal_validation_zero_edge_metrics(self) -> None:
        """验证断点保存恢复与内部验证三项指标汇总，且严格不含任何边缘检测指标键。"""
        config = Qwen35Sam2Config(
            llm_backend="light_proxy",
            sam2_backend="light_proxy",
            sam2_image_size=64,
            adapter_base_channels=32,
            device="cpu",
            dtype="float32",
        )
        model = Qwen35Sam2LandslideModel(config)
        model.configure_training_stage(stage=2)
        optimizer = build_optimizer(model, adapter_lr=1e-4, decoder_lr=5e-5, lora_lr=1e-4, weight_decay=0.01)
        scheduler = build_cosine_warmup_scheduler(optimizer, total_optimizer_steps=20, warmup_ratio=0.1)
        optimizer.step()
        scheduler.step()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            ckpt_path = tmp_path / "last.pt"
            save_stage_checkpoint(
                destination=ckpt_path,
                model=model,
                stage=2,
                epoch=0,
                step=1,
                metrics={"smoke": True},
                optimizer=optimizer,
                scheduler=scheduler,
                best_score=0.55,
                epoch_completed=False,
            )
            loaded = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            self.assertEqual(loaded["step"], 1)
            self.assertAlmostEqual(float(loaded["best_score"]), 0.55, places=4)
            self.assertIn("seg_token_embedding_delta", loaded["trainable"])

            # 构造正/负/拒答三类合成内部验证样本，验证门禁统计与零边缘指标。
            pos_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
            pos_rgb[10:40, 10:40] = 220
            neg_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
            pos_mask = np.zeros((64, 64), dtype=np.uint8)
            pos_mask[10:40, 10:40] = 255
            zero_mask = np.zeros((64, 64), dtype=np.uint8)
            valid_img = np.full((64, 64), 255, dtype=np.uint8)

            Image.fromarray(pos_rgb).save(tmp_path / "pos.png")
            Image.fromarray(neg_rgb).save(tmp_path / "neg.png")
            Image.fromarray(pos_mask).save(tmp_path / "pos_mask.png")
            Image.fromarray(zero_mask).save(tmp_path / "zero_mask.png")
            Image.fromarray(valid_img).save(tmp_path / "valid.png")
            low_valid = valid_img.copy()
            low_valid[13:] = 0
            Image.fromarray(low_valid).save(tmp_path / "low.png")

            val_rows: list[dict[str, object]] = [
                {
                    "id": "val_pos_1",
                    "source": "GDCLD",
                    "scene_type": "positive",
                    "is_negative": False,
                    "should_abstain": False,
                    "images": [str(tmp_path / "pos.png")],
                    "mask": str(tmp_path / "pos_mask.png"),
                    "valid": str(tmp_path / "valid.png"),
                    "physical_stats": {"optical_occluded": False, "optical_valid_ratio": 1.0},
                    "physical_summary": "光学成像有效覆盖正常。",
                },
                {
                    "id": "val_neg_1",
                    "source": "multimodal-landslide-dataset",
                    "scene_type": "negative_confusion",
                    "is_negative": True,
                    "should_abstain": False,
                    "images": [str(tmp_path / "neg.png")],
                    "mask": str(tmp_path / "zero_mask.png"),
                    "valid": str(tmp_path / "valid.png"),
                    "physical_stats": {"optical_occluded": False, "optical_valid_ratio": 1.0},
                    "physical_summary": "光学成像有效覆盖正常。",
                },
                {
                    "id": "val_abs_1",
                    "source": "multimodal-landslide-dataset",
                    "scene_type": "evidence_insufficient",
                    "is_negative": False,
                    "should_abstain": True,
                    "images": [str(tmp_path / "neg.png")],
                    "mask": str(tmp_path / "zero_mask.png"),
                    "valid": str(tmp_path / "low.png"),
                    "physical_stats": {"optical_occluded": True, "optical_valid_ratio": 0.2},
                    "physical_summary": "存在严重遮挡/低有效覆盖，无法判断。",
                },
            ]
            summary = evaluate_stage2_validation(
                model=model,
                val_subset=val_rows,
                use_phys_prompt=True,
                output_preds_path=tmp_path / "val_preds.jsonl",
            )
            self.assertEqual(summary["val_count"], 3)
            self.assertEqual(summary["format_compliant_rate"], 1.0)
            self.assertEqual(summary["negative_false_positive_rate"], 0.0)
            self.assertEqual(summary["abstention_f1"], 1.0)
            self.assertTrue(bool(summary["acceptance_gates_passed"]))
            summary_json = json.dumps(summary, ensure_ascii=False).lower()
            for forbidden_key in ("boundary", "edge", "bf1", "hausdorff"):
                self.assertNotIn(forbidden_key, summary_json)


class AnyModalityChecks(unittest.TestCase):
    def test_R01_R02_R03_R04_stage_isolation_and_actual_batch(self):
        from xiaomi_lens.train import qwen35_sam2_train as train
        from xiaomi_lens.rag.isolation import MULTI,ExclusionIndex,preference_pairs
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            image=root/"image.png"
            Image.fromarray(np.random.default_rng(1).integers(10,240,(32,32,3),dtype=np.uint8)).save(image)
            mask=root/"label.png"
            Image.fromarray(np.full((32,32),255,np.uint8)).save(mask)
            rows=[dict(id=source+str(i),source=source,split="train",images=[str(image)],mask=str(mask),
                       raw_h5=str(root/"must_not_open"),structured_answer="泄漏坡度999",physical_summary="泄漏")
                  for source,n in (("GDCLD",6),(MULTI,3),("landslide4sense",701),("GVLM_1.1_8bit",1)) for i in range(n)]
            banned=[dict(row,source=MULTI,id="alias",source_files={"r":"gVlM_1.1_8bit/rgb"}),
                    dict(row,source="LANDSLIDES-4-SENSE"),dict(row,event_id="中尼边境8·26"),dict(row,source="未知")] if (row:=rows[0]) else []
            manifest=root/"train.jsonl"
            manifest.write_text("".join(json.dumps(v)+"\n" for v in rows+banned))
            bench=root/"benchmark.json"
            truth=dict(id="test1",source_sample_id="parent_test",image_sha256="x"*64,optical_sha256="y"*64,dhash=37)
            for broken in (None,"[]","{", '[{"id":"test1"}]',json.dumps(dict(n_total=2,samples=[truth]))):
                if broken is not None:
                    bench.write_text(broken)
                with self.assertRaises((ValueError,FileNotFoundError)):
                    train.collect_forbidden_test_identities([bench])
            bench.write_text(json.dumps([truth]))
            with self.assertRaises(ValueError):
                train.validate_training_rows_isolation([dict(rows[0],id="parent_test")],[bench])
            val=root/"val.jsonl"
            val.write_text("".join(json.dumps(dict(v,split="val"))+"\n" for v in banned))
            supp=root/"supp.jsonl"
            supp.write_text("".join(json.dumps(dict(v,source_sample_id=rows[6]["id"]))+"\n" for v in banned))
            cfg=dict(train_jsonl=manifest,val_jsonl=val,supplement_jsonl=supp,forbidden_benchmark_paths=[bench])
            for stage,count,source in ((1,6,"GDCLD"),(2,3,MULTI)):
                batch,valid,held=train.assemble_training_and_val_rows(cfg,stage,42,None,False)
                self.assertEqual((len(batch),valid,held),(count,[],[]))
                self.assertEqual({source},{r["source"] for r in batch})
                if stage==1:
                    sample=train.load_training_sample_arrays(batch[0])
                    self.assertEqual(list(sample.observation.layers),["RGB"])
                    prompt,answer,has_mask=train.build_structured_training_pair(batch[0],"[SEG]",False,sample)
                    self.assertNotRegex(prompt+answer,"泄漏|999|InSAR|DEM")
                    self.assertTrue(has_mask)
            self.assertFalse(preference_pairs(banned,ExclusionIndex([])))
            for cap,n in (({},6),({"GDCLD":0},0)):
                cfg["max_samples_per_source"]=cap
                self.assertEqual(len(train.assemble_training_and_val_rows(cfg,1,42,None,False)[0]),n)
            with self.assertRaises(ValueError):
                train.select_balanced_positive_rows(rows,{"GDCLD":-1},42)
            self.assertEqual(train.allowed_for_row(rows[6],1,0,1),())
            self.assertEqual(len(train.allowed_for_row(rows[6],1,0,0)),4)

    def test_R06_R09_values_terrain_and_scope(self):
        import rasterio
        from xiaomi_lens.model.physical_adapter import normalize_velocity,channels_for
        from xiaomi_lens.model.base_interpreter import load_single_channel_array
        from xiaomi_lens.rag.observations import Layer,observe,terrain,QUESTION
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"d.tif"
            with rasterio.open(path,"w",driver="GTiff",width=3,height=1,count=1,dtype="float32",nodata=-9999.) as dst:
                dst.write(np.array([[-9999,-10,0]],np.float32),1)
            array,valid=load_single_channel_array(path,return_valid=True)
            self.assertEqual(valid.tolist(),[[False,True,True]])
            self.assertEqual(np.nanmean(array),-5.)
        np.testing.assert_allclose(normalize_velocity(np.array([-250.,-10,0,10,250])),
                                   [-1,-.23888675,0,.23888675,1],atol=1e-7)
        with self.assertRaises(ValueError):
            normalize_velocity(np.ones(2),0,10)
        m=np.ones((16,16),bool)
        m[5,5]=False
        z=np.indices(m.shape)[0].astype(float)-500
        z[1,1]=np.inf
        z[2,1]=np.nan
        def dem(v):
            return Layer(values=v,valid_mask=m,unit="m")
        basis=np.diag([5.,-10.])
        rgb=Layer(values=np.full((16,16,3),95,np.uint8),valid_mask=m)
        np.testing.assert_allclose(channels_for("DEM",dem(z),basis,10,200),
                                   channels_for("DEM",dem(z+5000),basis,10,200),equal_nan=True)
        self.assertTrue(np.isnan(terrain(dem(np.ones_like(z)),basis)[2]).all())
        state=observe({"RGB":rgb,"DEM":dem(np.full_like(z,np.nan))})
        self.assertFalse(state.stats["optical_occluded"])
        self.assertEqual(state.issues("坡度"),{"DEM":"quality_occlusion"})
        self.assertEqual(state.issues(QUESTION),{"InSAR":"modality_overreach"})
        velocity=Layer(values=z,valid_mask=m,unit="mm/yr",scale=1,direction="toward")
        self.assertFalse(observe({"RGB":rgb,"InSAR":velocity}).issues(QUESTION))
        velocity.direction=None
        self.assertEqual(observe({"RGB":rgb,"InSAR":velocity}).issues(QUESTION)["InSAR"],"modality_overreach")

    def test_all_16_subsets_mixed_batch_and_task_guards(self):
        from xiaomi_lens.rag.observations import Layer,AUXILIARIES,SEGMENT,QUESTION,observe
        from xiaomi_lens.model.qwen35_sam2_interpreter import condition_mask
        from xiaomi_lens.model.physical_adapter import PhysicalTensorBatch
        torch.manual_seed(42)
        interpreter=Qwen35Sam2Interpreter(config=Qwen35Sam2Config(llm_backend="light_proxy",sam2_backend="light_proxy",
                            sam2_image_size=64,adapter_base_channels=32,device="cpu",dtype="float32"),lazy_load=False)
        interpreter.model.vlm.proxy_generation_mode="positive"
        rng=np.random.default_rng(42)
        rgb=rng.integers(10,200,(64,64,3),dtype=np.uint8)
        aux={k:rgb if k=="RGB_pre" else rng.normal(size=(64,64)) for k in AUXILIARIES}
        for n in range(16):
            selected={k:aux[k] for j,k in enumerate(AUXILIARIES) if n&(1<<j)}
            pred=interpreter.predict(rgb,prompt=SEGMENT,aux_modalities=selected)
            self.assertEqual(set(pred.extra["gates"]),set(selected))
            for logs in pred.extra["gates"].values():
                self.assertTrue(all(0<=v["min"]<=v["max"]<=1 for v in logs))
            if n==0:
                baseline=pred
        bad=interpreter.predict(rgb,prompt=SEGMENT,aux_modalities={"DEM":np.full((64,64),np.nan),"SAR":"unknown"})
        np.testing.assert_array_equal(baseline.prob_map,bad.prob_map)
        for task in ("T1","T4","T5"):
            pred=interpreter.predict(rgb,prompt=QUESTION,task=task,rag_context={"physical_summary":"999 mm/yr"})
            self.assertFalse(pred.mask.any())
            self.assertNotIn("999",pred.answer)
            self.assertIn("无法确定",pred.answer)
            if task=="T1":
                self.assertIn("判断状态", pred.answer)
                self.assertTrue(pred.extra["prompt_meta"]["optical_subquestion"])
        self.assertNotIn("定位区域", pred.answer)
        parts=np.zeros((64,64),bool)
        parts[1:4,1:4]=parts[33:36,33:36]=1
        state=observe({"RGB":Layer(values=rgb,valid_mask=np.ones_like(parts)),
                       "roads":Layer(values=np.indices(parts.shape)[1]*10,unit="m",valid_mask=np.ones_like(parts))})
        self.assertEqual(condition_mask(parts,state,"距道路小于100米")[0].sum(),9)
        self.assertEqual(condition_mask(parts,state,"距道路小于500米")[0].sum(),18)
        valid=torch.ones(2,1,64,64)
        valid[0]=0
        valid[1,:,16:32,16:32]=0
        vals=torch.rand(2,4,64,64)
        mixed=PhysicalTensorBatch(dem_tensor=vals,dem_valid_mask=valid,insar_tensor=vals,insar_valid_mask=valid*0)
        base=torch.randn(2,256,4,4)
        high=[torch.randn(2,32,16,16),torch.randn(2,64,8,8)]
        out,_=interpreter.model.physical_adapter.modulate_features(base,high,mixed)
        self.assertTrue(torch.equal(base[0],out[0]))
        self.assertTrue(torch.equal(base[1,:,1,1],out[1,:,1,1]))
        self.assertFalse(torch.equal(base[1],out[1]))

    def test_answer_only_dpo(self):
        from xiaomi_lens.train.qwen35_sam2_train import dpo_loss
        p=torch.tensor([-7.,-9.],requires_grad=True)
        r=p.detach().clone().requires_grad_()
        loss=dpo_loss(p,r)
        self.assertAlmostEqual(loss.item(),np.log(2),places=6)
        loss.backward()
        self.assertIsNone(r.grad)
        self.assertTrue(torch.isfinite(p.grad).all() and p.grad[0]<0<p.grad[1])
        self.assertLess(dpo_loss(p-p.grad,r),loss)


if __name__ == "__main__":
    unittest.main()
