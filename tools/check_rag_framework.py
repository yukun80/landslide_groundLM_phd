"""多源遥感滑坡双模态 RAG 框架纯 CPU 自动化自检：零耦合、拒答硬门控、防泄漏与评测红线。"""

from __future__ import annotations

import ast
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from xiaomi_lens.domain_evaluation import (
    evaluate_prediction_cache,
    extract_canonical_facts_from_text,
    parse_structured_answer,
)
from xiaomi_lens.domain_runtime import compose_rag_prompt
from xiaomi_lens.rag import (
    ABSTENTION_CASE_TYPE,
    NEGATIVE_CASE_TYPE,
    BimodalRetriever,
    CasePrototype,
    CaseStore,
    RuleCard,
    RuleStore,
    footprints_overlap,
)
from xiaomi_lens.train.data.domain import (
    ROOT,
    compute_physical_stats_from_arrays,
    extract_physical_summary,
    format_physical_summary,
    jsonlines,
)


class RagFrameworkChecks(unittest.TestCase):
    def test_zero_model_coupling_in_rag_package(self) -> None:
        """解耦红线：src/xiaomi_lens/rag/*.py 严禁导入 torch/transformers/peft/model。"""
        forbidden = {
            "torch",
            "transformers",
            "peft",
            "xiaomi_lens.model",
            "xiaomi_lens.domain_runtime",
        }
        rag_dir = ROOT / "src/xiaomi_lens/rag"
        py_files = sorted(rag_dir.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 4)
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                f"{path.name} 违规导入 {alias.name}",
                            )
                elif isinstance(node, ast.ImportFrom):
                    module_name = node.module or ""
                    for bad in forbidden:
                        self.assertFalse(
                            module_name == bad or module_name.startswith(bad + "."),
                            f"{path.name} 违规 from-导入 {module_name}",
                        )
                else:
                    pass

    def test_physical_summary_honest_units_and_decorrelation(self) -> None:
        """验证 DEM 坡度/高差与 InSAR 失相干噪声代理计算，且绝不编造绝对速率。"""
        height_px, width_px = 64, 64
        rgb = np.full((height_px, width_px, 3), 120.0, dtype=np.float32)
        yy, _ = np.mgrid[0:height_px, 0:width_px]
        dem = 1000.0 + yy.astype(np.float32) * 5.0
        rng = np.random.default_rng(42)
        insar_noisy = rng.uniform(0.0, 255.0, size=(height_px, width_px)).astype(np.float32)
        stats = compute_physical_stats_from_arrays(rgb, dem=dem, insar=insar_noisy)
        self.assertGreater(stats["mean_slope_deg"], 20.0)
        self.assertAlmostEqual(stats["relief_m"], 315.0, delta=1.0)
        self.assertTrue(stats["insar_decorrelated"])
        summary = format_physical_summary(stats)
        self.assertIn("0-255编码相对值", summary)
        self.assertNotIn("mm/yr", summary.replace("无绝对mm/yr标定", ""))

    def test_five_layer_anti_leakage_guard_and_buffer(self) -> None:
        """验证样本ID、SHA256、dhash 与含安全缓冲的空间 footprint 五重防泄漏过滤。"""
        case_same_id = CasePrototype(
            "C1", "sample_A", "train", "SiC", "常规", "s1", [1.0] * 8, [1.0] * 20,
            [100.0, 30.0, 100.1, 30.1], "sha1", "osha1", 0b1111,
        )
        case_overlap = CasePrototype(
            "C2", "sample_B", "train", "SiC", "常规", "s2", [1.0] * 8, [1.0] * 20,
            [100.101, 30.05, 100.2, 30.15], "sha2", "osha2", 0b10101010,
        )
        case_near_dh = CasePrototype(
            "C3", "sample_C", "train", "XiZ", "常规", "s3", [1.0] * 8, [1.0] * 20,
            [90.0, 29.0, 90.1, 29.1], "sha3", "osha3", 0b1110,
        )
        case_clean = CasePrototype(
            "C4", "sample_D", "train", "Loess", "常规", "s4", [1.0] * 8, [1.0] * 20,
            [105.0, 36.0, 105.1, 36.1], "sha4", "osha4", 0b111100001111,
        )

        self.assertFalse(footprints_overlap(case_overlap.footprint, [100.0, 30.0, 100.1, 30.1], buffer_deg=0.0))
        self.assertTrue(footprints_overlap(case_overlap.footprint, [100.0, 30.0, 100.1, 30.1], buffer_deg=0.002))

        store = CaseStore([case_same_id, case_overlap, case_near_dh, case_clean])
        rules = RuleStore(
            [
                RuleCard("R1", "dem_terrain", "陡坡规则", "沿地形折线收敛。", {"mean_slope_deg": {"gte": 20.0}}, priority=1.8),
                RuleCard("R2", "env_threat_assessment", "环境约束", "看不清人工设施时如实说明。", {}, priority=1.0),
            ]
        )
        retriever = BimodalRetriever(rule_store=rules, case_store=store, leakage_buffer_deg=0.002)
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "rgb.png"
            Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(image_path)
            result = retriever.retrieve(
                {"optical_occluded": False, "insar_decorrelated": False, "mean_slope_deg": 25.0},
                [image_path],
                use_rule_rag=True,
                use_case_rag=True,
                preliminary_probability=.5, available_modalities=("RGB","DEM"), quantitative=("DEM",),
                query_id="sample_A",
                query_image_sha256="sha1",
                query_dhash=0b1111,
                query_footprint=[100.0, 30.0, 100.1, 30.1],
            )
        self.assertEqual(result.filtered_leakage_count, 3)
        self.assertFalse(result.abstention_gated)
        self.assertEqual([c["case_id"] for c in result.cases], ["C4"])
        self.assertEqual(result.rules[0]["rule_id"], "R1")

    def test_abstention_hard_gating(self) -> None:
        """验证高优先级拒答规则加遮挡/失相干时，硬门控过滤正负样本仅返拒答原型或置空。"""
        pos_case = CasePrototype(
            "CP1", "train_pos", "train", "SiC", "常规多源一致滑坡", "正样本示范",
            [1.0] * 8, [1.0] * 20, [102.0, 31.0, 102.01, 31.01], "sp1", "osp1", 0b1010001,
        )
        neg_case = CasePrototype(
            "CN1", "train_neg", "train", "Loess", NEGATIVE_CASE_TYPE, "负样本示范",
            [1.0] * 8, [1.0] * 20, [105.0, 36.0, 105.01, 36.01], "sn1", "osn1", 0b1100110,
        )
        abs_case = CasePrototype(
            "CA1", "train_abs", "train", "XiZ", ABSTENTION_CASE_TYPE, "拒答示范",
            [1.0] * 8, [1.0] * 20, [95.0, 29.0, 95.01, 29.01], "sa1", "osa1", 0b11100011,
        )
        rules = RuleStore(
            [
                RuleCard(
                    "R_ABS",
                    "abstention_condition",
                    "硬拒答规则",
                    "遮挡且失相干必须拒答。",
                    {"optical_occluded": True, "insar_decorrelated": True},
                    abstention_hint=True,
                    priority=2.1,
                ),
                RuleCard("R_ENV", "env_threat_assessment", "环境约束", "看不清写无法辨认。", {}, priority=1.2),
            ]
        )
        degraded_stats = {
            "optical_occluded": True,
            "insar_decorrelated": True,
            "insar_signal_quality": "low_coverage",
            "valid_pixel_ratio": 0.12,
        }
        clear_stats = {
            "optical_occluded": False,
            "insar_decorrelated": False,
            "insar_signal_quality": "normal",
            "valid_pixel_ratio": 0.99,
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = Path(tmp_dir) / "rgb.png"
            Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(image_path)

            # 场景 A：混合库激活拒答硬门控，仅允许返回 evidence_insufficient 原型。
            mixed_retriever = BimodalRetriever(
                rule_store=rules, case_store=CaseStore([pos_case, neg_case, abs_case])
            )
            gated_res = mixed_retriever.retrieve(
                degraded_stats, [image_path], use_rule_rag=True, use_case_rag=True, preliminary_probability=.5, query_footprint=[86.,27.,86.1,27.1], top_k_cases=2
            )
            self.assertTrue(gated_res.abstention_gated)
            self.assertEqual([c["case_id"] for c in gated_res.cases], ["CA1"])
            self.assertTrue(all(c["case_type"] == ABSTENTION_CASE_TYPE for c in gated_res.cases))

            # 场景 B：库中无拒答原型时，硬门控直接置空案例列表而非放行正样本。
            pos_only_retriever = BimodalRetriever(
                rule_store=rules, case_store=CaseStore([pos_case, neg_case])
            )
            empty_gated_res = pos_only_retriever.retrieve(
                degraded_stats, [image_path], use_rule_rag=True, use_case_rag=True, preliminary_probability=.5, query_footprint=[86.,27.,86.1,27.1], top_k_cases=2
            )
            self.assertTrue(empty_gated_res.abstention_gated)
            self.assertEqual(empty_gated_res.cases, [])

            # 场景 C：显式关闭门控开关时恢复无门控检索。
            ungated_res = pos_only_retriever.retrieve(
                degraded_stats,
                [image_path],
                use_rule_rag=True,
                use_case_rag=True,
                top_k_cases=2,
                abstention_gating=False, preliminary_probability=.5, query_footprint=[86.,27.,86.1,27.1],
            )
            self.assertFalse(ungated_res.abstention_gated)
            self.assertEqual(len(ungated_res.cases), 2)

            # 场景 D：清晰正常样本不触发门控，且不混入 evidence_insufficient 原型。
            clear_res = mixed_retriever.retrieve(
                clear_stats, [image_path], use_rule_rag=True, use_case_rag=True, preliminary_probability=.5, query_footprint=[86.,27.,86.1,27.1], top_k_cases=3
            )
            self.assertFalse(clear_res.abstention_gated)
            returned_types = {c["case_type"] for c in clear_res.cases}
            self.assertNotIn(ABSTENTION_CASE_TYPE, returned_types)
            self.assertIn(NEGATIVE_CASE_TYPE, returned_types)

    def test_case_store_validates_new_types_and_split(self) -> None:
        """验证 CaseStore.from_json 兼容负样本与拒答新类型，并拦截非法类型或非训练集样本。"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            valid_file = tmp_path / "valid_cases.json"
            valid_file.write_text(
                json.dumps(
                    {
                        "schema_version": "case_prototypes_v3",
                        "cases": [
                            {
                                "case_id": "CN01",
                                "source_sample_id": "neg_1",
                                "split": "train",
                                "region_id": "Loess",
                                "case_type": NEGATIVE_CASE_TYPE,
                                "summary_text": "无滑坡示范",
                                "physical_vector": [0.1] * 8,
                                "visual_vector": [0.1] * 20,
                            },
                            {
                                "case_id": "CA01",
                                "source_sample_id": "abs_1",
                                "split": "train",
                                "region_id": "SiC",
                                "case_type": ABSTENTION_CASE_TYPE,
                                "summary_text": "拒答示范",
                                "physical_vector": [0.1] * 8,
                                "visual_vector": [0.1] * 20,
                            },
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            loaded = CaseStore.from_json(valid_file)
            self.assertEqual(len(loaded.cases), 2)

            invalid_type_file = tmp_path / "bad_type.json"
            invalid_type_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "case_id": "CX01",
                                "split": "train",
                                "case_type": "unknown_type",
                                "summary_text": "非法类型",
                                "physical_vector": [0.1] * 8,
                                "visual_vector": [0.1] * 20,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                CaseStore.from_json(invalid_type_file)

            non_train_file = tmp_path / "bad_split.json"
            non_train_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "case_id": "CX02",
                                "split": "test",
                                "case_type": NEGATIVE_CASE_TYPE,
                                "summary_text": "泄漏测试集",
                                "physical_vector": [0.1] * 8,
                                "visual_vector": [0.1] * 20,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                CaseStore.from_json(non_train_file)

    def test_evaluation_metrics_locked_and_abstention(self) -> None:
        """验证评测模块严格仅含 mIoU/F1（无边缘指标），且 Fact P/R 与 Abstention F1 准确。"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            mask_one = np.zeros((16, 16), dtype=np.uint8)
            mask_one[2:8, 2:8] = 255
            mask_empty = np.zeros((16, 16), dtype=np.uint8)
            valid_full = np.full((16, 16), 255, dtype=np.uint8)
            Image.fromarray(mask_one).save(tmp_path / "gt1.png")
            Image.fromarray(mask_one).save(tmp_path / "pred1.png")
            Image.fromarray(mask_empty).save(tmp_path / "empty.png")
            Image.fromarray(valid_full).save(tmp_path / "valid.png")

            samples = [
                {
                    "id": "s_reg",
                    "region_id": "SiC",
                    "scene_type": "regular",
                    "is_negative": False,
                    "should_abstain": False,
                    "mask": str(tmp_path / "gt1.png"),
                    "valid": str(tmp_path / "valid.png"),
                    "gt_facts": {
                        "morphology": ["位置：图像左上部", "呈连续分布", "浅褐色裸露土体"],
                        "environment": ["周边未见明显人工设施"],
                        "evidence_sources": ["optical", "dem"],
                    },
                },
                {
                    "id": "s_abs",
                    "region_id": "XiZ",
                    "scene_type": "evidence_insufficient",
                    "is_negative": False,
                    "should_abstain": True,
                    "mask": str(tmp_path / "gt1.png"),
                    "valid": str(tmp_path / "valid.png"),
                    "gt_facts": {
                        "morphology": ["受遮挡无法判定"],
                        "environment": ["无法辨认"],
                        "evidence_sources": ["optical"],
                    },
                },
            ]
            preds = [
                {
                    "id": "s_reg",
                    "pred_mask_path": str(tmp_path / "pred1.png"),
                    "raw_answer": "[判断状态] 可判断：检测到滑坡\n[形态部位] 滑坡位于图像左上部，呈连续分布，见浅褐色裸露土体。\n[周边环境] 周边未见明显人工设施。\n[证据依据] 光学与DEM一致。\n[定位区域] <bbox>[125, 125, 500, 500]</bbox><|mask|>",
                    "mask_count": 1,
                    "prompt_tokens": 300,
                    "generated_tokens": 80,
                    "seconds": 1.2,
                },
                {
                    "id": "s_abs",
                    "pred_mask_path": str(tmp_path / "empty.png"),
                    "raw_answer": "[判断状态] 无法判断（证据不足）\n[形态部位] 图像存在严重遮挡与失相干，无法判断。\n[周边环境] 无法辨认。\n[证据依据] 光学遮挡且InSAR失相干。\n[定位区域] 无",
                    "mask_count": 0,
                    "prompt_tokens": 320,
                    "generated_tokens": 60,
                    "seconds": 1.0,
                },
            ]
            summary = evaluate_prediction_cache(samples, preds)
            self.assertEqual(summary["segmentation"]["regular"]["mIoU"]["mean"], 1.0)
            self.assertEqual(summary["segmentation"]["regular"]["F1"]["mean"], 1.0)
            self.assertEqual(summary["reasoning"]["abstention"]["f1"], 1.0)
            self.assertGreaterEqual(summary["reasoning"]["fact_f1"]["mean"], 0.75)
            seg_keys = json.dumps(summary["segmentation"]).lower()
            for forbidden_metric in ("boundary", "edge", "bf1", "hausdorff"):
                self.assertNotIn(forbidden_metric, seg_keys)

    def test_hallucination_detection_and_prompt_composition(self) -> None:
        parsed = parse_structured_answer(
            "[判断状态] 可判断：检测到滑坡\n[形态部位] 暴雨诱发滑坡，速率达35 mm/yr，属高风险。\n[周边环境] 无",
            mask_count=1,
            predicted_pixels=50,
        )
        _facts, hallucinations = extract_canonical_facts_from_text(parsed["cleaned_text"], parsed=parsed)
        self.assertGreaterEqual(len(hallucinations), 3)
        prompt_text, prompt_meta = compose_rag_prompt(
            physical_summary="测试物理摘要",
            retrieved_rules=[{"rule_id": "R1", "title": "测试", "rule_text": "内容"}],
            retrieved_cases=[{"case_id": "C1", "case_type": "常规", "summary_text": "摘要"}],
            use_phys_summary=True,
            use_rule_rag=True,
            use_case_rag=True,
        )
        self.assertIn("【显式物理统计摘要】", prompt_text)
        self.assertIn("【检索到的地学解译规则】", prompt_text)
        self.assertIn("【相似典型案例原型", prompt_text)
        self.assertEqual(prompt_meta["n_rules"], 1)
        self.assertEqual(prompt_meta["n_cases"], 1)

    def test_missing_modality_clear_optical_rag_compatibility(self) -> None:
        """验证缺失DEM/InSAR的清晰光学场景不误触发硬拒答且不混入拒答原型，而重度遮挡时正确触发硬拒答。"""
        rules_path = ROOT / "datasets/formal_benchmark_v2/rag/rules.json"
        cases_path = ROOT / "datasets/formal_benchmark_v2/rag/cases.json"
        self.assertTrue(rules_path.exists(), f"缺少正式规则库: {rules_path}")
        self.assertTrue(cases_path.exists(), f"缺少正式案例库: {cases_path}")
        rule_store = RuleStore.from_json(rules_path)
        case_store = CaseStore.from_json(cases_path)
        retriever = BimodalRetriever(rule_store=rule_store, case_store=case_store, repo_root=ROOT)

        rng = np.random.default_rng(2026)
        clear_rgb = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
        clear_stats = compute_physical_stats_from_arrays(clear_rgb, dem=None, insar=None)
        self.assertFalse(clear_stats["optical_occluded"])
        self.assertTrue(clear_stats["insar_decorrelated"])

        occluded_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        occluded_rgb[:10, :10, :] = 120
        occluded_valid = np.zeros((64, 64), dtype=bool)
        occluded_valid[:10, :10] = True
        occluded_stats = compute_physical_stats_from_arrays(
            occluded_rgb, dem=None, insar=None, optical_valid=occluded_valid
        )
        self.assertTrue(occluded_stats["optical_occluded"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            clear_img = Path(tmp_dir) / "clear_rgb.png"
            occluded_img = Path(tmp_dir) / "occluded_rgb.png"
            Image.fromarray(clear_rgb).save(clear_img)
            Image.fromarray(occluded_rgb).save(occluded_img)

            # 旧库缺范围，不能再要求强制塞入两条未知范围的案例。
            clear_res = retriever.retrieve(clear_stats,[clear_img],use_rule_rag=True,use_case_rag=True,
                                           preliminary_probability=.5, query_footprint=[80,20,81,21])
            self.assertFalse(clear_res.abstention_gated)
            self.assertNotIn("R13_ARTIFACT_DECORR_EXCLUSION",[r["rule_id"] for r in clear_res.rules])
            self.assertEqual(clear_res.cases,[])
            self.assertTrue(clear_res.rules)
            occluded_res = retriever.retrieve(occluded_stats,[occluded_img],use_rule_rag=True,use_case_rag=True)
            self.assertTrue(occluded_res.abstention_gated)
            self.assertEqual(occluded_res.abstention_type,"quality_occlusion")
            self.assertTrue(all(c["case_type"]==ABSTENTION_CASE_TYPE for c in occluded_res.cases))

    def test_formal_benchmark_v2_assets_on_disk(self) -> None:
        """核查 formal_benchmark_v2 落盘双库、物理摘要、补充切片、冻结基准与隔离审计契约。"""
        formal_dir = ROOT / "datasets/formal_benchmark_v2"
        candidates_path = formal_dir / "formal_candidates.jsonl"
        rules_path = formal_dir / "rag/rules.json"
        cases_path = formal_dir / "rag/cases.json"
        benchmark_path = formal_dir / "benchmark.json"
        audit_path = formal_dir / "leakage_audit.json"
        supplement_path = formal_dir / "train_neg_abstain_supplement.jsonl"
        meta_path = formal_dir / "meta.json"

        self.assertTrue(candidates_path.exists())
        candidates = jsonlines(candidates_path)
        self.assertGreater(len(candidates), 0)
        stats, summary_text = extract_physical_summary(candidates[0])
        self.assertIn("mean_slope_deg", stats)
        self.assertGreater(len(summary_text), 20)

        raw_rules_text = rules_path.read_text(encoding="utf-8")
        self.assertNotIn("mm/yr", raw_rules_text.lower())
        rule_store = RuleStore.from_json(rules_path)
        self.assertGreaterEqual(len(rule_store.rules), 25)
        for card in rule_store.rules:
            self.assertTrue(bool(card.source_pdf.strip()), f"规则 {card.rule_id} 缺少 source_pdf")

        meta_data = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        case_store = CaseStore.from_json(cases_path)
        self.assertGreater(len(case_store.cases), 0)
        types_present = {case.case_type for case in case_store.cases}
        if int(meta_data.get("train_negative_pool_count", 0)) > 0:
            self.assertIn(NEGATIVE_CASE_TYPE, types_present)
        else:
            pass
        self.assertIn(ABSTENTION_CASE_TYPE, types_present)
        self.assertTrue(all(case.split == "train" for case in case_store.cases))

        bm_data = json.loads(benchmark_path.read_text(encoding="utf-8"))
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(bm_data.get("schema_version"), "formal_benchmark_v2")
        self.assertEqual(bm_data.get("n_total"), len(bm_data.get("samples", [])))
        self.assertEqual(bm_data.get("n_total"), len(candidates))
        self.assertTrue(all(bool(str(s.get("scene_type", "")).strip()) for s in bm_data.get("samples", [])))
        self.assertTrue(bm_data.get("spatial_isolation_verified"))
        self.assertEqual(audit_data.get("leaks_found"), 0)

        supplement_rows = jsonlines(supplement_path)
        self.assertGreater(len(supplement_rows), 0)
        if "train_supplement_count" in meta_data:
            self.assertEqual(len(supplement_rows), int(meta_data["train_supplement_count"]))
        else:
            pass
        self.assertTrue(all(row.get("split") == "train" for row in supplement_rows))


    def test_demo_identity_coverage(self):
        from xiaomi_lens.rag.isolation import ExclusionIndex
        protected = ExclusionIndex([{"phash":"e7e6061c3cf1c26c"}])
        self.assertEqual(protected.conflict({"phash":0xe7e6061c3cf1c26d}),"phash近重复")
        self.assertFalse(protected.conflict({"phash":"0000000000000000"}))

    def test_r05_r06_actual_scope_and_trigger(self) -> None:
        from xiaomi_lens.rag.observations import Layer, observe, QUESTION
        from xiaomi_lens.rag.retriever import is_evidence_insufficient_stats
        rgb = np.random.default_rng(8).integers(10,240,(24,24,3),dtype="uint8")
        ok = np.ones(rgb.shape[:2],bool)
        state = observe({"RGB":Layer(values=rgb,valid_mask=ok),
                         "DEM":Layer(values=np.ones_like(ok),valid_mask=~ok,unit="m")})
        self.assertEqual(state.stats["optical_valid_ratio"],1.)
        self.assertNotIn("坡度",state.summary)
        self.assertFalse(is_evidence_insufficient_stats({**state.stats,"valid_pixel_ratio":0}))
        self.assertEqual(state.issues(QUESTION),{"InSAR":"modality_overreach"})
        self.assertEqual(state.issues("坡度"),{"DEM":"quality_occlusion"})
        optical = RuleCard("safe","optical_morphology","形态","观察亮斑")
        banned = dataclasses.replace(optical,rule_id="dem",rule_text="禁用",priority=100,required_modalities=("DEM",))
        wrong = dataclasses.replace(optical,rule_id="wrong",priority=200,hazard_types=("flood",))
        good = CasePrototype("ok","train_1","train","area","regular","类比",[1]*8,[.2]*20,
                             [97,24,98,25],"i","o",30)
        bad = dataclasses.replace(good,case_id="bad",required_modalities=("InSAR",))
        forged = dataclasses.replace(good,case_id="same",source_sample_id="self")
        ret = BimodalRetriever(RuleStore([wrong,banned,optical]),CaseStore([bad,forged,good]))
        def query(p,**kw):
            return ret.retrieve(state.stats,[],use_rule_rag=True,use_case_rag=True,
                query_visual=[.2]*20,query_id="self",question=QUESTION,top_k_cases=1,top_k_rules=1,
                query_footprint=[80,25,81,26],preliminary_probability=p,**kw)
        for p in (.98,None):
            self.assertEqual(query(p).cases,[])
        result = query(.5)
        self.assertEqual([x["rule_id"] for x in result.rules],["safe"])
        self.assertEqual([x["case_id"] for x in result.cases],["ok"])
        self.assertEqual(result.abstention_type,"modality_overreach")
        self.assertEqual(result.filtered_leakage_count,1)
        self.assertFalse(query(.99,auxiliary_probability=.1,matched_calibration=True).cases)
        conflict = query(.99,available_modalities=["RGB","DEM"],quantitative=["DEM"],
                         auxiliary_probability=.1,matched_calibration=True)
        self.assertEqual(conflict.trace["trigger"],"conflict")
        self.assertEqual(len(conflict.cases),1)
        self.assertEqual(BimodalRetriever().retrieve({},[],use_case_rag=True).cases,[])

    def test_studio_v4_figure_table_and_rejections(self) -> None:
        from xiaomi_lens.rag.knowledge import load_pack
        from xiaomi_lens.rag.observations import file_sha
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            rgb=root/"test.png"
            Image.new("RGB",(16,16),(120,40,80)).save(rgb)
            image=file_sha(rgb)+".png"
            rgb.rename(root/image)
            parent=dict(rule_id="1",route_reviewed=True,source_pdf="book.pdf",source_section_or_page="12",
                        title="图例",rule_text="外形",required_modalities=["RGB"],hazard_types=["landslide"],
                        figure_examples=[dict(figure_id="f",verified=True,modality="DEM",asset_rel_path=image,
                                              caption="地形图",visual_cues="高差")],
                        structured_tables=[dict(table_id="t",verified=True,title="表",linearized_text="范围",
                                                rows=[[1,2]],units="m",exceptions="无效区")])
            chunks=[dict(chunk_id="rule/1"+suffix,chunk_type=kind,text_payload=text,source_ref="book.pdf",
                         verified=True,source_page="12",required_modalities=["RGB"],hazard_types=["landslide"],
                         image_paths=paths) for suffix,kind,text,paths in [
                             ("","rule_text","图例\n外形",[]),("/figure/f","rule_figure","图例\n地形图\n高差",[image]),
                             ("/table/t","rule_table","表\n范围",[])]]
            audit={"leaks_found":0}
            for key,obj in {"rules":{"rules":[parent]},"cases":{"cases":[]},"leakage_audit":audit}.items():
                (root/f"{key}.json").write_text(json.dumps(obj))
            def build(page):
                chunks[0]["source_page"]=page
                (root/"multimodal_chunks.jsonl").write_text("".join(json.dumps(x)+"\n" for x in chunks))
                manifest=dict(schema="studio_knowledge_v4",pack_tier="official",test_only=False,
                              all_assets_present=True,leakage=audit,chunks=3,cases=0,rules=1,assets=1,
                              sha256={p.name:file_sha(p) for p in root.iterdir() if p.name!="knowledge_manifest.json"})
                (root/"knowledge_manifest.json").write_text(json.dumps(manifest))
            build("12")
            rules,cases=load_pack(root)
            result=BimodalRetriever(rules,cases).retrieve({},[root/image],use_rule_rag=True,
                                                        available_modalities=("RGB","DEM"))
            self.assertTrue(any(r.get("visual_similarity",0)>.9 for r in result.rules))
            self.assertNotIn("地形图",str(rules.retrieve({})))
            self.assertIn("无效区",str(result.rules))
            build("13")
            with self.assertRaises(ValueError):
                load_pack(root)
            build("12")
            (root/image).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                load_pack(root)


if __name__ == "__main__":
    unittest.main()
