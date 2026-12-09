"""多源遥感滑坡双模态 RAG 框架纯 CPU 自动化自检：零耦合、防泄漏、物理摘要与评测红线。"""

from __future__ import annotations

import ast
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
from xiaomi_lens.rag import BimodalRetriever, CasePrototype, CaseStore, RuleCard, RuleStore
from xiaomi_lens.train.data.domain import (
    ROOT,
    compute_physical_stats_from_arrays,
    extract_physical_summary,
    format_physical_summary,
    jsonlines,
)


class RagFrameworkChecks(unittest.TestCase):
    def test_zero_model_coupling_in_rag_package(self):
        """解耦红线：src/xiaomi_lens/rag/*.py 严禁导入 torch/transformers/peft/model。"""
        forbidden = {"torch", "transformers", "peft", "xiaomi_lens.model", "xiaomi_lens.domain_runtime"}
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
                    mod = node.module or ""
                    for bad in forbidden:
                        self.assertFalse(
                            mod == bad or mod.startswith(bad + "."),
                            f"{path.name} 违规 from-导入 {mod}",
                        )

    def test_physical_summary_honest_units_and_decorrelation(self):
        """验证 DEM 坡度/高差与 InSAR 失相干噪声代理计算，且绝不编造 mm/yr。"""
        h, w = 64, 64
        rgb = np.full((h, w, 3), 120.0, dtype=np.float32)
        yy, _ = np.mgrid[0:h, 0:w]
        dem = 1000.0 + yy.astype(np.float32) * 5.0  # 约 26.6° 坡度（10m 像元）
        rng = np.random.default_rng(42)
        insar_noisy = rng.uniform(0.0, 255.0, size=(h, w)).astype(np.float32)
        stats = compute_physical_stats_from_arrays(rgb, dem=dem, insar=insar_noisy)
        self.assertGreater(stats["mean_slope_deg"], 20.0)
        self.assertAlmostEqual(stats["relief_m"], 315.0, delta=1.0)
        self.assertTrue(stats["insar_decorrelated"])
        summary = format_physical_summary(stats)
        self.assertIn("0-255编码相对值", summary)
        self.assertNotIn("mm/yr", summary.replace("无绝对mm/yr标定", ""))

    def test_four_layer_anti_leakage_guard(self):
        """验证样本ID、SHA256、dhash 与空间 footprint 重叠四重防泄漏过滤。"""
        c_same_id = CasePrototype("C1", "sample_A", "train", "SiC", "常规", "s1", [1.0] * 8, [1.0] * 20, [100.0, 30.0, 100.1, 30.1], "sha1", "osha1", 0b1111)
        c_overlap = CasePrototype("C2", "sample_B", "train", "SiC", "常规", "s2", [1.0] * 8, [1.0] * 20, [100.05, 30.05, 100.15, 30.15], "sha2", "osha2", 0b10101010)
        c_near_dh = CasePrototype("C3", "sample_C", "train", "XiZ", "常规", "s3", [1.0] * 8, [1.0] * 20, [90.0, 29.0, 90.1, 29.1], "sha3", "osha3", 0b1110)
        c_clean = CasePrototype("C4", "sample_D", "train", "Loess", "常规", "s4", [1.0] * 8, [1.0] * 20, [105.0, 36.0, 105.1, 36.1], "sha4", "osha4", 0b111100001111)

        store = CaseStore([c_same_id, c_overlap, c_near_dh, c_clean])
        rules = RuleStore(
            [
                RuleCard("R1", "abstention_condition", "拒答规则", "证据不足时写无法判断。", {"optical_occluded": True}, abstention_hint=True, priority=2.0),
                RuleCard("R2", "env_threat_assessment", "环境约束", "看不清人工设施时如实说明。", {}, priority=1.0),
            ]
        )
        ret = BimodalRetriever(rule_store=rules, case_store=store)
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "rgb.png"
            Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(img)
            res = ret.retrieve(
                {"optical_occluded": True, "mean_slope_deg": 25.0},
                [img],
                use_rule_rag=True,
                use_case_rag=True,
                query_id="sample_A",
                query_image_sha256="sha1",
                query_dhash=0b1111,
                query_footprint=[100.0, 30.0, 100.1, 30.1],
            )
        self.assertEqual(res.filtered_leakage_count, 3)
        self.assertEqual([c["case_id"] for c in res.cases], ["C4"])
        self.assertEqual(res.rules[0]["rule_id"], "R1")

    def test_evaluation_metrics_locked_and_abstention(self):
        """验证评测模块严格仅含 mIoU/F1（无边缘指标），且 Fact P/R 与 Abstention F1 准确。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            m1 = np.zeros((16, 16), dtype=np.uint8)
            m1[2:8, 2:8] = 255
            m0 = np.zeros((16, 16), dtype=np.uint8)
            v1 = np.full((16, 16), 255, dtype=np.uint8)
            Image.fromarray(m1).save(td_p / "gt1.png")
            Image.fromarray(m1).save(td_p / "pred1.png")
            Image.fromarray(m0).save(td_p / "empty.png")
            Image.fromarray(v1).save(td_p / "valid.png")

            samples = [
                {
                    "id": "s_reg",
                    "region_id": "SiC",
                    "scene_type": "regular",
                    "is_negative": False,
                    "should_abstain": False,
                    "mask": str(td_p / "gt1.png"),
                    "valid": str(td_p / "valid.png"),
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
                    "mask": str(td_p / "gt1.png"),
                    "valid": str(td_p / "valid.png"),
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
                    "pred_mask_path": str(td_p / "pred1.png"),
                    "raw_answer": "[判断状态] 可判断：检测到滑坡\n[形态部位] 滑坡位于图像左上部，呈连续分布，见浅褐色裸露土体。\n[周边环境] 周边未见明显人工设施。\n[证据依据] 光学与DEM一致。\n[定位区域] <bbox>[125, 125, 500, 500]</bbox><|mask|>",
                    "mask_count": 1,
                    "prompt_tokens": 300,
                    "generated_tokens": 80,
                    "seconds": 1.2,
                },
                {
                    "id": "s_abs",
                    "pred_mask_path": str(td_p / "empty.png"),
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
            # 确认严禁出现任何边缘指标键
            seg_keys = json.dumps(summary["segmentation"]).lower()
            for forbidden_metric in ("boundary", "edge", "bf1", "hausdorff"):
                self.assertNotIn(forbidden_metric, seg_keys)

    def test_hallucination_detection_and_prompt_composition(self):
        parsed = parse_structured_answer(
            "[判断状态] 可判断：检测到滑坡\n[形态部位] 暴雨诱发滑坡，速率达35 mm/yr，属高风险。\n[周边环境] 无",
            mask_count=1,
            predicted_pixels=50,
        )
        _facts, hall = extract_canonical_facts_from_text(parsed["cleaned_text"], parsed=parsed)
        self.assertGreaterEqual(len(hall), 3)
        p_text, p_meta = compose_rag_prompt(
            physical_summary="测试物理摘要",
            retrieved_rules=[{"rule_id": "R1", "title": "测试", "rule_text": "内容"}],
            retrieved_cases=[{"case_id": "C1", "case_type": "常规", "summary_text": "摘要"}],
            use_phys_summary=True,
            use_rule_rag=True,
            use_case_rag=True,
        )
        self.assertIn("【显式物理统计摘要】", p_text)
        self.assertIn("【检索到的地学解译规则】", p_text)
        self.assertIn("【相似典型案例原型", p_text)
        self.assertEqual(p_meta["n_rules"], 1)
        self.assertEqual(p_meta["n_cases"], 1)

    def test_real_pilot_candidates_and_case_store_on_disk(self):
        cand_path = ROOT / "datasets/pilot_benchmark_gemini4/pilot_candidates.jsonl"
        case_path = ROOT / "datasets/pilot_benchmark_gemini4/rag/cases.json"
        if cand_path.exists():
            cands = jsonlines(cand_path)
            self.assertEqual(len(cands), 40)
            stats, text = extract_physical_summary(cands[0])
            self.assertIn("mean_slope_deg", stats)
            self.assertTrue(len(text) > 20)
        if case_path.exists():
            cstore = CaseStore.from_json(case_path)
            self.assertGreaterEqual(len(cstore.cases), 12)


if __name__ == "__main__":
    unittest.main()
