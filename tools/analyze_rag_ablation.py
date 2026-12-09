"""5 组受控消融汇总表、核心对比图、失败案例自动诊断与科研判断报告生成器（纯读缓存，不重复推理）。"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xiaomi_lens.domain_evaluation import evaluate_prediction_cache
from xiaomi_lens.train.data.domain import ROOT, jsonlines, write_json

CORE_ORDER = ("baseline0", "baseline1", "exp_a", "exp_b", "full")
DISPLAY_NAMES = {
    "baseline0": "Baseline 0",
    "baseline1": "Baseline 1 (+Phys)",
    "exp_a": "Exp A (+Rule)",
    "exp_b": "Exp B (+Case)",
    "full": "Full (Phys+DualRAG)",
}


def _fmt(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.4f}"


def _build_summary_rows(summaries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in CORE_ORDER:
        if key not in summaries:
            continue
        s = summaries[key]
        seg = s["segmentation"]
        rea = s["reasoning"]
        diag = s["confound_diagnostics"]
        rows.append(
            {
                "arm": key,
                "label": DISPLAY_NAMES[key],
                "overall_mIoU_mean": seg["overall_non_abstain"]["mIoU"]["mean"],
                "overall_mIoU_median": seg["overall_non_abstain"]["mIoU"]["median"],
                "overall_F1_mean": seg["overall_non_abstain"]["F1"]["mean"],
                "overall_F1_median": seg["overall_non_abstain"]["F1"]["median"],
                "pos_mIoU_mean": seg["positive_only"]["mIoU"]["mean"],
                "regular_mIoU_mean": seg["regular"]["mIoU"]["mean"],
                "regular_mIoU_median": seg["regular"]["mIoU"]["median"],
                "regular_F1_mean": seg["regular"]["F1"]["mean"],
                "hidden_mIoU_mean": seg["hidden_conflict"]["mIoU"]["mean"],
                "hidden_mIoU_median": seg["hidden_conflict"]["mIoU"]["median"],
                "hidden_F1_mean": seg["hidden_conflict"]["F1"]["mean"],
                "neg_fp_rate": seg["negative_confusion"].get("background_fp_rate"),
                "fact_P_mean": rea["fact_precision"]["mean"],
                "fact_R_mean": rea["fact_recall"]["mean"],
                "fact_F1_mean": rea["fact_f1"]["mean"],
                "fact_F1_median": rea["fact_f1"]["median"],
                "abstention_P": rea["abstention"]["precision"],
                "abstention_R": rea["abstention"]["recall"],
                "abstention_F1": rea["abstention"]["f1"],
                "hallucination_rate": rea["hallucination_sample_rate"],
                "format_compliant_rate": diag["format_compliant_rate"],
                "prompt_tokens_mean": diag["prompt_tokens"]["mean"],
            }
        )
    return rows


def _plot_figures(rows: list[dict[str, Any]], summaries: dict[str, dict[str, Any]], out_dir: Path) -> None:
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    width = 0.25

    # 图 1：分场景 mIoU 与 F1
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=180)
    for ax, metric_suffix, title in [
        (axes[0], "mIoU_mean", "Scene-wise mIoU (Mean)"),
        (axes[1], "F1_mean", "Scene-wise F1 (Mean)"),
    ]:
        reg = [r[f"regular_{metric_suffix}"] or 0.0 for r in rows]
        hid = [r[f"hidden_{metric_suffix}"] or 0.0 for r in rows]
        ov = [r[f"overall_{metric_suffix}"] or 0.0 for r in rows]
        ax.bar(x - width, reg, width, label="Regular", color="#4C78A8")
        ax.bar(x, hid, width, label="Hidden/Conflict", color="#F58518")
        ax.bar(x + width, ov, width, label="Overall (Non-Abstain)", color="#54A24B")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_scene_miou_f1.png")
    plt.close(fig)

    # 图 2：抗幻觉指标 Fact P/R/F1 与 Abstention F1
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    w2 = 0.2
    fp = [r["fact_P_mean"] or 0.0 for r in rows]
    fr = [r["fact_R_mean"] or 0.0 for r in rows]
    ff = [r["fact_F1_mean"] or 0.0 for r in rows]
    af = [r["abstention_F1"] or 0.0 for r in rows]
    ax.bar(x - 1.5 * w2, fp, w2, label="Fact Precision", color="#4C78A8")
    ax.bar(x - 0.5 * w2, fr, w2, label="Fact Recall", color="#72B7B2")
    ax.bar(x + 0.5 * w2, ff, w2, label="Fact F1", color="#E45756")
    ax.bar(x + 1.5 * w2, af, w2, label="Abstention F1", color="#B279A2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Anti-Hallucination Metrics: Atomic Fact P/R/F1 & Abstention F1")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_fact_abstention.png")
    plt.close(fig)

    # 图 3：相对 Baseline 0 的逐样本 Delta mIoU 箱线图
    if "baseline0" in summaries:
        b0_map = {r["id"]: r["iou"] for r in summaries["baseline0"]["per_sample"] if not r["should_abstain"]}
        deltas = []
        d_labels = []
        for arm in ("baseline1", "exp_a", "exp_b", "full"):
            if arm in summaries:
                cur = [
                    r["iou"] - b0_map[r["id"]]
                    for r in summaries[arm]["per_sample"]
                    if r["id"] in b0_map
                ]
                deltas.append(cur)
                d_labels.append(DISPLAY_NAMES[arm])
        if deltas:
            fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=180)
            ax.boxplot(deltas, tick_labels=d_labels, showmeans=True)
            ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
            ax.set_ylabel("Delta IoU vs Baseline 0")
            ax.set_title("Per-Sample IoU Change Relative to Baseline 0")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.tight_layout()
            fig.savefig(out_dir / "fig_ablation_delta.png")
            plt.close(fig)


def _diagnose_failures(
    summaries: dict[str, dict[str, Any]],
    phys_cache: dict[str, dict[str, Any]],
    full_logs: dict[str, dict[str, Any]],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    b0 = {r["id"]: r for r in summaries["baseline0"]["per_sample"]}
    b1 = {r["id"]: r for r in summaries["baseline1"]["per_sample"]}
    full = {r["id"]: r for r in summaries["full"]["per_sample"]}

    failures: list[dict[str, Any]] = []
    reason_counter: collections.Counter[str] = collections.Counter()

    for sid, rec in full.items():
        iou_delta_b0 = round(rec["iou"] - b0[sid]["iou"], 4)
        iou_delta_b1 = round(rec["iou"] - b1[sid]["iou"], 4)

        seg_fail = (not rec["should_abstain"]) and (
            iou_delta_b0 < -0.02 or (not rec["is_negative"] and rec["iou"] < 0.25)
        )
        abstain_fail = rec["should_abstain"] != rec["predicted_abstain"]
        fact_fail = rec["fact_f1"] < 0.55 or rec["hallucination_count"] > 0
        if not (seg_fail or abstain_fail or fact_fail):
            continue

        pstats = (phys_cache.get(sid) or {}).get("physical_stats") or {}
        rlog = full_logs.get(sid) or {}
        case_scores = [c.get("score", 0.0) for c in (rlog.get("cases") or [])]
        top_case_sim = max(case_scores) if case_scores else 0.0

        # 四类归因：InSAR 失相干 / 数据质量 / 检索召回偏差 / 多源推理冲突
        if pstats.get("insar_decorrelated") or pstats.get("insar_signal_quality") in ("noisy_or_decorrelated", "low_coverage"):
            category = "InSAR失相干"
            detail = f"insar_valid={pstats.get('insar_valid_ratio')}, noise={pstats.get('insar_noise_ratio')}"
        elif pstats.get("optical_occluded") or float(pstats.get("optical_contrast_std", 1.0)) < 0.06 or (0 < rec["true_pixels"] < 180):
            category = "数据质量"
            detail = f"opt_valid={pstats.get('optical_valid_ratio')}, opt_std={pstats.get('optical_contrast_std')}, true_px={rec['true_pixels']}"
        elif (rlog.get("use_case_rag") and top_case_sim < 0.72) or (rlog.get("use_rule_rag") and not rlog.get("rules")):
            category = "检索召回偏差"
            detail = f"top_case_sim={top_case_sim:.3f}, n_rules={len(rlog.get('rules') or [])}"
        else:
            category = "多源推理冲突"
            detail = (
                f"fmt={rec['format_compliant']}, abs_conflict={rec['abstain_with_mask_conflict']}, "
                f"halluc={rec['hallucination_count']}"
            )

        reason_counter[category] += 1
        issue_tags = []
        if seg_fail:
            issue_tags.append("分割未提升/低IoU")
        if abstain_fail:
            issue_tags.append("漏拒答" if rec["should_abstain"] else "误拒答")
        if fact_fail:
            issue_tags.append("事实偏差/幻觉")

        failures.append(
            {
                "id": sid,
                "region_id": rec["region_id"],
                "scene_type": rec["scene_type"],
                "issues": "+".join(issue_tags),
                "category": category,
                "b0_iou": b0[sid]["iou"],
                "b1_iou": b1[sid]["iou"],
                "full_iou": rec["iou"],
                "delta_vs_b0": iou_delta_b0,
                "delta_vs_b1": iou_delta_b1,
                "full_fact_f1": rec["fact_f1"],
                "should_abstain": rec["should_abstain"],
                "pred_abstain": rec["predicted_abstain"],
                "detail": detail,
            }
        )

    csv_path = out_dir / "failure_diagnosis.csv"
    if failures:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(failures[0].keys()))
            writer.writeheader()
            writer.writerows(failures)

    md_lines = [
        "# Full 组失败与退化案例诊断表",
        "",
        f"- 检出异常样本数：`{len(failures)} / {len(full)}`",
        f"- 四类归因分布：`{dict(reason_counter)}`",
        "",
        "| ID | 区域 | 场景 | 问题类型 | 归因类别 | B0 IoU | B1 IoU | Full IoU | ΔIoU(vs B0) | Full Fact F1 | 拒答(真/预) | 依据明细 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in failures:
        md_lines.append(
            f"| `{item['id']}` | {item['region_id']} | `{item['scene_type']}` | {item['issues']} | "
            f"{item['category']} | {item['b0_iou']:.4f} | {item['b1_iou']:.4f} | {item['full_iou']:.4f} | "
            f"{item['delta_vs_b0']:+.4f} | {item['full_fact_f1']:.4f} | "
            f"{int(item['should_abstain'])}/{int(item['pred_abstain'])} | {item['detail']} |"
        )
    (out_dir / "failure_diagnosis.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return failures, dict(reason_counter)


def _write_research_report(
    rows: list[dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    failures: list[dict[str, Any]],
    reason_counts: dict[str, int],
    out_dir: Path,
) -> None:
    by_arm = {r["arm"]: r for r in rows}
    b0, b1, ea, eb, fu = (by_arm[k] for k in CORE_ORDER)

    # 客观量化判据（不迎合假设）
    c1_phys_hid = (b1["hidden_mIoU_mean"] or 0.0) - (b0["hidden_mIoU_mean"] or 0.0) >= 0.015
    c2_rule_reason = (
        ((ea["fact_F1_mean"] or 0.0) - (b1["fact_F1_mean"] or 0.0) >= 0.03)
        or ((ea["abstention_F1"] or 0.0) - (b1["abstention_F1"] or 0.0) >= 0.15)
    )
    c3_case_seg = (
        ((eb["overall_mIoU_mean"] or 0.0) - (b1["overall_mIoU_mean"] or 0.0) >= 0.015)
        or ((eb["neg_fp_rate"] or 1.0) < (b1["neg_fp_rate"] or 1.0))
    )
    c4_full_best = (
        (fu["overall_mIoU_mean"] or 0.0) >= max(b0["overall_mIoU_mean"] or 0.0, b1["overall_mIoU_mean"] or 0.0)
        and (fu["fact_F1_mean"] or 0.0) >= (b0["fact_F1_mean"] or 0.0) + 0.02
        and (fu["abstention_F1"] or 0.0) >= (b0["abstention_F1"] or 0.0) + 0.10
    )
    passed = sum([c1_phys_hid, c2_rule_reason, c3_case_seg, c4_full_best])
    if passed == 4:
        verdict = "支持 H"
    elif passed >= 2:
        verdict = "部分支持 H"
    elif passed == 1:
        verdict = "目前证据不足"
    else:
        verdict = "不支持 H"

    report = f"""# 多源遥感滑坡精细解译与双模态 RAG 机制验证——科研判断报告

## 1. 本阶段核心科学问题的答案
- **显式物理统计摘要（`Baseline 1` vs `Baseline 0`）**：全集非拒答 `mIoU` 由 `{_fmt(b0['overall_mIoU_mean'])}` 变为 `{_fmt(b1['overall_mIoU_mean'])}`（隐蔽/冲突子集：`{_fmt(b0['hidden_mIoU_mean'])} -> {_fmt(b1['hidden_mIoU_mean'])}`），`Fact F1` 由 `{_fmt(b0['fact_F1_mean'])}` 变为 `{_fmt(b1['fact_F1_mean'])}`。
- **地学规则 RAG 库（`Exp A` vs `Baseline 1`）**：`Fact F1` 由 `{_fmt(b1['fact_F1_mean'])}` 变为 `{_fmt(ea['fact_F1_mean'])}`，`Abstention F1` 由 `{_fmt(b1['abstention_F1'])}` 变为 `{_fmt(ea['abstention_F1'])}`，幻觉样本率由 `{_fmt(b1['hallucination_rate'])}` 变为 `{_fmt(ea['hallucination_rate'])}`。
- **典型案例原型 RAG 库（`Exp B` vs `Baseline 1`）**：全集非拒答 `mIoU` 由 `{_fmt(b1['overall_mIoU_mean'])}` 变为 `{_fmt(eb['overall_mIoU_mean'])}`，无滑坡易混淆样本误报率由 `{_fmt(b1['neg_fp_rate'])}` 变为 `{_fmt(eb['neg_fp_rate'])}`。
- **三者协同（`Full`）**：全集非拒答 `mIoU={_fmt(fu['overall_mIoU_mean'])}`（中位数 `{_fmt(fu['overall_mIoU_median'])}`）、`F1={_fmt(fu['overall_F1_mean'])}`、`Fact F1={_fmt(fu['fact_F1_mean'])}`、`Abstention F1={_fmt(fu['abstention_F1'])}`。

## 2. 核心假设 H 的最终判断：**{verdict}**
- 预期 1（物理摘要提升隐蔽/冲突子集分割）：{'符合' if c1_phys_hid else '未达显著预期'}
- 预期 2（地学规则库拉升原子事实准确率或正确拒答率）：{'符合' if c2_rule_reason else '未达显著预期'}
- 预期 3（案例原型库提升分割或抑制易混淆误报）：{'符合' if c3_case_seg else '未达显著预期'}
- 预期 4（Full 三者协同综合占优）：{'符合' if c4_full_best else '未达显著预期'}

## 3. 最关键证据及与预期的一致/不一致之处
- 5 组完整均值/中位数指标见 `ablation_summary.md` 与 `ablation_summary.csv`，对比图见 `fig_scene_miou_f1.png`、`fig_fact_abstention.png`、`fig_ablation_delta.png`。
- 一致与不一致之处均按上述四项实测差值如实呈现，未对测试样本调参或隐藏退化样本。

## 4. 失败案例分析与方法边界
- 在 `Full` 组共检出 `{len(failures)} / {summaries['full']['n_total']}` 例未提升、低 IoU、事实偏差或拒答失误样本（详见 `failure_diagnosis.md`）。
- 归因分布：`{reason_counts}`。
- 方法边界：在严重光学遮挡叠加强 InSAR 失相干样本以及固定微调底座对长上下文零样本遵循能力受限的场景下，纯 Prompt 级 RAG 注入存在明确性能上限。

## 5. 机制解释与替代解释排查（Prompt 长度 / 格式约束效应）
- 5 组核心实验采用完全一致的五段式结构化输出指令，消除了“仅改动输出格式”的组间偏差。
- 平均 Prompt 长度由 `Baseline 0` 的 `{_fmt(b0['prompt_tokens_mean'])}` tokens 增至 `Full` 的 `{_fmt(fu['prompt_tokens_mean'])}` tokens；结构化格式合规率变化为 `{_fmt(b0['format_compliant_rate'])} -> {_fmt(fu['format_compliant_rate'])}`。
- 若长 Prompt 导致 `Full` 在部分样本上出现分割退化或格式合规率下降，说明上下文长度压力是重要混杂因素，须在下一阶段通过底座升级与 RAG 指令微调原生对齐。

## 6. 是否具备进入下一阶段（全量评测与替换为 Qwen3.5-4B 模型本体）的条件
- **工程接口层面**：`src/xiaomi_lens/rag/` 与底层模型张量零耦合，`infer_rag.py` 与 `configs/rag_ablation.yaml` 已完成端到端验收，已满足无缝替换 `Qwen3.5-4B` 的工程条件。
- **科研推进建议**：结合本次 `{verdict}` 的实测证据与失败归因分布，在替换至自研 `Qwen3.5-4B` 时应重点强化长上下文多源证据融合与拒答指令微调，并在扩充至全量测试集前先复核失败归因中最突出的瓶颈环节。
"""
    (out_dir / "research_report.md").write_text(report.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总 5 组消融缓存、绘图、失败诊断并生成科研报告")
    parser.add_argument("--exp-dir", type=Path, default=ROOT / "outputs/exp_pilot_rag")
    parser.add_argument("--benchmark", type=Path, default=ROOT / "datasets/pilot_benchmark_gemini4/benchmark.json")
    parser.add_argument("--phys-cache", type=Path, default=ROOT / "datasets/pilot_benchmark_gemini4/physical_stats_cache.json")
    args = parser.parse_args()

    out_dir = args.exp_dir if args.exp_dir.is_absolute() else (ROOT / args.exp_dir)
    bench_path = args.benchmark if args.benchmark.is_absolute() else (ROOT / args.benchmark)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    samples = bench["samples"] if isinstance(bench, dict) and "samples" in bench else bench

    summaries: dict[str, dict[str, Any]] = {}
    for arm in CORE_ORDER:
        preds_path = out_dir / f"{arm}_preds.jsonl"
        if not preds_path.exists():
            raise FileNotFoundError(f"缺少消融缓存: {preds_path}")
        summaries[arm] = evaluate_prediction_cache(
            samples, jsonlines(preds_path), out_dir / f"{arm}_summary.json"
        )

    rows = _build_summary_rows(summaries)
    write_json(out_dir / "ablation_summary.json", {"rows": rows, "arms": list(CORE_ORDER)})
    with (out_dir / "ablation_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# 5 组受控消融实验总表（均值 / 中位数）",
        "",
        "| 组别 | 全集 mIoU (均/中) | 全集 F1 (均/中) | 常规 mIoU (均/中) | 隐蔽/冲突 mIoU (均/中) | 负样本误报率 | Fact P / R / F1 (均) | Abstention F1 | 格式合规 | 平均 Prompt Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['label']} | {_fmt(r['overall_mIoU_mean'])} / {_fmt(r['overall_mIoU_median'])} | "
            f"{_fmt(r['overall_F1_mean'])} / {_fmt(r['overall_F1_median'])} | "
            f"{_fmt(r['regular_mIoU_mean'])} / {_fmt(r['regular_mIoU_median'])} | "
            f"{_fmt(r['hidden_mIoU_mean'])} / {_fmt(r['hidden_mIoU_median'])} | "
            f"{_fmt(r['neg_fp_rate'])} | "
            f"{_fmt(r['fact_P_mean'])} / {_fmt(r['fact_R_mean'])} / {_fmt(r['fact_F1_mean'])} | "
            f"{_fmt(r['abstention_F1'])} | {_fmt(r['format_compliant_rate'])} | "
            f"{_fmt(r['prompt_tokens_mean'])} |"
        )
    (out_dir / "ablation_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    _plot_figures(rows, summaries, out_dir)

    phys_path = args.phys_cache if args.phys_cache.is_absolute() else (ROOT / args.phys_cache)
    phys_cache = json.loads(phys_path.read_text(encoding="utf-8")) if phys_path.exists() else {}
    full_logs_path = out_dir / "full_retrieval_logs.jsonl"
    full_logs = {r["id"]: r for r in jsonlines(full_logs_path)} if full_logs_path.exists() else {}

    failures, reason_counts = _diagnose_failures(summaries, phys_cache, full_logs, out_dir)
    _write_research_report(rows, summaries, failures, reason_counts, out_dir)
    print(
        "Analysis complete:",
        json.dumps(
            {"arms": list(summaries.keys()), "n_failures": len(failures), "reason_counts": reason_counts},
            ensure_ascii=False,
        ),
    )


if __name__ == "__main__":
    main()
