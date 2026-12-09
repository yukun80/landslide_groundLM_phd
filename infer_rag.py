"""多源遥感滑坡精细解译与双模态 RAG 统一运行入口（单图推理 / 5 组消融缓存推理 / 纯缓存重评）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from xiaomi_lens.domain_evaluation import evaluate_prediction_cache, parse_structured_answer
from xiaomi_lens.rag import BimodalRetriever, CaseStore, RuleStore
from xiaomi_lens.train.data.domain import (
    ROOT,
    extract_physical_summary,
    jsonlines,
    write_json,
)


def _resolve(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT / p)


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _build_retriever(cfg: dict[str, Any], need_rules: bool, need_cases: bool) -> BimodalRetriever:
    r_cfg = cfg.get("retrieval", {})
    rule_store = None
    case_store = None
    if need_rules:
        rp = _resolve(cfg["rules_path"])
        if not rp or not rp.exists():
            raise FileNotFoundError(
                f"未找到地学规则库 {rp}，请先通过提示词 #2 生成人工清洗版 rules.json"
            )
        rule_store = RuleStore.from_json(rp)
    if need_cases:
        cp = _resolve(cfg["cases_path"])
        if not cp or not cp.exists():
            raise FileNotFoundError(
                f"未找到典型案例原型库 {cp}，请先运行 tools/build_case_store.py"
            )
        case_store = CaseStore.from_json(cp)
    return BimodalRetriever(
        rule_store=rule_store,
        case_store=case_store,
        weight_phys=float(r_cfg.get("weight_phys", 0.55)),
        weight_vis=float(r_cfg.get("weight_vis", 0.45)),
        repo_root=ROOT,
    )


def _load_phys_cache(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    p = _resolve(cfg.get("physical_stats_cache"))
    if not p or not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {item["id"]: item for item in raw if isinstance(item, dict) and "id" in item}
    return raw if isinstance(raw, dict) else {}


def _load_samples(cfg: dict[str, Any], benchmark_override: Path | None, use_candidates: bool) -> tuple[list[dict[str, Any]], bool]:
    bpath = _resolve(benchmark_override or cfg["benchmark_path"])
    if bpath and bpath.exists() and not use_candidates:
        data = json.loads(bpath.read_text(encoding="utf-8"))
        samples = data["samples"] if isinstance(data, dict) and "samples" in data else data
        return samples, True
    if use_candidates:
        cpath = _resolve(cfg.get("fallback_candidates_path"))
        if cpath and cpath.exists():
            return jsonlines(cpath), False
    raise FileNotFoundError(
        f"未找到校准版 Benchmark 文件 {bpath}；若仅做冒烟测试可加 --use-candidates"
    )


def run_single(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    from xiaomi_lens.domain_runtime import compose_rag_prompt, load, predict, seed_all

    preset_name = args.preset if args.preset != "all" else "full"
    preset = cfg["presets"][preset_name]
    retriever = _build_retriever(
        cfg,
        need_rules=bool(preset["use_rule_rag"]),
        need_cases=bool(preset["use_case_rag"]),
    )

    row: dict[str, Any] = {
        "id": args.sample_id or "single_input",
        "images": [str(Path(x).resolve()) for x in args.images],
        "raw_h5": str(Path(args.raw_h5).resolve()) if args.raw_h5 else None,
        "dem_tif": str(Path(args.dem_tif).resolve()) if args.dem_tif else None,
        "insar_tif": str(Path(args.insar_tif).resolve()) if args.insar_tif else None,
        "coherence_tif": str(Path(args.coherence_tif).resolve()) if args.coherence_tif else None,
    }
    phys_stats, phys_summary = extract_physical_summary(row)
    ret = retriever.retrieve(
        phys_stats,
        row["images"],
        use_rule_rag=bool(preset["use_rule_rag"]),
        use_case_rag=bool(preset["use_case_rag"]),
        top_k_rules=int(cfg["retrieval"].get("top_k_rules", 3)),
        top_k_cases=int(cfg["retrieval"].get("top_k_cases", 2)),
        query_id=row["id"],
    )
    prompt, prompt_meta = compose_rag_prompt(
        physical_summary=phys_summary,
        retrieved_rules=ret.rules,
        retrieved_cases=ret.cases,
        use_phys_summary=bool(preset["use_phys_summary"]),
        use_rule_rag=bool(preset["use_rule_rag"]),
        use_case_rag=bool(preset["use_case_rag"]),
        structured_output=bool(preset.get("structured_output", True)),
    )

    rt = cfg.get("runtime", {})
    seed_all(int(rt.get("seed", 20261209)))
    ckpt = str(_resolve(args.checkpoint or cfg["checkpoint"]))
    model, processor = load(ckpt)
    out_dir = Path(args.output).resolve()
    mask, result = predict(
        model,
        processor,
        row,
        out_dir,
        rgb_only=bool(rt.get("rgb_only", False)),
        max_tokens=int(rt.get("max_new_tokens", 320)),
        prompt=prompt,
        max_seq_len=int(rt.get("max_seq_len", 4096)),
    )
    parsed = parse_structured_answer(
        result["raw_answer"],
        mask_count=int(result["mask_count"]),
        predicted_pixels=int(mask.sum()),
    )
    report = {
        "preset": preset_name,
        "checkpoint": ckpt,
        "images": row["images"],
        "physical_stats": phys_stats,
        "physical_summary": phys_summary,
        "retrieval": ret.to_dict(),
        "prompt_meta": prompt_meta,
        "parsed_output": parsed,
        "prediction": result,
        "mask_path": str(out_dir / "mask.png"),
        "overlay_path": str(out_dir / "overlay.png"),
    }
    write_json(out_dir / "rag_report.json", report)
    print(f"=== 多源滑坡 RAG 解译结果 [{preset_name}] ===")
    print("物理摘要：" + phys_summary)
    print("模型输出：\n" + result["answer"])
    print(
        f"判断状态：{'无法判断（拒答）' if parsed['predicted_abstain'] else ('未检测到滑坡' if parsed['predicted_negative'] else '检测到滑坡')} | "
        f"掩码像元数：{int(mask.sum())} | 结构化合规：{parsed['format_compliant']}"
    )
    print("完整结果已保存至：" + str(out_dir))


def run_ablation(args: argparse.Namespace, cfg: dict[str, Any]) -> None:
    samples, has_gt_facts = _load_samples(cfg, args.benchmark, args.use_candidates)
    if args.limit is not None:
        samples = samples[: args.limit]

    out_root = _resolve(args.output or cfg["output_dir"])
    assert out_root is not None
    out_root.mkdir(parents=True, exist_ok=True)

    preset_names = (
        list(cfg.get("core_ablation_order", ["baseline0", "baseline1", "exp_a", "exp_b", "full"]))
        if args.preset == "all"
        else [p.strip() for p in args.preset.split(",") if p.strip()]
    )
    for name in preset_names:
        if name not in cfg["presets"]:
            raise ValueError(f"未知消融预设: {name}，可选: {list(cfg['presets'].keys())}")

    phys_cache = _load_phys_cache(cfg)
    model = None
    processor = None
    rt = cfg.get("runtime", {})

    if not args.eval_only:
        from xiaomi_lens.domain_runtime import compose_rag_prompt, load, predict, seed_all

        need_rules = any(cfg["presets"][n]["use_rule_rag"] for n in preset_names)
        need_cases = any(cfg["presets"][n]["use_case_rag"] for n in preset_names)
        retriever = _build_retriever(cfg, need_rules=need_rules, need_cases=need_cases)

        for pname in preset_names:
            preset = cfg["presets"][pname]
            preds_path = out_root / f"{pname}_preds.jsonl"
            logs_path = out_root / f"{pname}_retrieval_logs.jsonl"
            p_dir = out_root / pname
            p_dir.mkdir(parents=True, exist_ok=True)

            cached_preds: dict[str, dict[str, Any]] = {}
            if preds_path.exists():
                for rec in jsonlines(preds_path):
                    mpath = _resolve(rec.get("pred_mask_path"))
                    if mpath and mpath.exists():
                        cached_preds[rec["id"]] = rec

            todo = [s for s in samples if s["id"] not in cached_preds]
            if todo and model is None:
                seed_all(int(rt.get("seed", 20261209)))
                ckpt = str(_resolve(args.checkpoint or cfg["checkpoint"]))
                print(f"加载固定底座模型：{ckpt}", flush=True)
                model, processor = load(ckpt)

            for idx, sample in enumerate(todo, 1):
                sid = sample["id"]
                phys_stats, phys_summary = extract_physical_summary(sample, cache=phys_cache)
                ret = retriever.retrieve(
                    phys_stats,
                    sample["images"],
                    use_rule_rag=bool(preset["use_rule_rag"]),
                    use_case_rag=bool(preset["use_case_rag"]),
                    top_k_rules=int(cfg["retrieval"].get("top_k_rules", 3)),
                    top_k_cases=int(cfg["retrieval"].get("top_k_cases", 2)),
                    query_id=sid,
                    query_source_id=sample.get("source_sample_id"),
                    query_image_sha256=sample.get("image_sha256", ""),
                    query_optical_sha256=sample.get("optical_sha256", ""),
                    query_dhash=sample.get("dhash"),
                    query_footprint=sample.get("footprint"),
                )
                prompt, prompt_meta = compose_rag_prompt(
                    physical_summary=phys_summary,
                    retrieved_rules=ret.rules,
                    retrieved_cases=ret.cases,
                    use_phys_summary=bool(preset["use_phys_summary"]),
                    use_rule_rag=bool(preset["use_rule_rag"]),
                    use_case_rag=bool(preset["use_case_rag"]),
                    structured_output=bool(preset.get("structured_output", True)),
                )
                sample_out = p_dir / sid
                mask, result = predict(
                    model,
                    processor,
                    sample,
                    sample_out,
                    rgb_only=bool(rt.get("rgb_only", False)),
                    max_tokens=int(rt.get("max_new_tokens", 320)),
                    prompt=prompt,
                    max_seq_len=int(rt.get("max_seq_len", 4096)),
                )
                rec = {
                    "id": sid,
                    "preset": pname,
                    "pred_mask_path": str((sample_out / "mask.png").relative_to(ROOT)),
                    "pred_overlay_path": str((sample_out / "overlay.png").relative_to(ROOT)),
                    "answer": result["answer"],
                    "raw_answer": result["raw_answer"],
                    "mask_count": int(result["mask_count"]),
                    "predicted_pixels": int(mask.sum()),
                    "prompt_tokens": int(result.get("prompt_tokens", 0)),
                    "generated_tokens": int(result.get("generated_tokens", 0)),
                    "truncated": bool(result.get("truncated", False)),
                    "seconds": round(float(result.get("seconds", 0.0)), 3),
                    "prompt_meta": prompt_meta,
                }
                with preds_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log_rec = {
                    "id": sid,
                    "preset": pname,
                    "use_phys_summary": bool(preset["use_phys_summary"]),
                    "physical_summary": phys_summary if preset["use_phys_summary"] else "",
                    **ret.to_dict(),
                }
                with logs_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(log_rec, ensure_ascii=False) + "\n")
                print(
                    f"[{pname} {len(cached_preds) + idx}/{len(samples)}] {sid} "
                    f"mask_px={int(mask.sum())} prompt_tok={rec['prompt_tokens']} "
                    f"gen_tok={rec['generated_tokens']} {rec['seconds']}s",
                    flush=True,
                )

    if has_gt_facts:
        for pname in preset_names:
            preds_path = out_root / f"{pname}_preds.jsonl"
            if not preds_path.exists():
                raise FileNotFoundError(f"缺少预测缓存: {preds_path}")
            summary = evaluate_prediction_cache(
                samples, jsonlines(preds_path), out_root / f"{pname}_summary.json"
            )
            print(
                f"[EVAL {pname}] overall_mIoU={summary['segmentation']['overall_non_abstain']['mIoU']['mean']} "
                f"reg_mIoU={summary['segmentation']['regular']['mIoU']['mean']} "
                f"hid_mIoU={summary['segmentation']['hidden_conflict']['mIoU']['mean']} "
                f"fact_F1={summary['reasoning']['fact_f1']['mean']} "
                f"abs_F1={summary['reasoning']['abstention']['f1']} "
                f"fmt={summary['confound_diagnostics']['format_compliant_rate']}",
                flush=True,
            )
    else:
        print("提示：当前使用 --use-candidates 冒烟模式（无校准真值事实），已完成推理与缓存落盘。")


def main() -> None:
    parser = argparse.ArgumentParser(description="多源遥感滑坡双模态 RAG 统一推理与消融入口")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rag_ablation.yaml")
    parser.add_argument("--preset", default="full", help="baseline0 / baseline1 / exp_a / exp_b / full / all 或逗号分隔")
    parser.add_argument("--checkpoint", type=Path, default=None, help="覆盖配置中的模型权重路径")
    parser.add_argument("--benchmark", type=Path, default=None, help="覆盖配置中的 benchmark.json 路径")
    parser.add_argument("--output", type=Path, default=None, help="输出目录")
    parser.add_argument("--limit", type=int, default=None, help="仅运行前 N 条样本（冒烟测试用）")
    parser.add_argument("--eval-only", action="store_true", help="跳过推理，直接从缓存算分")
    parser.add_argument("--use-candidates", action="store_true", help="校准前临时使用候选清单做推理冒烟测试")
    # 单样本自由推理参数
    parser.add_argument("--images", nargs="+", help="单样本模式：按 [InSAR, DEM, RGB] 顺序传入图片路径")
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--raw-h5", type=Path, default=None)
    parser.add_argument("--dem-tif", type=Path, default=None)
    parser.add_argument("--insar-tif", type=Path, default=None)
    parser.add_argument("--coherence-tif", type=Path, default=None)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.images:
        if not args.output:
            raise ValueError("单样本模式必须指定 --output 目录")
        run_single(args, cfg)
    else:
        run_ablation(args, cfg)


if __name__ == "__main__":
    main()
