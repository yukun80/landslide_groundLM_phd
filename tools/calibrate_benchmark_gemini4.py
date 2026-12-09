"""Gemini 4 试点 Benchmark 校准、缓存合并、人工审阅表导出与严格 Schema 校验工具。"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

from xiaomi_lens.train.data.domain import ROOT, jsonlines, write_json

VALID_SCENES = {"regular", "hidden_conflict", "negative_confusion", "evidence_insufficient"}
VALID_EVIDENCE = {"optical", "dem", "insar"}
FORBIDDEN_FACT_PATTERNS = ("mm/yr", "毫米/年", "厘米/年", "降雨导致", "地震导致", "高风险", "危险等级")

CALIBRATION_SYSTEM_PROMPT = (
    "你是资深工程地质与多源遥感滑坡解译专家。请严格依据给定的四联图（光学RGB、光学+真值叠加、"
    "DEM、InSAR 0-255编码相对图）与物理统计摘要，输出规范 JSON，包含 scene_type, is_negative, "
    "should_abstain, abstain_reason, gt_facts(morphology, environment, evidence_sources, forbidden_hallucinations), "
    "calibration_notes。严禁编造降雨/地震成因、风险等级或具体mm/yr形变速率。"
)


def validate_benchmark(path: Path, candidates_path: Path | None = None) -> dict[str, Any]:
    """严格校验校准后的 benchmark.json，确保可直接接入统一评测与消融流程。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "samples" not in data:
        raise ValueError("benchmark.json 必须是包含 'samples' 列表的 JSON 对象")
    samples = data["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples 不能为空")

    seen_ids: set[str] = set()
    errors: list[str] = []
    warnings: list[str] = []

    for idx, s in enumerate(samples):
        sid = s.get("id")
        if not sid or sid in seen_ids:
            errors.append(f"[{idx}] 缺少或重复 id: {sid}")
            continue
        seen_ids.add(sid)

        scene = s.get("scene_type")
        if scene not in VALID_SCENES:
            errors.append(f"[{sid}] 非法 scene_type: {scene}")

        for req_key in ("region_id", "images", "mask", "valid", "gt_facts"):
            if req_key not in s:
                errors.append(f"[{sid}] 缺少必填字段: {req_key}")

        for img_rel in s.get("images", []):
            p = Path(img_rel) if Path(img_rel).is_absolute() else (ROOT / img_rel)
            if not p.exists():
                errors.append(f"[{sid}] 图像路径不存在: {img_rel}")
        for fkey in ("mask", "valid"):
            fval = s.get(fkey)
            if fval:
                p = Path(fval) if Path(fval).is_absolute() else (ROOT / fval)
                if not p.exists():
                    errors.append(f"[{sid}] {fkey} 路径不存在: {fval}")

        if scene == "evidence_insufficient" and not s.get("should_abstain"):
            errors.append(f"[{sid}] evidence_insufficient 样本必须 should_abstain=true")
        if scene != "evidence_insufficient" and s.get("should_abstain"):
            warnings.append(f"[{sid}] 非 evidence_insufficient 样本设置了 should_abstain=true")
        if s.get("should_abstain") and not str(s.get("abstain_reason", "")).strip():
            errors.append(f"[{sid}] should_abstain=true 时必须填写 abstain_reason")

        gt_facts = s.get("gt_facts") or {}
        morph = gt_facts.get("morphology")
        env = gt_facts.get("environment")
        ev = gt_facts.get("evidence_sources")
        if not isinstance(morph, list) or not morph:
            errors.append(f"[{sid}] gt_facts.morphology 必须为非空字符串列表")
        if not isinstance(env, list) or not env:
            errors.append(f"[{sid}] gt_facts.environment 必须为非空字符串列表")
        if not isinstance(ev, list) or not set(ev).issubset(VALID_EVIDENCE):
            errors.append(f"[{sid}] gt_facts.evidence_sources 只能包含 {sorted(VALID_EVIDENCE)}: {ev}")

        all_text = " ".join(str(x) for x in (morph or []) + (env or []))
        for bad in FORBIDDEN_FACT_PATTERNS:
            if bad in all_text and "不" not in all_text and "未" not in all_text and "无" not in all_text:
                warnings.append(f"[{sid}] 原子事实出现敏感词 '{bad}'，请核查是否越界")

    if candidates_path and candidates_path.exists():
        cand_ids = {r["id"] for r in jsonlines(candidates_path)}
        missing = sorted(cand_ids - seen_ids)
        if missing:
            errors.append(f"相比候选清单缺少 {len(missing)} 条样本: {missing[:5]}")

    summary = {
        "n_total": len(samples),
        "scene_counts": dict(collections.Counter(s.get("scene_type") for s in samples)),
        "region_counts": dict(collections.Counter(s.get("region_id") for s in samples)),
        "abstain_count": sum(bool(s.get("should_abstain")) for s in samples),
        "negative_count": sum(bool(s.get("is_negative")) for s in samples),
        "human_reviewed_count": sum(bool(s.get("human_reviewed")) for s in samples),
        "warnings": warnings,
        "errors": errors,
    }
    if errors:
        raise ValueError("Benchmark 校验失败:\n" + "\n".join(errors))
    return summary


def merge_cache_to_benchmark(
    candidates_path: Path,
    cache_path: Path,
    output_path: Path,
    calibration_model: str = "Gemini 4 (Antigravity)",
) -> dict[str, Any]:
    """将逐条校准缓存与候选清单合并，生成标准 benchmark.json。"""
    candidates = {r["id"]: r for r in jsonlines(candidates_path)}
    cached = {}
    for row in jsonlines(cache_path):
        cached[row["id"]] = row

    merged_samples: list[dict[str, Any]] = []
    for cid, cand in candidates.items():
        if cid not in cached:
            continue
        cal = cached[cid]
        merged = {
            "id": cid,
            "source_sample_id": cand.get("source_sample_id", cid),
            "region_id": cal.get("region_id", cand["region_id"]),
            "scene_type": cal["scene_type"],
            "is_negative": bool(cal.get("is_negative", cand.get("is_negative", False))),
            "should_abstain": bool(cal.get("should_abstain", cand.get("should_abstain", False))),
            "abstain_reason": cal.get("abstain_reason", cand.get("abstain_reason", "")),
            "degradation_mode": cal.get("degradation_mode", cand.get("degradation_mode", "none")),
            "images": cand["images"],
            "mask": cand["mask"],
            "valid": cand["valid"],
            "raw_h5": cand.get("raw_h5"),
            "footprint": cand.get("footprint"),
            "image_sha256": cand.get("image_sha256", ""),
            "optical_sha256": cand.get("optical_sha256", ""),
            "dhash": cand.get("dhash"),
            "gt_facts": cal["gt_facts"],
            "calibration_notes": cal.get("calibration_notes", ""),
            "human_reviewed": bool(cal.get("human_reviewed", False)),
        }
        merged_samples.append(merged)

    benchmark = {
        "schema_version": "pilot_benchmark_gemini4_v1",
        "calibration_model": calibration_model,
        "n_total": len(merged_samples),
        "samples": merged_samples,
    }
    write_json(output_path, benchmark)
    return validate_benchmark(output_path, candidates_path=candidates_path if len(merged_samples) == len(candidates) else None)


def export_review_markdown(benchmark_path: Path, review_md_path: Path) -> None:
    """导出人工抽检摘要表，便于逐条复核与定稿。"""
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    lines = [
        "# 试点 Benchmark 校准人工抽检表",
        "",
        f"- 样本总数：{data.get('n_total', len(data['samples']))}",
        f"- 校准来源：{data.get('calibration_model', 'unknown')}",
        "",
        "| # | ID | 区域 | 场景 | 拒答 | 形态事实 | 周边环境 | 备注 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(data["samples"], 1):
        morph = "；".join(s["gt_facts"].get("morphology", []))
        env = "；".join(s["gt_facts"].get("environment", []))
        note = str(s.get("calibration_notes", "")).replace("|", "/")
        lines.append(
            f"| {i} | `{s['id']}` | {s['region_id']} | `{s['scene_type']}` | "
            f"{'是' if s.get('should_abstain') else '否'} | {morph.replace('|', '/')} | "
            f"{env.replace('|', '/')} | {note} |"
        )
    review_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gemini_api_calibration(
    candidates_path: Path,
    cache_path: Path,
    model_name: str,
    api_key: str,
    base_url: str,
    limit: int | None = None,
) -> None:
    """可选 API 直连模式：逐条调用 Gemini REST API 并写入增量缓存。"""
    candidates = jsonlines(candidates_path)
    done_ids = {r["id"] for r in jsonlines(cache_path)} if cache_path.exists() else set()
    todo = [c for c in candidates if c["id"] not in done_ids]
    if limit is not None:
        todo = todo[:limit]
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"{base_url.rstrip('/')}/v1beta/models/{model_name}:generateContent?key={api_key}"
    for idx, cand in enumerate(todo, 1):
        panel_path = ROOT / cand["panel_image"]
        img_b64 = base64.b64encode(panel_path.read_bytes()).decode("ascii")
        user_prompt = (
            f"{CALIBRATION_SYSTEM_PROMPT}\n\n"
            f"样本 ID：{cand['id']}，区域：{cand['region_id']}，初筛场景：{cand['scene_type']}，"
            f"is_negative={cand['is_negative']}，should_abstain={cand['should_abstain']}。\n"
            f"物理统计摘要：{cand['physical_summary']}\n"
            f"请仅输出合法 JSON 对象（不要额外 Markdown 代码块之外的说明）。"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": user_prompt},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        parsed["id"] = cand["id"]
        with cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(parsed, ensure_ascii=False) + "\n")
        print(f"[API {idx}/{len(todo)}] calibrated {cand['id']}", flush=True)
        time.sleep(0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini 4 试点 Benchmark 校准与校验工具")
    parser.add_argument("--validate", type=Path, help="校验 benchmark.json 路径")
    parser.add_argument("--candidates", type=Path, default=ROOT / "datasets/pilot_benchmark_gemini4/pilot_candidates.jsonl")
    parser.add_argument("--merge-cache", type=Path, help="合并逐条缓存 JSONL 为 benchmark.json")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets/pilot_benchmark_gemini4/benchmark.json")
    parser.add_argument("--export-review", type=Path, help="导出人工抽检 Markdown 表路径")
    parser.add_argument("--run-api", action="store_true", help="使用 Gemini REST API 逐条校准")
    parser.add_argument("--cache", type=Path, default=ROOT / "datasets/pilot_benchmark_gemini4/gemini4_calibration_cache.jsonl")
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.run_api:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("请先设置环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY，或在独立 Antigravity 对话中完成校准")
        run_gemini_api_calibration(args.candidates, args.cache, args.model, api_key, args.base_url, args.limit)
        summary = merge_cache_to_benchmark(args.candidates, args.cache, args.output, calibration_model=args.model)
        print("API calibration merged & validated:", json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.merge_cache:
        summary = merge_cache_to_benchmark(args.candidates, args.merge_cache, args.output)
        print("Merged & validated:", json.dumps(summary, ensure_ascii=False, indent=2))
        if args.export_review:
            export_review_markdown(args.output, args.export_review)
        return

    if args.validate:
        cand = args.candidates if args.candidates.exists() else None
        summary = validate_benchmark(args.validate, candidates_path=cand)
        print("PASS benchmark validation:", json.dumps(summary, ensure_ascii=False, indent=2))
        if args.export_review:
            export_review_markdown(args.validate, args.export_review)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
