"""Gemini 4 Benchmark 校准、缓存合并、优先级人工审阅表导出与严格 Schema 校验工具。"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import time
import urllib.request
from pathlib import Path

from xiaomi_lens.train.data.domain import ROOT, jsonlines, write_json

JsonObject = dict[str, object]

VALID_SCENES: frozenset[str] = frozenset(
    {"regular", "hidden_conflict", "negative_confusion", "evidence_insufficient"}
)
VALID_EVIDENCE: frozenset[str] = frozenset({"optical", "dem", "insar"})
FORBIDDEN_FACT_PATTERNS: tuple[str, ...] = (
    "mm/yr",
    "毫米/年",
    "厘米/年",
    "降雨导致",
    "地震导致",
    "高风险",
    "危险等级",
)

CALIBRATION_SYSTEM_PROMPT = (
    "你是资深工程地质与多源遥感滑坡解译专家。请严格依据给定的四联图（光学RGB、光学+真值叠加、"
    "DEM、InSAR 0-255编码相对图）与物理统计摘要，输出规范 JSON，包含 scene_type, is_negative, "
    "should_abstain, abstain_reason, gt_facts(morphology, environment, evidence_sources, forbidden_hallucinations), "
    "calibration_notes。严禁编造降雨/地震成因、风险等级或具体绝对形变速率数值。"
)


def infer_candidates_path(benchmark_path: Path, explicit_candidates: Path | None) -> Path | None:
    """仅当显式指定或基准同目录存在候选清单时返回候选路径，避免跨基准误比对。"""
    if explicit_candidates is not None:
        return explicit_candidates if explicit_candidates.exists() else None
    else:
        for candidate_name in ("formal_candidates.jsonl", "pilot_candidates.jsonl"):
            sibling = benchmark_path.parent / candidate_name
            if sibling.exists():
                return sibling
            else:
                pass
        return None


def validate_benchmark(path: Path, candidates_path: Path | None = None) -> JsonObject:
    """严格校验校准后的 benchmark.json，确保可直接接入统一评测与消融流程。"""
    raw_data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict) or "samples" not in raw_data:
        raise ValueError("benchmark.json 必须是包含 samples 列表的 JSON 对象")
    else:
        pass
    samples = raw_data["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("samples 不能为空")
    else:
        pass

    schema_version = str(raw_data.get("schema_version", ""))
    is_formal_v2 = schema_version == "formal_benchmark_v2"
    seen_ids: set[str] = set()
    errors: list[str] = []
    warnings: list[str] = []

    if is_formal_v2:
        if not isinstance(raw_data.get("spatial_isolation_verified"), bool):
            errors.append("formal_benchmark_v2 顶层缺少布尔字段 spatial_isolation_verified")
        else:
            pass
        leakage_audit_path = str(raw_data.get("leakage_audit_path", "")).strip()
        if not leakage_audit_path:
            errors.append("formal_benchmark_v2 顶层缺少非空字段 leakage_audit_path")
        else:
            audit_file = (
                Path(leakage_audit_path)
                if Path(leakage_audit_path).is_absolute()
                else (ROOT / leakage_audit_path)
            )
            if not audit_file.exists():
                errors.append(f"leakage_audit_path 文件不存在: {leakage_audit_path}")
            else:
                pass
    else:
        pass

    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            errors.append(f"[{index}] 样本必须是 JSON 对象")
            continue
        else:
            pass
        sample_id = str(sample.get("id", "")).strip()
        if not sample_id or sample_id in seen_ids:
            errors.append(f"[{index}] 缺少或重复 id: {sample_id}")
            continue
        else:
            seen_ids.add(sample_id)

        scene = str(sample.get("scene_type", ""))
        if scene not in VALID_SCENES:
            errors.append(f"[{sample_id}] 非法 scene_type: {scene}")
        else:
            pass

        for req_key in ("region_id", "images", "mask", "valid", "gt_facts"):
            if req_key not in sample:
                errors.append(f"[{sample_id}] 缺少必填字段: {req_key}")
            else:
                pass

        if is_formal_v2:
            if not isinstance(sample.get("human_reviewed"), bool):
                errors.append(f"[{sample_id}] formal_benchmark_v2 样本缺少布尔字段 human_reviewed")
            else:
                pass
            if not str(sample.get("image_sha256", "")).strip():
                errors.append(f"[{sample_id}] formal_benchmark_v2 样本缺少 image_sha256")
            else:
                pass
            if not str(sample.get("optical_sha256", "")).strip():
                errors.append(f"[{sample_id}] formal_benchmark_v2 样本缺少 optical_sha256")
            else:
                pass
            if not isinstance(sample.get("dhash"), int):
                errors.append(f"[{sample_id}] formal_benchmark_v2 样本缺少整数 dhash")
            else:
                pass
        else:
            pass

        images = sample.get("images")
        if isinstance(images, list):
            for image_rel in images:
                image_path = (
                    Path(str(image_rel))
                    if Path(str(image_rel)).is_absolute()
                    else (ROOT / str(image_rel))
                )
                if not image_path.exists():
                    errors.append(f"[{sample_id}] 图像路径不存在: {image_rel}")
                else:
                    pass
        else:
            errors.append(f"[{sample_id}] images 必须为列表")

        for field_key in ("mask", "valid"):
            field_value = sample.get(field_key)
            if field_value:
                file_path = (
                    Path(str(field_value))
                    if Path(str(field_value)).is_absolute()
                    else (ROOT / str(field_value))
                )
                if not file_path.exists():
                    errors.append(f"[{sample_id}] {field_key} 路径不存在: {field_value}")
                else:
                    pass
            else:
                pass

        should_abstain = bool(sample.get("should_abstain", False))
        if scene == "evidence_insufficient" and not should_abstain:
            errors.append(f"[{sample_id}] evidence_insufficient 样本必须 should_abstain=true")
        elif scene != "evidence_insufficient" and should_abstain:
            warnings.append(f"[{sample_id}] 非 evidence_insufficient 样本设置了 should_abstain=true")
        else:
            pass

        if should_abstain and not str(sample.get("abstain_reason", "")).strip():
            errors.append(f"[{sample_id}] should_abstain=true 时必须填写 abstain_reason")
        else:
            pass

        gt_facts = sample.get("gt_facts")
        if not isinstance(gt_facts, dict):
            errors.append(f"[{sample_id}] gt_facts 必须为对象")
            continue
        else:
            pass
        morphology = gt_facts.get("morphology")
        environment = gt_facts.get("environment")
        evidence_sources = gt_facts.get("evidence_sources")
        if not isinstance(morphology, list) or not morphology:
            errors.append(f"[{sample_id}] gt_facts.morphology 必须为非空字符串列表")
        else:
            pass
        if not isinstance(environment, list) or not environment:
            errors.append(f"[{sample_id}] gt_facts.environment 必须为非空字符串列表")
        else:
            pass
        if not isinstance(evidence_sources, list) or not set(str(x) for x in evidence_sources).issubset(
            VALID_EVIDENCE
        ):
            errors.append(
                f"[{sample_id}] gt_facts.evidence_sources 只能包含 {sorted(VALID_EVIDENCE)}: {evidence_sources}"
            )
        else:
            pass

        morph_list = morphology if isinstance(morphology, list) else []
        env_list = environment if isinstance(environment, list) else []
        all_text = " ".join(str(x) for x in morph_list + env_list)
        for bad_pattern in FORBIDDEN_FACT_PATTERNS:
            if (
                bad_pattern in all_text
                and "不" not in all_text
                and "未" not in all_text
                and "无" not in all_text
            ):
                warnings.append(f"[{sample_id}] 原子事实出现敏感词 {bad_pattern}，请核查是否越界")
            else:
                pass

    if candidates_path is not None and candidates_path.exists():
        cand_ids = {str(row["id"]) for row in jsonlines(candidates_path)}
        missing_ids = sorted(cand_ids - seen_ids)
        if missing_ids:
            errors.append(f"相比候选清单缺少 {len(missing_ids)} 条样本: {missing_ids[:5]}")
        else:
            pass
    else:
        pass

    summary: JsonObject = {
        "schema_version": schema_version,
        "n_total": len(samples),
        "scene_counts": dict(collections.Counter(str(s.get("scene_type")) for s in samples)),
        "region_counts": dict(collections.Counter(str(s.get("region_id")) for s in samples)),
        "abstain_count": sum(bool(s.get("should_abstain")) for s in samples),
        "negative_count": sum(bool(s.get("is_negative")) for s in samples),
        "human_reviewed_count": sum(bool(s.get("human_reviewed")) for s in samples),
        "spatial_isolation_verified": raw_data.get("spatial_isolation_verified"),
        "leakage_audit_path": raw_data.get("leakage_audit_path", ""),
        "warnings": warnings,
        "errors": errors,
        "error_count": len(errors),
    }
    if errors:
        raise ValueError("Benchmark 校验失败:\n" + "\n".join(errors))
    else:
        return summary


def merge_cache_to_benchmark(
    candidates_path: Path,
    cache_path: Path,
    output_path: Path,
    calibration_model: str = "Gemini 4 (Antigravity)",
    schema_version: str = "formal_benchmark_v2",
    spatial_isolation_verified: bool = False,
    leakage_audit_path: str = "",
) -> JsonObject:
    """将逐条校准缓存与候选清单合并，生成标准 benchmark.json。"""
    candidates = {str(row["id"]): row for row in jsonlines(candidates_path)}
    cached: dict[str, JsonObject] = {}
    for row in jsonlines(cache_path):
        cached[str(row["id"])] = row

    merged_samples: list[JsonObject] = []
    for sample_id, cand in candidates.items():
        if sample_id not in cached:
            continue
        else:
            pass
        cal = cached[sample_id]
        merged: JsonObject = {
            "id": sample_id,
            "source_sample_id": str(cand.get("source_sample_id", sample_id)),
            "region_id": str(cal.get("region_id", cand["region_id"])),
            "scene_type": str(cal["scene_type"]),
            "is_negative": bool(cal.get("is_negative", cand.get("is_negative", False))),
            "should_abstain": bool(cal.get("should_abstain", cand.get("should_abstain", False))),
            "abstain_reason": str(cal.get("abstain_reason", cand.get("abstain_reason", ""))),
            "degradation_mode": str(cal.get("degradation_mode", cand.get("degradation_mode", "none"))),
            "images": cand["images"],
            "mask": cand["mask"],
            "valid": cand["valid"],
            "raw_h5": cand.get("raw_h5"),
            "footprint": cand.get("footprint"),
            "image_sha256": str(cand.get("image_sha256", "")),
            "optical_sha256": str(cand.get("optical_sha256", "")),
            "dhash": cand.get("dhash"),
            "gt_facts": cal["gt_facts"],
            "calibration_notes": str(cal.get("calibration_notes", "")),
            "human_reviewed": bool(cal.get("human_reviewed", False)),
        }
        merged_samples.append(merged)

    benchmark: JsonObject = {
        "schema_version": schema_version,
        "calibration_model": calibration_model,
        "n_total": len(merged_samples),
        "spatial_isolation_verified": bool(spatial_isolation_verified),
        "leakage_audit_path": leakage_audit_path,
        "samples": merged_samples,
    }
    write_json(output_path, benchmark)
    check_candidates = candidates_path if len(merged_samples) == len(candidates) else None
    return validate_benchmark(output_path, candidates_path=check_candidates)


def export_human_review_sheet(
    benchmark_path: Path,
    review_md_path: Path,
    candidates_path: Path | None = None,
) -> None:
    """导出按优先级排序的人工抽检复核表，置顶 hidden_conflict、negative_confusion 与边界样本。"""
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    samples: list[JsonObject] = list(data["samples"])
    candidates_by_id: dict[str, JsonObject] = {}
    if candidates_path is not None and candidates_path.exists():
        candidates_by_id = {str(row["id"]): row for row in jsonlines(candidates_path)}
    else:
        pass

    scene_priority = {
        "hidden_conflict": 0,
        "negative_confusion": 1,
        "evidence_insufficient": 2,
        "regular": 3,
    }

    def priority_key(sample: JsonObject) -> tuple[int, int, str]:
        sid = str(sample["id"])
        scene = str(sample["scene_type"])
        cand = candidates_by_id.get(sid, {})
        orig_scene = str(cand.get("scene_type", scene))
        stats = cand.get("physical_stats") if isinstance(cand.get("physical_stats"), dict) else {}
        reclassified = 0 if orig_scene != scene else 1
        weak_insar = 0 if str(stats.get("insar_signal_quality", "")) != "normal" else 1
        boundary_rank = 0 if (reclassified == 0 or weak_insar == 0) else 1
        return (scene_priority.get(scene, 9), boundary_rank, sid)

    ordered_samples = sorted(samples, key=priority_key)
    scene_counts = dict(collections.Counter(str(s["scene_type"]) for s in samples))
    region_counts = dict(collections.Counter(str(s["region_id"]) for s in samples))

    lines = [
        "# 正式评测基准（formal_benchmark_v2）人工抽检复核清单",
        "",
        f"- 基准文件：`{benchmark_path.relative_to(ROOT) if benchmark_path.is_relative_to(ROOT) else benchmark_path}`",
        f"- 样本总数：`{len(samples)}` | 区域分布：`{region_counts}` | 场景分布：`{scene_counts}`",
        f"- 空间防泄漏审计：`spatial_isolation_verified={data.get('spatial_isolation_verified')}`（详见 `{data.get('leakage_audit_path', '')}`）",
        "- 复核排序说明：优先列出 `hidden_conflict`、`negative_confusion` 与场景修正/弱信号边界样本，再列 `evidence_insufficient` 与 `regular`。",
        "- 人工确认后，请将已复核样本在缓存中的 `human_reviewed` 置为 `true`，重跑合并校验并更新 `outputs/handoff/status.json` 中 `window_a.status` 为 `verified`。",
        "",
        "| 序号 | 复核 | ID | 区域 | 场景 | 边界标记 | 拒答 | 四联核验图 | 形态事实摘要 | 周边环境摘要 | 校准备注 |",
        "|---:|:---:|---|---|---|---|---:|---|---|---|---|",
    ]

    for index, sample in enumerate(ordered_samples, 1):
        sid = str(sample["id"])
        scene = str(sample["scene_type"])
        cand = candidates_by_id.get(sid, {})
        tags: list[str] = []
        if cand and str(cand.get("scene_type", scene)) != scene:
            tags.append(f"校准修正({cand.get('scene_type')}->{scene})")
        else:
            pass
        stats = cand.get("physical_stats") if isinstance(cand.get("physical_stats"), dict) else {}
        if str(stats.get("insar_signal_quality", "")) in ("weak_flat", "noisy_or_decorrelated", "low_coverage"):
            tags.append(f"InSAR:{stats.get('insar_signal_quality')}")
        else:
            pass
        if isinstance(stats.get("mean_slope_deg"), int | float) and float(stats["mean_slope_deg"]) < 15.0:
            tags.append("缓坡边界")
        else:
            pass
        if bool(cand.get("from_pilot", False)):
            tags.append("试点沿用")
        else:
            pass
        tag_text = "；".join(tags) if tags else "-"
        panel_rel = str(cand.get("panel_image", f"datasets/formal_benchmark_v2/panels/{sid}_panel.png"))
        panel_abs = Path(panel_rel) if Path(panel_rel).is_absolute() else (ROOT / panel_rel)
        review_parent_abs = review_md_path.resolve().parent
        panel_href = (
            str(panel_abs.resolve().relative_to(review_parent_abs))
            if panel_abs.resolve().is_relative_to(review_parent_abs)
            else panel_rel
        )
        panel_link = f"[看四联图]({panel_href})"
        gt_facts = sample["gt_facts"]
        assert isinstance(gt_facts, dict)
        morph = "；".join(str(x) for x in gt_facts.get("morphology", []))[:90].replace("|", "/")
        env = "；".join(str(x) for x in gt_facts.get("environment", []))[:60].replace("|", "/")
        note = str(sample.get("calibration_notes", ""))[:80].replace("|", "/")
        checked = "[x]" if bool(sample.get("human_reviewed", False)) else "[ ]"
        lines.append(
            f"| {index} | {checked} | `{sid}` | {sample['region_id']} | `{scene}` | {tag_text} | "
            f"{'是' if sample.get('should_abstain') else '否'} | {panel_link} | {morph} | {env} | {note} |"
        )

    review_md_path.parent.mkdir(parents=True, exist_ok=True)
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
    done_ids = {str(row["id"]) for row in jsonlines(cache_path)} if cache_path.exists() else set()
    todo = [cand for cand in candidates if str(cand["id"]) not in done_ids]
    if limit is not None:
        todo = todo[:limit]
    else:
        pass
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    url = f"{base_url.rstrip('/')}/v1beta/models/{model_name}:generateContent?key={api_key}"
    for index, cand in enumerate(todo, 1):
        panel_path = ROOT / str(cand["panel_image"])
        img_b64 = base64.b64encode(panel_path.read_bytes()).decode("ascii")
        user_prompt = (
            f"{CALIBRATION_SYSTEM_PROMPT}\n\n"
            f"样本 ID：{cand['id']}，区域：{cand['region_id']}，初筛场景：{cand['scene_type']}，"
            f"is_negative={cand['is_negative']}，should_abstain={cand['should_abstain']}。\n"
            f"物理统计摘要：{cand['physical_summary']}\n"
            "请仅输出合法 JSON 对象（不要额外 Markdown 代码块之外的说明）。"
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
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        parsed["id"] = cand["id"]
        with cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(parsed, ensure_ascii=False) + "\n")
        print(f"[API {index}/{len(todo)}] calibrated {cand['id']}", flush=True)
        time.sleep(0.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini 4 Benchmark 校准、合并与校验工具")
    parser.add_argument("--validate", type=Path, help="校验 benchmark.json 路径")
    parser.add_argument("--candidates", type=Path, default=None, help="候选清单 JSONL 路径")
    parser.add_argument("--merge-cache", type=Path, help="合并逐条缓存 JSONL 为 benchmark.json")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "datasets/formal_benchmark_v2/benchmark.json"
    )
    parser.add_argument("--schema-version", default="formal_benchmark_v2")
    parser.add_argument("--calibration-model", default="Gemini 4 (Antigravity)")
    parser.add_argument("--leakage-audit", type=Path, default=None, help="空间防泄漏审计 JSON 路径")
    parser.add_argument("--export-review", type=Path, help="导出优先级人工抽检 Markdown 表路径")
    parser.add_argument("--run-api", action="store_true", help="使用 Gemini REST API 逐条校准")
    parser.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "datasets/formal_benchmark_v2/gemini4_calibration_cache.jsonl",
    )
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def resolve_leakage_metadata(leakage_audit: Path | None) -> tuple[bool, str]:
    """从审计报告中读取空间隔离校验结论与相对路径。"""
    if leakage_audit is None:
        return False, ""
    else:
        rel_path = (
            str(leakage_audit.resolve().relative_to(ROOT))
            if leakage_audit.resolve().is_relative_to(ROOT)
            else str(leakage_audit)
        )
        if leakage_audit.exists():
            audit_payload = json.loads(leakage_audit.read_text(encoding="utf-8"))
            verified = bool(
                audit_payload.get("spatial_isolation_verified", False)
                and int(audit_payload.get("leaks_found", 1)) == 0
            )
            return verified, rel_path
        else:
            return False, rel_path


def main() -> None:
    args = parse_args()

    if args.run_api:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "请先设置环境变量 GEMINI_API_KEY 或 GOOGLE_API_KEY，或在独立 Antigravity 对话中完成校准"
            )
        else:
            pass
        candidates_path = infer_candidates_path(args.output, args.candidates)
        if candidates_path is None:
            raise FileNotFoundError("未找到候选清单 JSONL，请通过 --candidates 指定")
        else:
            pass
        run_gemini_api_calibration(
            candidates_path, args.cache, args.model, api_key, args.base_url, args.limit
        )
        verified, audit_rel = resolve_leakage_metadata(args.leakage_audit)
        summary = merge_cache_to_benchmark(
            candidates_path,
            args.cache,
            args.output,
            calibration_model=args.model,
            schema_version=args.schema_version,
            spatial_isolation_verified=verified,
            leakage_audit_path=audit_rel,
        )
        print("API calibration merged & validated:", json.dumps(summary, ensure_ascii=False, indent=2))
        return
    elif args.merge_cache:
        candidates_path = infer_candidates_path(args.output, args.candidates)
        if candidates_path is None:
            raise FileNotFoundError("未找到候选清单 JSONL，请通过 --candidates 指定")
        else:
            pass
        verified, audit_rel = resolve_leakage_metadata(args.leakage_audit)
        summary = merge_cache_to_benchmark(
            candidates_path,
            args.merge_cache,
            args.output,
            calibration_model=args.calibration_model,
            schema_version=args.schema_version,
            spatial_isolation_verified=verified,
            leakage_audit_path=audit_rel,
        )
        print("Merged & validated:", json.dumps(summary, ensure_ascii=False, indent=2))
        if args.export_review:
            export_human_review_sheet(args.output, args.export_review, candidates_path=candidates_path)
        else:
            pass
        return
    elif args.validate:
        candidates_path = infer_candidates_path(args.validate, args.candidates)
        summary = validate_benchmark(args.validate, candidates_path=candidates_path)
        print("PASS benchmark validation:", json.dumps(summary, ensure_ascii=False, indent=2))
        if args.export_review:
            export_human_review_sheet(args.validate, args.export_review, candidates_path=candidates_path)
        else:
            pass
        return
    else:
        print("请指定 --validate、--merge-cache 或 --run-api 参数，可用 --help 查看帮助。")


if __name__ == "__main__":
    main()
