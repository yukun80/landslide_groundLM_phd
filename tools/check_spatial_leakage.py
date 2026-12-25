"""全量五重空间防泄漏审计脚本：核查训练集、SFT补充切片、案例库与正式基准的严格隔离。"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from xiaomi_lens.rag.case_store import dhash_close, footprints_overlap
from xiaomi_lens.rag.isolation import ExclusionIndex, demo_records, reserved, source_name, MULTI
from xiaomi_lens.train.data.domain import ROOT, jsonlines, write_json

JsonObject = dict[str, object]

DEFAULT_BENCHMARK = ROOT / "datasets/formal_benchmark_v2/benchmark.json"
DEFAULT_CASES = ROOT / "datasets/formal_benchmark_v2/rag/cases.json"
DEFAULT_TRAIN_JSONL = ROOT / "datasets/landslide_lens_full_positive_v1/train.jsonl"
DEFAULT_SUPPLEMENT_JSONL = ROOT / "datasets/formal_benchmark_v2/train_neg_abstain_supplement.jsonl"


def load_benchmark_samples(benchmark_path: Path) -> list[JsonObject]:
    payload: object = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        return list(payload["samples"])
    elif isinstance(payload, list):
        return list(payload)
    else:
        raise ValueError(f"benchmark 格式无效: {benchmark_path}")


def load_case_entries(cases_path: Path) -> list[JsonObject]:
    payload: object = json.loads(cases_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        return list(payload["cases"])
    elif isinstance(payload, list):
        return list(payload)
    else:
        raise ValueError(f"cases 格式无效: {cases_path}")


def audit_source_against_benchmark(
    source_name: str,
    source_records: list[JsonObject],
    benchmark_samples: list[JsonObject],
    buffer_deg: float,
    dhash_threshold: int,
    require_train_split: bool = False,
) -> tuple[dict[str, int], list[JsonObject]]:
    """对单一来源集合与正式基准执行五重防泄漏逐条审计。"""
    reason_counts: dict[str, int] = collections.Counter()
    leaks: list[JsonObject] = []

    bench_id_map: dict[str, str] = {}
    bench_img_sha_map: dict[str, str] = {}
    bench_opt_sha_map: dict[str, str] = {}
    bench_dhash_list: list[tuple[str, int]] = []
    bench_fp_list: list[tuple[str, list[float]]] = []

    for sample in benchmark_samples:
        bench_id = str(sample["id"])
        bench_id_map[bench_id] = bench_id
        source_id = str(sample.get("source_sample_id", "")).strip()
        if source_id:
            bench_id_map[source_id] = bench_id
        else:
            pass
        image_sha = str(sample.get("image_sha256", "")).strip()
        if image_sha:
            bench_img_sha_map[image_sha] = bench_id
        else:
            pass
        optical_sha = str(sample.get("optical_sha256", "")).strip()
        if optical_sha:
            bench_opt_sha_map[optical_sha] = bench_id
        else:
            pass
        raw_dh = sample.get("dhash")
        if isinstance(raw_dh, int):
            bench_dhash_list.append((bench_id, raw_dh))
        else:
            pass
        raw_fp = sample.get("footprint")
        if isinstance(raw_fp, list) and len(raw_fp) >= 4:
            bench_fp_list.append((bench_id, [float(coord) for coord in raw_fp[:4]]))
        else:
            pass

    for record in source_records:
        rec_id = str(record.get("case_id") or record.get("id") or "")
        rec_source_id = str(record.get("source_sample_id") or record.get("id") or "")

        if require_train_split and str(record.get("split", "")) != "train":
            reason_counts["non_train_split"] += 1
            leaks.append(
                {
                    "source": source_name,
                    "source_id": rec_id,
                    "benchmark_id": "",
                    "reason": "non_train_split",
                    "detail": str(record.get("split", "")),
                }
            )
        else:
            pass

        if rec_id in bench_id_map:
            reason_counts["same_sample_id"] += 1
            leaks.append(
                {
                    "source": source_name,
                    "source_id": rec_id,
                    "benchmark_id": bench_id_map[rec_id],
                    "reason": "same_sample_id",
                }
            )
        elif rec_source_id and rec_source_id in bench_id_map:
            reason_counts["same_source_sample_id"] += 1
            leaks.append(
                {
                    "source": source_name,
                    "source_id": rec_id,
                    "benchmark_id": bench_id_map[rec_source_id],
                    "reason": "same_source_sample_id",
                }
            )
        else:
            pass

        rec_img_sha = str(record.get("image_sha256", "")).strip()
        if rec_img_sha and rec_img_sha in bench_img_sha_map:
            reason_counts["same_image_sha256"] += 1
            leaks.append(
                {
                    "source": source_name,
                    "source_id": rec_id,
                    "benchmark_id": bench_img_sha_map[rec_img_sha],
                    "reason": "same_image_sha256",
                }
            )
        else:
            pass

        rec_opt_sha = str(record.get("optical_sha256", "")).strip()
        if rec_opt_sha and rec_opt_sha in bench_opt_sha_map:
            reason_counts["same_optical_sha256"] += 1
            leaks.append(
                {
                    "source": source_name,
                    "source_id": rec_id,
                    "benchmark_id": bench_opt_sha_map[rec_opt_sha],
                    "reason": "same_optical_sha256",
                }
            )
        else:
            pass

        rec_dh = record.get("dhash")
        if isinstance(rec_dh, int):
            for bench_id, bench_dh in bench_dhash_list:
                if dhash_close(rec_dh, bench_dh, threshold=dhash_threshold):
                    reason_counts["near_duplicate_dhash"] += 1
                    leaks.append(
                        {
                            "source": source_name,
                            "source_id": rec_id,
                            "benchmark_id": bench_id,
                            "reason": "near_duplicate_dhash",
                            "hamming_distance": (rec_dh ^ bench_dh).bit_count(),
                        }
                    )
                    break
                else:
                    pass
        else:
            pass

        rec_fp = record.get("footprint")
        if isinstance(rec_fp, list) and len(rec_fp) >= 4:
            fp_coords = [float(coord) for coord in rec_fp[:4]]
            for bench_id, bench_fp in bench_fp_list:
                if footprints_overlap(fp_coords, bench_fp, buffer_deg=buffer_deg):
                    reason_counts["overlapping_footprint"] += 1
                    leaks.append(
                        {
                            "source": source_name,
                            "source_id": rec_id,
                            "benchmark_id": bench_id,
                            "reason": "overlapping_footprint",
                            "buffer_deg": buffer_deg,
                        }
                    )
                    break
                else:
                    pass
        else:
            pass

    return dict(reason_counts), leaks


def compute_fingerprint_coverage(records: list[JsonObject]) -> dict[str, int]:
    """统计集合内五重隔离指纹字段的填充完整率，防止空字段静默绕过审计。"""
    return {
        "total": len(records),
        "with_image_sha256": sum(bool(str(r.get("image_sha256", "")).strip()) for r in records),
        "with_optical_sha256": sum(bool(str(r.get("optical_sha256", "")).strip()) for r in records),
        "with_dhash": sum(isinstance(r.get("dhash"), int) for r in records),
        "with_footprint": sum(
            isinstance(r.get("footprint"), list) and len(r["footprint"]) >= 4 for r in records
        ),
    }


def run_spatial_leakage_audit(
    benchmark_path: Path,
    cases_path: Path,
    train_jsonl_path: Path,
    supplement_jsonl_path: Path | None,
    buffer_deg: float,
    dhash_threshold: int,
    output_path: Path,
    pairs_path: Path | None = None,
    demo_path: Path | None = None,
    internal_path: Path | None = None,
) -> JsonObject:
    """运行五重全量空间防泄漏审计并落盘审计报告。"""
    benchmark_samples = load_benchmark_samples(benchmark_path)
    case_entries = load_case_entries(cases_path)
    train_records = jsonlines(train_jsonl_path)
    supplement_records = jsonlines(supplement_jsonl_path) if supplement_jsonl_path else []
    pairs = jsonlines(pairs_path) if pairs_path else []
    demo = demo_records(demo_path) if demo_path else []
    internal = jsonlines(internal_path) if internal_path else []
    against = ExclusionIndex(benchmark_samples+demo+internal, buffer_deg)
    others = [r for r in train_records if source_name(r) != MULTI]
    train_records = [r for r in train_records if source_name(r)==MULTI]
    strict = bool(demo_path or internal_path or pairs_path)
    if not benchmark_samples:
        raise ValueError("缺少评测隔离身份")
    all_leaks: list[JsonObject] = []
    checks_by_source: dict[str, dict[str, int]] = {}

    for group_name, records, need_train in (
        ("train_multimodal", train_records, True),
        ("other_train",others,True),("preferences",pairs,True),
        ("sft_supplement", supplement_records, True),
        ("cases_store", case_entries, True),
    ):
        counts, leaks = audit_source_against_benchmark(
            source_name=group_name,
            source_records=records,
            benchmark_samples=benchmark_samples,
            buffer_deg=buffer_deg,
            dhash_threshold=dhash_threshold,
            require_train_split=need_train,
        )
        if strict:
            for record in records:
                issue = "禁入来源" if reserved(record) else against.conflict(record)
                if issue:
                    leaks.append(dict(source=group_name,source_id=record.get("id"),reason=issue))
        checks_by_source[group_name] = counts
        all_leaks.extend(leaks)

    if strict:
        protected = ExclusionIndex(benchmark_samples + demo, buffer_deg)
        rejected = collections.Counter()
        for row in internal:
            reason = "禁入来源" if reserved(row) else protected.conflict(row)
            if reason:
                rejected[reason] += 1
                all_leaks.append(dict(source="internal", source_id=row.get("id"), reason=reason))
        checks_by_source["internal"] = dict(rejected)

    # 核查基准内部 source_sample_id 唯一性（防同一测试原图重复进入正样本与拒答样本）。
    seen_bench_sources: dict[str, str] = {}
    internal_duplicates = 0
    for sample in benchmark_samples:
        sid = str(sample["id"])
        src_id = str(sample.get("source_sample_id", sid))
        if src_id in seen_bench_sources:
            internal_duplicates += 1
            all_leaks.append(
                {
                    "source": "benchmark_internal",
                    "source_id": sid,
                    "benchmark_id": seen_bench_sources[src_id],
                    "reason": "duplicate_benchmark_source_sample_id",
                }
            )
        else:
            seen_bench_sources[src_id] = sid
    checks_by_source["benchmark_internal"] = (
        {"duplicate_benchmark_source_sample_id": internal_duplicates}
        if internal_duplicates > 0
        else {}
    )

    def to_rel(path_value: Path | None) -> str:
        if path_value is None:
            return ""
        else:
            resolved = path_value.resolve()
            return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)

    audit_report: JsonObject = {
        "schema_version": "spatial_leakage_audit_v1",
        "benchmark_path": to_rel(benchmark_path),
        "cases_path": to_rel(cases_path),
        "train_jsonl_path": to_rel(train_jsonl_path),
        "supplement_jsonl_path": to_rel(supplement_jsonl_path),
        "buffer_deg": float(buffer_deg),
        "dhash_threshold": int(dhash_threshold),
        "coverage": {
            "preferences":compute_fingerprint_coverage(pairs),
            "internal":compute_fingerprint_coverage(internal),
            "other_train":compute_fingerprint_coverage(others),
            "demo":compute_fingerprint_coverage(demo),
            "benchmark": compute_fingerprint_coverage(benchmark_samples),
            "cases_store": compute_fingerprint_coverage(case_entries),
            "train_multimodal": compute_fingerprint_coverage(train_records),
            "sft_supplement": compute_fingerprint_coverage(supplement_records),
        },
        "identity_notes": "演示图的原图指纹取自已校验文件，光学指纹来自发布像素。差异哈希使用训练侧相同网格。空间覆盖只核查已知足迹。",
        "checks_by_source": checks_by_source,
        "leaks_found": len(all_leaks),
        "spatial_isolation_verified": len(all_leaks)==0 and all(row.get("footprint") for row in
            train_records + others + case_entries + supplement_records + benchmark_samples + internal + pairs + demo),
        "leaks": all_leaks[:100],
    }
    write_json(output_path, audit_report)
    return audit_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全量五重空间防泄漏审计脚本")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--supplement-jsonl", type=Path, default=None)
    parser.add_argument("--buffer-deg", type=float, default=0.002)
    parser.add_argument("--dhash-threshold", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pairs",type=Path)
    parser.add_argument("--demo-snapshot",type=Path)
    parser.add_argument("--internal-jsonl",type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    supplement_path = (
        args.supplement_jsonl
        if args.supplement_jsonl is not None
        else (args.benchmark.parent / "train_neg_abstain_supplement.jsonl")
    )
    output_path = (
        args.output if args.output is not None else (args.benchmark.parent / "leakage_audit.json")
    )
    report = run_spatial_leakage_audit(
        benchmark_path=args.benchmark,
        cases_path=args.cases,
        train_jsonl_path=args.train_jsonl,
        supplement_jsonl_path=supplement_path,
        buffer_deg=args.buffer_deg,
        dhash_threshold=args.dhash_threshold,
        output_path=output_path, pairs_path=args.pairs, demo_path=args.demo_snapshot, internal_path=args.internal_jsonl,
    )
    print(
        json.dumps(
            {
                "leaks_found": report["leaks_found"],
                "spatial_isolation_verified": report["spatial_isolation_verified"],
                "buffer_deg": report["buffer_deg"],
                "dhash_threshold": report["dhash_threshold"],
                "coverage": report["coverage"],
                "checks_by_source": report["checks_by_source"],
                "audit_report_path": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if int(report["leaks_found"]) > 0:
        sys.exit(1)
    else:
        pass


if __name__ == "__main__":
    main()
