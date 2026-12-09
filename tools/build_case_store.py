"""从 4,304 条多模态训练集中精选典型案例原型库（cases.json），严格执行四重防泄漏检查。"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

from xiaomi_lens.rag.case_store import (
    dhash_close,
    extract_physical_vector,
    extract_visual_descriptor,
    footprints_overlap,
)
from xiaomi_lens.train.data.domain import (
    ROOT,
    extract_physical_summary,
    jsonlines,
    write_json,
)

FULL_DATASET = ROOT / "datasets/landslide_lens_full_positive_v1"
DEFAULT_CANDIDATES = ROOT / "datasets/pilot_benchmark_gemini4/pilot_candidates.jsonl"
DEFAULT_OUT = ROOT / "datasets/pilot_benchmark_gemini4/rag/cases.json"


def _clean_train_answer(ans: str) -> str:
    import re

    return re.sub(r"<bbox>.*?</bbox>|<\|[^>]+\|>", "", str(ans or "")).strip()


def _classify_case_type(pos_ratio: float, stats: dict[str, Any]) -> tuple[str, list[str]]:
    slope = stats["mean_slope_deg"]
    p95 = stats["p95_abs_los_deviation"]
    quality = stats["insar_signal_quality"]
    if pos_ratio < 0.025 and slope >= 18.0:
        return "隐蔽小目标陡坡滑坡", ["小目标边界易漏检", "结合陡坡地形折线收敛"]
    if p95 >= 18.0 and quality == "normal":
        return "显著形变线索滑坡", ["InSAR局部相对偏移明显", "结合形变异常区与光学纹理联合勾绘"]
    if quality in ("weak_flat", "noisy_or_decorrelated"):
        return "弱InSAR光学主导滑坡", ["InSAR线索弱或偏噪", "以光学裸露色调反差与DEM坡形为主"]
    return "常规多源一致滑坡", ["光学边界相对清晰", "地形起伏与滑体位置一致"]


def main() -> None:
    parser = argparse.ArgumentParser(description="构建训练集精选案例原型库 cases.json（严格防泄漏）")
    parser.add_argument("--train-jsonl", type=Path, default=FULL_DATASET / "train.jsonl")
    parser.add_argument("--test-jsonl", type=Path, default=FULL_DATASET / "test.jsonl")
    parser.add_argument("--pilot-candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-region", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train_rows = [
        r for r in jsonlines(args.train_jsonl) if r["source"] == "multimodal-landslide-dataset"
    ]
    test_rows = [
        r for r in jsonlines(args.test_jsonl) if r["source"] == "multimodal-landslide-dataset"
    ]
    protected = list(test_rows)
    if args.pilot_candidates.exists():
        protected.extend(jsonlines(args.pilot_candidates))

    prot_ids = {r.get("id") for r in protected} | {r.get("source_sample_id") for r in protected}
    prot_sha = {r.get("image_sha256") for r in protected if r.get("image_sha256")}
    prot_osha = {r.get("optical_sha256") for r in protected if r.get("optical_sha256")}
    prot_dhash = [r.get("dhash") for r in protected if r.get("dhash") is not None]
    prot_fp = [r.get("footprint") for r in protected if r.get("footprint")]

    by_region: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in train_rows:
        reg = row["source_record"]["region"]
        by_region[reg].append(row)

    cases: list[dict[str, Any]] = []
    skipped_leak = 0
    idx_counter = 1

    for reg in sorted(by_region.keys()):
        pool = list(by_region[reg])
        rng.shuffle(pool)
        # 抽样扫描每区前 220 条构造按原型类别均衡的候选
        buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in pool[:240]:
            rid = row["id"]
            if rid in prot_ids:
                skipped_leak += 1
                continue
            if row.get("image_sha256") in prot_sha or row.get("optical_sha256") in prot_osha:
                skipped_leak += 1
                continue
            if any(dhash_close(row.get("dhash"), pdh, threshold=2) for pdh in prot_dhash):
                skipped_leak += 1
                continue
            if any(footprints_overlap(row.get("footprint"), pfp) for pfp in prot_fp):
                skipped_leak += 1
                continue

            stats, _ = extract_physical_summary(row)
            pos_ratio = row["positive_pixels"] / max(1, row["valid_pixels"])
            ctype, cues = _classify_case_type(pos_ratio, stats)
            buckets[ctype].append((row, stats, cues))

        # 每种原型均衡轮询挑选 per_region 条
        picked: list[tuple[dict[str, Any], dict[str, Any], str, list[str]]] = []
        bucket_names = sorted(buckets.keys())
        while len(picked) < args.per_region and any(buckets[b] for b in bucket_names):
            for b in bucket_names:
                if len(picked) >= args.per_region:
                    break
                if buckets[b]:
                    row, stats, cues = buckets[b].pop(0)
                    picked.append((row, stats, b, cues))

        for row, stats, ctype, cues in picked:
            clean_desc = _clean_train_answer(row.get("answer", ""))
            summary_text = (
                f"区域{reg}，平均坡度{stats['mean_slope_deg']:.1f}度、高差{stats['relief_m']:.0f}米、"
                f"InSAR相对P95偏移{stats['p95_abs_los_deviation']:.1f}（{stats['insar_signal_quality']}）；"
                f"判别要点：{'，'.join(cues)}；参考描述：{clean_desc[:68]}"
            )
            cases.append(
                {
                    "case_id": f"C{idx_counter:02d}_{reg}",
                    "source_sample_id": row["id"],
                    "split": "train",
                    "region_id": reg,
                    "case_type": ctype,
                    "summary_text": summary_text,
                    "key_cues": cues,
                    "physical_vector": extract_physical_vector(stats),
                    "visual_vector": extract_visual_descriptor(row["images"], repo_root=ROOT),
                    "footprint": row.get("footprint"),
                    "image_sha256": row.get("image_sha256", ""),
                    "optical_sha256": row.get("optical_sha256", ""),
                    "dhash": row.get("dhash"),
                }
            )
            idx_counter += 1

    payload = {
        "schema_version": "case_prototypes_v2",
        "source_split": "train (multimodal-landslide-dataset, 4304 samples)",
        "anti_leakage_checked_against": len(protected),
        "skipped_potential_leakage": skipped_leak,
        "n_cases": len(cases),
        "region_counts": dict(collections.Counter(c["region_id"] for c in cases)),
        "case_type_counts": dict(collections.Counter(c["case_type"] for c in cases)),
        "cases": cases,
    }
    write_json(args.output, payload)
    print(
        "Built case store:",
        json.dumps(
            {k: v for k, v in payload.items() if k != "cases"},
            ensure_ascii=False,
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
