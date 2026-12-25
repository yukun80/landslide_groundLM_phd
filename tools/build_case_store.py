"""从训练集构建双模态案例原型库（cases.json）：含 4 类正样本、负样本与拒答原型，严格五重防泄漏。"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

from xiaomi_lens.rag.case_store import (
    ABSTENTION_CASE_TYPE,
    NEGATIVE_CASE_TYPE,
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

JsonObject = dict[str, object]

FULL_DATASET_DIR = ROOT / "datasets/landslide_lens_full_positive_v1"
DEFAULT_OUTPUT = ROOT / "datasets/formal_benchmark_v2/rag/cases.json"
DEFAULT_FORMAL_CANDIDATES = ROOT / "datasets/formal_benchmark_v2/formal_candidates.jsonl"
DEFAULT_TRAIN_NEG_POOL = ROOT / "datasets/formal_benchmark_v2/train_negative_pool.jsonl"
DEFAULT_TRAIN_SUPPLEMENT = ROOT / "datasets/formal_benchmark_v2/train_neg_abstain_supplement.jsonl"
REGIONS = ("Loess", "SiC", "XiZ")


def clean_train_answer(answer_text: str) -> str:
    """移除训练答案中的坐标框与特殊掩码标记，保留自然语言描述。"""
    return re.sub(r"<bbox>.*?</bbox>|<\|[^>]+\|>", "", str(answer_text or "")).strip()


def classify_positive_case_type(
    positive_ratio: float,
    stats: dict[str, object],
) -> tuple[str, list[str]]:
    """根据目标占比、坡度与 InSAR 质量将正样本归入 4 类典型原型。"""
    slope_deg = float(stats["mean_slope_deg"])
    p95_deviation = float(stats["p95_abs_los_deviation"])
    signal_quality = str(stats["insar_signal_quality"])
    if positive_ratio < 0.025 and slope_deg >= 18.0:
        return "隐蔽小目标陡坡滑坡", ["小目标边界易漏检", "结合陡坡地形折线收敛"]
    elif p95_deviation >= 18.0 and signal_quality == "normal":
        return "显著形变线索滑坡", ["InSAR局部相对偏移明显", "结合形变异常区与光学纹理联合勾绘"]
    elif signal_quality in ("weak_flat", "noisy_or_decorrelated"):
        return "弱InSAR光学主导滑坡", ["InSAR线索弱或偏噪", "以光学裸露色调反差与DEM坡形为主"]
    else:
        return "常规多源一致滑坡", ["光学边界相对清晰", "地形起伏与滑体位置一致"]


from xiaomi_lens.rag.isolation import ExclusionIndex, MULTI, benchmark_rows, demo_records, source_name


def load_protected_records(paths: list[Path]) -> list[JsonObject]:
    """汇总测试集、验证集与正式/试点基准记录用于五重防泄漏比对。"""
    records: list[JsonObject] = []
    for file_path in paths:
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        elif file_path.suffix == ".jsonl":
            for row in jsonlines(file_path):
                if row.get("source") in (None, "multimodal-landslide-dataset"):
                    records.append(row)
                else:
                    pass
        elif file_path.suffix == ".json":
            if file_path.name == "snapshot.json":
                records.extend(demo_records(file_path))
                continue
            payload: object = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("samples"), list):
                records.extend(payload["samples"])
            else:
                pass
        else:
            pass
    return records


def is_record_leaked(
    record: JsonObject,
    protected_ids: set[str],
    protected_image_hashes: set[str],
    protected_optical_hashes: set[str],
    protected_dhashes: list[int],
    protected_footprints: list[list[float]],
    buffer_deg: float,
) -> bool:
    """检查候选原型是否与受保护评估集合存在任一维度泄漏。"""
    rec_id = str(record.get("id", ""))
    rec_source_id = str(record.get("source_sample_id", rec_id))
    if rec_id in protected_ids or rec_source_id in protected_ids:
        return True
    else:
        pass

    img_sha = str(record.get("image_sha256", "")).strip()
    opt_sha = str(record.get("optical_sha256", "")).strip()
    if (img_sha and img_sha in protected_image_hashes) or (
        opt_sha and opt_sha in protected_optical_hashes
    ):
        return True
    else:
        pass

    raw_dh = record.get("dhash")
    if isinstance(raw_dh, int) and any(
        dhash_close(raw_dh, prot_dh, threshold=2) for prot_dh in protected_dhashes
    ):
        return True
    else:
        pass

    raw_fp = record.get("footprint")
    if isinstance(raw_fp, list) and len(raw_fp) >= 4:
        fp_coords = [float(coord) for coord in raw_fp[:4]]
        if any(
            footprints_overlap(fp_coords, prot_fp, buffer_deg=buffer_deg)
            for prot_fp in protected_footprints
        ):
            return True
        else:
            pass
    else:
        pass
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建训练集精选双模态案例原型库 cases.json（含正/负/拒答原型）")
    parser.add_argument("--train-jsonl", type=Path, default=FULL_DATASET_DIR / "train.jsonl")
    parser.add_argument("--test-jsonl", type=Path, default=FULL_DATASET_DIR / "test.jsonl")
    parser.add_argument("--val-jsonl", type=Path, default=FULL_DATASET_DIR / "val.jsonl")
    parser.add_argument("--pilot-candidates", type=Path, default=DEFAULT_FORMAL_CANDIDATES)
    parser.add_argument("--extra-protected", type=Path, nargs="*", default=[])
    parser.add_argument("--train-neg-pool", type=Path, default=DEFAULT_TRAIN_NEG_POOL)
    parser.add_argument("--train-abstain-pool", type=Path, default=DEFAULT_TRAIN_SUPPLEMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-region", type=int, default=12, help="每区域正样本原型数（4类均衡）")
    parser.add_argument("--neg-per-region", type=int, default=4, help="每区域真实无滑坡负样本原型数")
    parser.add_argument("--abstain-per-region", type=int, default=3, help="每区域极端遮挡/失相干拒答原型数")
    parser.add_argument("--buffer-deg", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261209)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    buffer_deg = float(args.buffer_deg)

    train_rows = [
        row
        for row in jsonlines(args.train_jsonl)
        if source_name(row)==MULTI and row.get("split")=="train"
    ]
    protected_paths = [
        args.test_jsonl,
        args.val_jsonl,
        args.pilot_candidates,
        ROOT / "datasets/formal_benchmark_v2/benchmark.json",
        *list(args.extra_protected),
    ]
    benchmark_rows([ROOT / "datasets/formal_benchmark_v2/benchmark.json"])
    protected = load_protected_records(protected_paths+list((ROOT/"outputs/anymod_demo").glob("*/snapshot.json")))
    index = ExclusionIndex(protected,buffer_deg)
    train_rows = [r for r in train_rows if r.get("footprint") and not index.conflict(r)]
    parents = {r["id"]:r for r in train_rows}
    def accept_derived(row):
        return (source_name(row,parents)==MULTI and row.get("source_sample_id") in parents
                and row.get("footprint") and not index.conflict(row))


    protected_ids: set[str] = set()
    protected_image_hashes: set[str] = set()
    protected_optical_hashes: set[str] = set()
    protected_dhashes: list[int] = []
    protected_footprints: list[list[float]] = []

    for rec in protected:
        if rec.get("id"):
            protected_ids.add(str(rec["id"]))
        else:
            pass
        if rec.get("source_sample_id"):
            protected_ids.add(str(rec["source_sample_id"]))
        else:
            pass
        if rec.get("image_sha256"):
            protected_image_hashes.add(str(rec["image_sha256"]))
        else:
            pass
        if rec.get("optical_sha256"):
            protected_optical_hashes.add(str(rec["optical_sha256"]))
        else:
            pass
        if isinstance(rec.get("dhash"), int):
            protected_dhashes.append(int(rec["dhash"]))
        else:
            pass
        raw_fp = rec.get("footprint")
        if isinstance(raw_fp, list) and len(raw_fp) >= 4:
            protected_footprints.append([float(coord) for coord in raw_fp[:4]])
        else:
            pass

    cases: list[JsonObject] = []
    skipped_leak = 0
    case_counter = 1
    used_source_ids: set[str] = set()

    # 1. 每区域均衡挑选 4 类正样本原型（严格来自 train.jsonl）。
    by_region: dict[str, list[JsonObject]] = collections.defaultdict(list)
    for row in train_rows:
        by_region[str(row["source_record"]["region"])].append(row)

    for region in REGIONS:
        region_pool = list(by_region[region])
        rng.shuffle(region_pool)
        buckets: dict[str, list[tuple[JsonObject, dict[str, object], list[str]]]] = (
            collections.defaultdict(list)
        )
        for row in region_pool[:280]:
            if is_record_leaked(
                row,
                protected_ids,
                protected_image_hashes,
                protected_optical_hashes,
                protected_dhashes,
                protected_footprints,
                buffer_deg,
            ):
                skipped_leak += 1
                continue
            else:
                pass
            stats, _ = extract_physical_summary(row)
            pos_ratio = float(row["positive_pixels"]) / max(1, int(row["valid_pixels"]))
            case_type, cues = classify_positive_case_type(pos_ratio, stats)
            buckets[case_type].append((row, stats, cues))

        picked_pos: list[tuple[JsonObject, dict[str, object], str, list[str]]] = []
        bucket_names = sorted(buckets.keys())
        while len(picked_pos) < args.per_region and any(buckets[name] for name in bucket_names):
            for name in bucket_names:
                if len(picked_pos) >= args.per_region:
                    break
                else:
                    pass
                if buckets[name]:
                    row, stats, cues = buckets[name].pop(0)
                    picked_pos.append((row, stats, name, cues))
                else:
                    pass

        for row, stats, case_type, cues in picked_pos:
            clean_desc = clean_train_answer(str(row.get("answer", "")))
            summary_text = (
                f"区域{region}，平均坡度{float(stats['mean_slope_deg']):.1f}度、高差{float(stats['relief_m']):.0f}米、"
                f"InSAR相对P95偏移{float(stats['p95_abs_los_deviation']):.1f}（{stats['insar_signal_quality']}）；"
                f"判别要点：{'，'.join(cues)}；参考描述：{clean_desc[:68]}"
            )
            used_source_ids.add(str(row["id"]))
            cases.append(
                {
                    "case_id": f"C{case_counter:02d}_{region}",
                    "source_sample_id": str(row["id"]),
                    "split": "train",
                    "region_id": region,
                    "case_type": case_type,
                    "summary_text": summary_text,
                    "key_cues": cues,
                    "physical_vector": extract_physical_vector(stats),
                    "visual_vector": extract_visual_descriptor(row["images"], repo_root=ROOT),
                    "footprint": row.get("footprint"),
                    "image_sha256": str(row.get("image_sha256", "")),
                    "optical_sha256": str(row.get("optical_sha256", "")),
                    "dhash": row.get("dhash"),
                }
            )
            case_counter += 1

    # 2. 新增真实无滑坡易混淆负样本原型（negative_confusion，来自空间隔离训练负样本池）。
    if args.neg_per_region > 0 and args.train_neg_pool.exists():
        neg_pool = [
            row for row in jsonlines(args.train_neg_pool) if str(row.get("split", "")) == "train"
        ]
        neg_by_region: dict[str, list[JsonObject]] = collections.defaultdict(list)
        for row in filter(accept_derived,neg_pool):
            neg_by_region[str(row["region_id"])].append(row)

        for region in REGIONS:
            region_negs = list(neg_by_region[region])
            # 优先挑选坡度较陡或光学对比度较高的易混淆难负例，提升防误报示范效果。
            region_negs.sort(
                key=lambda item: (
                    -float(item["physical_stats"]["mean_slope_deg"]),
                    -float(item["physical_stats"]["optical_contrast_std"]),
                    str(item["id"]),
                )
            )
            picked_neg_count = 0
            for row in region_negs:
                if picked_neg_count >= args.neg_per_region:
                    break
                else:
                    pass
                if str(row["id"]) in used_source_ids or is_record_leaked(
                    row,
                    protected_ids,
                    protected_image_hashes,
                    protected_optical_hashes,
                    protected_dhashes,
                    protected_footprints,
                    buffer_deg,
                ):
                    skipped_leak += 1
                    continue
                else:
                    pass
                stats = row["physical_stats"]
                cues = ["无滑坡后壁陡坎与裸露滑体", "自然坡面/裸岩/林地阴影排除", "输出未检测到滑坡且零掩膜"]
                summary_text = (
                    f"区域{region}易混淆无滑坡样本，平均坡度{float(stats['mean_slope_deg']):.1f}度、"
                    f"高差{float(stats['relief_m']):.0f}米、InSAR信号{stats['insar_signal_quality']}；"
                    "光学无滑坡诊断要素且未见坡体耦合异常，正确示范：[判断状态] 可判断：未检测到滑坡；[定位区域] 无。"
                )
                used_source_ids.add(str(row["id"]))
                cases.append(
                    {
                        "case_id": f"CN{case_counter:02d}_{region}",
                        "source_sample_id": str(row["source_sample_id"]),
                        "split": "train",
                        "region_id": region,
                        "case_type": NEGATIVE_CASE_TYPE,
                        "summary_text": summary_text,
                        "key_cues": cues,
                        "physical_vector": extract_physical_vector(stats),
                        "visual_vector": extract_visual_descriptor(row["images"], repo_root=ROOT),
                        "footprint": row.get("footprint"),
                        "image_sha256": str(row.get("image_sha256", "")),
                        "optical_sha256": str(row.get("optical_sha256", "")),
                        "dhash": row.get("dhash"),
                    }
                )
                case_counter += 1
                picked_neg_count += 1
    else:
        pass

    # 3. 新增极端遮挡/失相干拒答原型（evidence_insufficient，来自训练集退化补充切片）。
    if args.abstain_per_region > 0 and args.train_abstain_pool.exists():
        abstain_pool = [
            row
            for row in jsonlines(args.train_abstain_pool)
            if str(row.get("split", "")) == "train"
            and str(row.get("scene_type", "")) == ABSTENTION_CASE_TYPE
        ]
        abstain_by_region: dict[str, list[JsonObject]] = collections.defaultdict(list)
        for row in filter(accept_derived,abstain_pool):
            abstain_by_region[str(row["region_id"])].append(row)

        for region in REGIONS:
            region_abstain = list(abstain_by_region[region])
            rng.shuffle(region_abstain)
            picked_abs_count = 0
            for row in region_abstain:
                if picked_abs_count >= args.abstain_per_region:
                    break
                else:
                    pass
                src_id = str(row.get("source_sample_id", row["id"]))
                if src_id in used_source_ids or is_record_leaked(
                    row,
                    protected_ids,
                    protected_image_hashes,
                    protected_optical_hashes,
                    protected_dhashes,
                    protected_footprints,
                    buffer_deg,
                ):
                    skipped_leak += 1
                    continue
                else:
                    pass
                stats = row["physical_stats"]
                cues = ["光学大面积遮挡/低有效覆盖", "InSAR严重失相干或低覆盖", "强制拒答且输出零掩膜"]
                summary_text = (
                    f"区域{region}极端退化拒答原型，光学有效覆盖仅{float(stats['optical_valid_ratio']) * 100:.1f}%、"
                    f"InSAR有效覆盖{float(stats['insar_valid_ratio']) * 100:.1f}%且高频噪点比{float(stats['insar_noise_ratio']):.2f}；"
                    "多源观测均失效，严禁硬猜滑坡范围，正确示范：[判断状态] 无法判断（证据不足）；[定位区域] 无。"
                )
                used_source_ids.add(src_id)
                cases.append(
                    {
                        "case_id": f"CA{case_counter:02d}_{region}",
                        "source_sample_id": str(row["id"]),
                        "split": "train",
                        "region_id": region,
                        "case_type": ABSTENTION_CASE_TYPE,
                        "summary_text": summary_text,
                        "key_cues": cues,
                        "physical_vector": extract_physical_vector(stats),
                        "visual_vector": extract_visual_descriptor(row["images"], repo_root=ROOT),
                        "footprint": row.get("footprint"),
                        "image_sha256": str(row.get("image_sha256", "")),
                        "optical_sha256": str(row.get("optical_sha256", "")),
                        "dhash": row.get("dhash"),
                    }
                )
                case_counter += 1
                picked_abs_count += 1
    else:
        pass

    payload: JsonObject = {
        "schema_version": "case_prototypes_v3",
        "source_split": "train (multimodal positive + spatially isolated train negatives + train degraded abstentions)",
        "buffer_deg": buffer_deg,
        "anti_leakage_checked_against": len(protected),
        "skipped_potential_leakage": skipped_leak,
        "n_cases": len(cases),
        "region_counts": dict(collections.Counter(str(c["region_id"]) for c in cases)),
        "case_type_counts": dict(collections.Counter(str(c["case_type"]) for c in cases)),
        "cases": cases,
    }
    write_json(args.output, payload)
    print(
        "Built case store:",
        json.dumps(
            {key: value for key, value in payload.items() if key != "cases"},
            ensure_ascii=False,
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
