"""低质量与负样本物理剪切隔离工具：支持预演 (--dry-run)、执行 (--execute) 与回滚 (--rollback)。"""

from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from xiaomi_lens.train.data.domain import ROOT, jsonlines, write_json

logger = logging.getLogger(__name__)

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject = dict[str, JsonValue]

FULL_POS_DIR = ROOT / "datasets/landslide_lens_full_positive_v1"
FULL_POS_REVIEW_DIR = ROOT / "datasets/landslide_lens_full_positive_v1_to_review"
FORMAL_V2_DIR = ROOT / "datasets/formal_benchmark_v2"
FORMAL_V2_REVIEW_DIR = ROOT / "datasets/formal_benchmark_v2_to_review"
SCREENING_DIR = ROOT / "outputs/quality_screening"

FULL_POS_REL = "datasets/landslide_lens_full_positive_v1"
FULL_POS_REV_REL = "datasets/landslide_lens_full_positive_v1_to_review"
FORMAL_V2_REL = "datasets/formal_benchmark_v2"
FORMAL_V2_REV_REL = "datasets/formal_benchmark_v2_to_review"


def resolve_repo_path(path_like: str | Path) -> Path:
    """将仓库相对路径解析为绝对路径。"""
    candidate = Path(path_like)
    return candidate if candidate.is_absolute() else (ROOT / candidate)


def sha256_bytes(data: bytes) -> str:
    """计算字节串 SHA256 摘要。"""
    return hashlib.sha256(data).hexdigest()


def rewrite_rel_prefix(value: str, old_prefix: str, new_prefix: str) -> str:
    """将仓库相对路径前缀替换为目标目录前缀。"""
    if value.startswith(old_prefix):
        return new_prefix + value[len(old_prefix) :]
    else:
        return value


def rewrite_positive_row_paths(row: JsonObject, old_prefix: str, new_prefix: str) -> JsonObject:
    """深拷贝并重写正样本清单条目中的磁盘路径前缀，便于 _to_review 独立加载。"""
    copied: JsonObject = json.loads(json.dumps(row, ensure_ascii=False))
    if isinstance(copied.get("images"), list):
        copied["images"] = [rewrite_rel_prefix(str(p), old_prefix, new_prefix) for p in copied["images"]]
    else:
        pass
    for key in ("mask", "valid"):
        if isinstance(copied.get(key), str):
            copied[key] = rewrite_rel_prefix(str(copied[key]), old_prefix, new_prefix)
        else:
            pass
    raw_files = copied.get("raw_files")
    if isinstance(raw_files, dict):
        copied["raw_files"] = {
            k: rewrite_rel_prefix(str(v), old_prefix, new_prefix) for k, v in raw_files.items()
        }
    else:
        pass
    files_map = copied.get("files")
    if isinstance(files_map, dict):
        copied["files"] = {
            rewrite_rel_prefix(str(k), old_prefix, new_prefix): v for k, v in files_map.items()
        }
    else:
        pass
    return copied


def rewrite_formal_row_paths(
    row: JsonObject,
    sample_id: str,
    is_shared_positive: bool,
    is_supplement: bool,
) -> JsonObject:
    """重写 formal_benchmark_v2_to_review 内条目的路径，保证自包含无外部断链。"""
    copied: JsonObject = json.loads(json.dumps(row, ensure_ascii=False))
    if is_shared_positive:
        images_obj = copied.get("images")
        n_views = len(images_obj) if isinstance(images_obj, list) else 1
        copied["images"] = [f"{FORMAL_V2_REV_REL}/samples/{sample_id}/view_{i}.png" for i in range(n_views)]
        copied["mask"] = f"{FORMAL_V2_REV_REL}/samples/{sample_id}/mask.png"
        copied["valid"] = f"{FORMAL_V2_REV_REL}/samples/{sample_id}/valid.png"
        if isinstance(copied.get("raw_h5"), str):
            copied["raw_h5"] = rewrite_rel_prefix(str(copied["raw_h5"]), FULL_POS_REL, FULL_POS_REV_REL)
        else:
            pass
    elif is_supplement:
        if isinstance(copied.get("images"), list):
            copied["images"] = [
                rewrite_rel_prefix(str(p), FORMAL_V2_REL, FORMAL_V2_REV_REL) for p in copied["images"]
            ]
        else:
            pass
        for key in ("mask", "valid", "raw_h5"):
            if isinstance(copied.get(key), str):
                copied[key] = rewrite_rel_prefix(str(copied[key]), FORMAL_V2_REL, FORMAL_V2_REV_REL)
            else:
                pass
    else:
        if isinstance(copied.get("images"), list):
            copied["images"] = [
                rewrite_rel_prefix(str(p), FORMAL_V2_REL, FORMAL_V2_REV_REL) for p in copied["images"]
            ]
        else:
            pass
        for key in ("mask", "valid", "raw_h5"):
            if isinstance(copied.get(key), str):
                copied[key] = rewrite_rel_prefix(str(copied[key]), FORMAL_V2_REL, FORMAL_V2_REV_REL)
            else:
                pass
    if isinstance(copied.get("panel_image"), str):
        copied["panel_image"] = rewrite_rel_prefix(str(copied["panel_image"]), FORMAL_V2_REL, FORMAL_V2_REV_REL)
    else:
        pass
    return copied


def assign_priority(score_rec: JsonObject | None, is_nonpos: bool) -> str:
    """生成标准化待核查优先级标签。"""
    if is_nonpos:
        return "P0_corrupt_or_zero_iou"
    elif score_rec is None or not bool(score_rec.get("integrity_ok", True)) or float(score_rec.get("iou", 0.0)) == 0.0:
        return "P0_corrupt_or_zero_iou"
    elif float(score_rec.get("iou", 0.0)) < 0.3:
        return "P1_iou_under_0.3"
    else:
        return "P2_iou_0.3_to_0.5"


def render_diagnostic_quad(row: JsonObject, pred_mask_path: Path | None, title: str, out_path: Path) -> None:
    """渲染 RGB | GT叠加 | Pred叠加 | 辅助图 四联诊断图。"""
    tile_size = 256
    images_obj = row.get("images")
    if not isinstance(images_obj, list) or not images_obj:
        return
    else:
        pass
    opt_path = resolve_repo_path(str(images_obj[-1]))
    mask_path = resolve_repo_path(str(row["mask"]))
    if not opt_path.exists() or not mask_path.exists():
        return
    else:
        pass
    with Image.open(opt_path) as opt_im:
        rgb_im = opt_im.convert("RGB")
        rgb_arr = np.asarray(rgb_im)
    gt_arr = np.asarray(Image.open(mask_path)) > 0
    if pred_mask_path is not None and pred_mask_path.exists():
        pred_arr = np.asarray(Image.open(pred_mask_path)) > 0
    else:
        pred_arr = np.zeros(gt_arr.shape, dtype=bool)

    def tint_overlay(mask_bool: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
        out = rgb_arr.copy()
        if mask_bool.shape[:2] == out.shape[:2] and mask_bool.any():
            tint = np.array(color, dtype=np.float32)
            out[mask_bool] = (out[mask_bool].astype(np.float32) * 0.5 + tint * 0.5).astype(np.uint8)
        else:
            pass
        return Image.fromarray(out).resize((tile_size, tile_size))

    rgb_tile = rgb_im.resize((tile_size, tile_size))
    gt_tile = tint_overlay(gt_arr, (40, 220, 80))
    pred_tile = tint_overlay(pred_arr, (255, 50, 40))
    if len(images_obj) > 1 and resolve_repo_path(str(images_obj[0])).exists():
        with Image.open(resolve_repo_path(str(images_obj[0]))) as aux_im:
            aux_tile = aux_im.convert("RGB").resize((tile_size, tile_size))
    else:
        aux_tile = Image.new("RGB", (tile_size, tile_size), (30, 30, 30))

    canvas = Image.new("RGB", (tile_size * 4, tile_size + 28), (18, 18, 18))
    canvas.paste(rgb_tile, (0, 28))
    canvas.paste(gt_tile, (tile_size, 28))
    canvas.paste(pred_tile, (tile_size * 2, 28))
    canvas.paste(aux_tile, (tile_size * 3, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill=(240, 240, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def collect_quarantine_plan(nonpos_policy: str) -> JsonObject:
    """加载筛选分数与非正例核查结论，构建完整的干跑剪切方案。"""
    scores_path = SCREENING_DIR / "full_positive_v1_scores.jsonl"
    if not scores_path.exists():
        raise FileNotFoundError(f"未找到正样本筛选结果: {scores_path}")
    else:
        pass
    score_rows = jsonlines(scores_path)
    scores_by_id = {str(r["id"]): r for r in score_rows}

    defects_file = SCREENING_DIR / "confirmed_nonpos_defects.json"
    confirmed_defects: dict[str, list[str]] = {}
    if defects_file.exists():
        loaded_defects = json.loads(defects_file.read_text(encoding="utf-8"))
        if isinstance(loaded_defects, dict):
            for sid, reason in loaded_defects.items():
                confirmed_defects[str(sid)] = [str(reason)]
        else:
            pass
    else:
        pass

    full_splits: dict[str, list[JsonObject]] = {}
    all_full_rows: dict[str, JsonObject] = {}
    for split in ("train", "val", "test"):
        rows = jsonlines(FULL_POS_DIR / f"{split}.jsonl")
        full_splits[split] = rows
        for row in rows:
            all_full_rows[str(row["id"])] = row

    missing_scores = sorted(set(all_full_rows) - set(scores_by_id))
    if missing_scores:
        raise RuntimeError(f"尚有 {len(missing_scores)} 条正样本未完成筛选: {missing_scores[:5]}")
    else:
        pass

    quarantined_pos_ids = {
        sid for sid, rec in scores_by_id.items() if str(rec.get("decision")) != "keep"
    }

    benchmark_data = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))
    bench_samples: list[JsonObject] = list(benchmark_data["samples"])
    supp_rows = jsonlines(FORMAL_V2_DIR / "train_neg_abstain_supplement.jsonl")
    neg_pool_rows = jsonlines(FORMAL_V2_DIR / "train_negative_pool.jsonl")
    cases_data = json.loads((FORMAL_V2_DIR / "rag/cases.json").read_text(encoding="utf-8"))

    def should_quarantine_nonpos(row: JsonObject) -> tuple[bool, list[str]]:
        sid = str(row["id"])
        scene = str(row.get("scene_type", ""))
        is_neg = bool(row.get("is_negative", False)) or scene == "negative_confusion"
        if nonpos_policy == "all_nonpos":
            return True, ["policy_all_nonpos", f"scene:{scene}"]
        elif nonpos_policy == "all_negatives" and is_neg:
            return True, ["policy_all_negatives", "negative_confusion"]
        elif sid in confirmed_defects:
            return True, ["confirmed_defect"] + confirmed_defects[sid]
        else:
            return False, []

    bench_quarantine_ids: set[str] = set()
    bench_quarantine_reasons: dict[str, list[str]] = {}
    for sample in bench_samples:
        sid = str(sample["id"])
        scene = str(sample.get("scene_type", ""))
        if scene in ("regular", "hidden_conflict"):
            if sid in quarantined_pos_ids:
                bench_quarantine_ids.add(sid)
                bench_quarantine_reasons[sid] = list(scores_by_id[sid].get("defect_tags", []))
            else:
                pass
        else:
            q_flag, reasons = should_quarantine_nonpos(sample)
            if q_flag:
                bench_quarantine_ids.add(sid)
                bench_quarantine_reasons[sid] = reasons
            else:
                pass

    supp_quarantine_ids: set[str] = set()
    supp_reasons: dict[str, list[str]] = {}
    for row in supp_rows:
        sid = str(row["id"])
        q_flag, reasons = should_quarantine_nonpos(row)
        if q_flag:
            supp_quarantine_ids.add(sid)
            supp_reasons[sid] = reasons
        else:
            pass

    neg_pool_quarantine_ids: set[str] = set()
    for row in neg_pool_rows:
        sid = str(row["id"])
        q_flag, reasons = should_quarantine_nonpos(row)
        if q_flag:
            neg_pool_quarantine_ids.add(sid)
            supp_reasons.setdefault(sid, reasons)
        else:
            pass

    quarantined_case_ids: set[str] = set()
    case_reasons: dict[str, str] = {}
    for case in cases_data["cases"]:
        cid = str(case["case_id"])
        src_sid = str(case.get("source_sample_id", ""))
        ctype = str(case.get("case_type", ""))
        if ctype == "negative_confusion":
            if nonpos_policy in ("all_negatives", "all_nonpos") or src_sid in neg_pool_quarantine_ids:
                quarantined_case_ids.add(cid)
                case_reasons[cid] = "negative_sample_quarantined"
            else:
                pass
        elif ctype == "evidence_insufficient":
            if nonpos_policy == "all_nonpos" or src_sid in supp_quarantine_ids:
                quarantined_case_ids.add(cid)
                case_reasons[cid] = "abstain_sample_quarantined"
            else:
                pass
        else:
            if src_sid in quarantined_pos_ids:
                quarantined_case_ids.add(cid)
                case_reasons[cid] = "train_positive_quarantined"
            else:
                pass

    # 计算两集统计明细
    pos_stats: dict[str, dict[str, int]] = {}
    for split, rows in full_splits.items():
        for row in rows:
            src = str(row["source"])
            bucket = f"{split}:{src}"
            if bucket not in pos_stats:
                pos_stats[bucket] = {"total": 0, "keep": 0, "quarantine": 0}
            else:
                pass
            pos_stats[bucket]["total"] += 1
            if str(row["id"]) in quarantined_pos_ids:
                pos_stats[bucket]["quarantine"] += 1
            else:
                pos_stats[bucket]["keep"] += 1

    bench_stats: dict[str, dict[str, int]] = {}
    for sample in bench_samples:
        scene = str(sample["scene_type"])
        if scene not in bench_stats:
            bench_stats[scene] = {"total": 0, "keep": 0, "quarantine": 0}
        else:
            pass
        bench_stats[scene]["total"] += 1
        if str(sample["id"]) in bench_quarantine_ids:
            bench_stats[scene]["quarantine"] += 1
        else:
            bench_stats[scene]["keep"] += 1

    plan: JsonObject = {
        "nonpos_policy": nonpos_policy,
        "full_positive_v1": {
            "total": len(all_full_rows),
            "keep": len(all_full_rows) - len(quarantined_pos_ids),
            "quarantine": len(quarantined_pos_ids),
            "quarantine_rate": round(len(quarantined_pos_ids) / max(1, len(all_full_rows)), 4),
            "breakdown": pos_stats,
            "quarantine_ids": sorted(quarantined_pos_ids),
        },
        "formal_benchmark_v2": {
            "benchmark_total": len(bench_samples),
            "benchmark_keep": len(bench_samples) - len(bench_quarantine_ids),
            "benchmark_quarantine": len(bench_quarantine_ids),
            "benchmark_breakdown": bench_stats,
            "benchmark_quarantine_ids": sorted(bench_quarantine_ids),
            "benchmark_quarantine_reasons": bench_quarantine_reasons,
            "supplement_total": len(supp_rows),
            "supplement_keep": len(supp_rows) - len(supp_quarantine_ids),
            "supplement_quarantine": len(supp_quarantine_ids),
            "neg_pool_total": len(neg_pool_rows),
            "neg_pool_keep": len(neg_pool_rows) - len(neg_pool_quarantine_ids),
            "neg_pool_quarantine": len(neg_pool_quarantine_ids),
            "rag_cases_total": len(cases_data["cases"]),
            "rag_cases_keep": len(cases_data["cases"]) - len(quarantined_case_ids),
            "rag_cases_quarantine": len(quarantined_case_ids),
            "rag_cases_quarantine_reasons": case_reasons,
        },
    }
    return plan


def write_jsonl(path: Path, rows: list[JsonObject]) -> None:
    """原子写出 JSONL 文件，若原路径是软链则先解除软链绝不穿透修改原件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    else:
        pass
    tmp = path.with_suffix(".jsonl.partial")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def execute_quarantine(nonpos_policy: str) -> None:
    """执行物理剪切、清单刷新与标准化 *_to_review 目录构建。"""
    plan = collect_quarantine_plan(nonpos_policy=nonpos_policy)
    scores_by_id = {str(r["id"]): r for r in jsonlines(SCREENING_DIR / "full_positive_v1_scores.jsonl")}
    quarantine_pos_ids = set(plan["full_positive_v1"]["quarantine_ids"])  # type: ignore[index]
    bench_q_ids = set(plan["formal_benchmark_v2"]["benchmark_quarantine_ids"])  # type: ignore[index]
    bench_q_reasons: dict[str, list[str]] = plan["formal_benchmark_v2"]["benchmark_quarantine_reasons"]  # type: ignore[index]

    FULL_POS_REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    FORMAL_V2_REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    move_ledger: list[dict[str, str]] = []
    copy_ledger: list[dict[str, str]] = []

    def move_dir(src: Path, dst: Path) -> None:
        if not src.exists():
            return
        else:
            pass
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        else:
            pass
        shutil.move(str(src), str(dst))
        move_ledger.append(
            {"src": str(src.relative_to(ROOT)), "dst": str(dst.relative_to(ROOT)), "kind": "dir"}
        )

    def move_file(src: Path, dst: Path) -> None:
        if not src.exists():
            return
        else:
            pass
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        move_ledger.append(
            {"src": str(src.relative_to(ROOT)), "dst": str(dst.relative_to(ROOT)), "kind": "file"}
        )

    # 1. 核心集 1 (landslide_lens_full_positive_v1) 物理剪切与清单刷新
    retained_pos_rows: list[JsonObject] = []
    quarantined_pos_by_split: dict[str, list[JsonObject]] = {"train": [], "val": [], "test": []}
    retained_pos_by_split: dict[str, list[JsonObject]] = {"train": [], "val": [], "test": []}
    pos_review_queue: list[JsonObject] = []

    for split in ("train", "val", "test"):
        rows = jsonlines(FULL_POS_DIR / f"{split}.jsonl")
        for row in rows:
            sid = str(row["id"])
            source = str(row["source"])
            if sid in quarantine_pos_ids:
                src_sample_dir = FULL_POS_DIR / "samples" / sid
                dst_sample_dir = FULL_POS_REVIEW_DIR / "samples" / sid
                move_dir(src_sample_dir, dst_sample_dir)

                src_raw_dir = FULL_POS_DIR / "raw" / source / sid
                dst_raw_dir = FULL_POS_REVIEW_DIR / "raw" / source / sid
                move_dir(src_raw_dir, dst_raw_dir)

                pred_src = SCREENING_DIR / "pred_masks" / f"{sid}.png"
                pred_dst = FULL_POS_REVIEW_DIR / "pred_masks" / f"{sid}.png"
                if pred_src.exists():
                    pred_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(pred_src, pred_dst)
                    pred_rel = str(pred_dst.relative_to(ROOT))
                else:
                    pred_rel = ""

                rewritten = rewrite_positive_row_paths(row, FULL_POS_REL, FULL_POS_REV_REL)
                quarantined_pos_by_split[split].append(rewritten)

                sc = scores_by_id[sid]
                pos_review_queue.append(
                    {
                        "id": sid,
                        "source_dataset": "landslide_lens_full_positive_v1",
                        "original_split": split,
                        "source": source,
                        "scene_type": "positive",
                        "screening_model": "Xiaomi-Lens-0 + full-merged-finetune-prefetch1/best.pt (rgb_only=False)",
                        "screening_iou": round(float(sc["iou"]), 6),
                        "screening_dice": round(float(sc["dice"]), 6),
                        "true_pixels": int(sc["true_pixels"]),
                        "predicted_pixels": int(sc["predicted_pixels"]),
                        "valid_pixels": int(sc["valid_pixels"]),
                        "defect_tags": list(sc["defect_tags"]),
                        "priority": assign_priority(sc, is_nonpos=False),
                        "original_paths": {
                            "images": row.get("images"),
                            "mask": row.get("mask"),
                            "valid": row.get("valid"),
                            "raw_files": row.get("raw_files"),
                        },
                        "current_paths": {
                            "images": rewritten.get("images"),
                            "mask": rewritten.get("mask"),
                            "valid": rewritten.get("valid"),
                            "raw_files": rewritten.get("raw_files"),
                        },
                        "pred_mask_path": pred_rel,
                        "review_status": "pending",
                        "human_reviewed": False,
                    }
                )
            else:
                retained_pos_by_split[split].append(row)
                retained_pos_rows.append(row)

    # 解除顶层软链并写出清洗后清单（review/merged_descriptions/ 原件只读不动）
    manifest_sha: dict[str, str] = {}
    for split in ("train", "val", "test"):
        target_jsonl = FULL_POS_DIR / f"{split}.jsonl"
        write_jsonl(target_jsonl, retained_pos_by_split[split])
        manifest_sha[split] = sha256_bytes(target_jsonl.read_bytes())
        write_jsonl(FULL_POS_REVIEW_DIR / f"{split}.jsonl", quarantined_pos_by_split[split])

    if (FULL_POS_DIR / "prepared.jsonl").exists():
        retained_ids = {str(r["id"]) for r in retained_pos_rows}
        prep_kept = [r for r in jsonlines(FULL_POS_DIR / "prepared.jsonl") if str(r["id"]) in retained_ids]
        write_jsonl(FULL_POS_DIR / "prepared.jsonl", prep_kept)
    else:
        pass

    summary_path = FULL_POS_DIR / "summary.json"
    summary_obj = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary_obj.update(
        {
            "total": len(retained_pos_rows),
            "pre_screening_total": len(scores_by_id),
            "quarantined_total": len(quarantine_pos_ids),
            "quarantined_dir": FULL_POS_REV_REL,
            "counts": {s: len(retained_pos_by_split[s]) for s in ("train", "val", "test")},
            "quality_review": "step1_screened_iou_ge_0.5",
            "manifest_sha256": manifest_sha,
        }
    )
    write_json(summary_path, summary_obj)

    write_jsonl(FULL_POS_REVIEW_DIR / "review_queue.jsonl", pos_review_queue)
    # 为核心集 1 优先/代表性样本生成四联诊断图（P0 与 P1 各取代表）
    diag_candidates = sorted(
        pos_review_queue,
        key=lambda x: (str(x["priority"]), float(x["screening_iou"]), str(x["id"])),
    )[:120]
    row_lookup_rev = {
        str(r["id"]): r for split in ("train", "val", "test") for r in quarantined_pos_by_split[split]
    }
    for item in diag_candidates:
        sid = str(item["id"])
        rev_row = row_lookup_rev[sid]
        pred_file = ROOT / str(item["pred_mask_path"]) if item["pred_mask_path"] else None
        render_diagnostic_quad(
            rev_row,
            pred_file,
            f"{sid} ({item['source']}/{item['original_split']}) IoU={item['screening_iou']}",
            FULL_POS_REVIEW_DIR / "diagnostics" / f"{sid}_diag.png",
        )

    # 2. 核心集 2 (formal_benchmark_v2) 联动迁出与自包含物化
    benchmark_data = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))
    candidates_rows = jsonlines(FORMAL_V2_DIR / "formal_candidates.jsonl")
    cal_cache_rows = jsonlines(FORMAL_V2_DIR / "gemini4_calibration_cache.jsonl")
    stats_cache = json.loads((FORMAL_V2_DIR / "physical_stats_cache.json").read_text(encoding="utf-8"))

    kept_bench_samples: list[JsonObject] = []
    rev_bench_samples: list[JsonObject] = []
    formal_review_queue: list[JsonObject] = []

    for sample in benchmark_data["samples"]:
        sid = str(sample["id"])
        scene = str(sample.get("scene_type", ""))
        if sid in bench_q_ids:
            is_shared_pos = scene in ("regular", "hidden_conflict")
            if is_shared_pos:
                src_sample_dir = FULL_POS_REVIEW_DIR / "samples" / sid
                dst_sample_dir = FORMAL_V2_REVIEW_DIR / "samples" / sid
                if src_sample_dir.exists():
                    if dst_sample_dir.exists():
                        shutil.rmtree(dst_sample_dir)
                    else:
                        pass
                    shutil.copytree(src_sample_dir, dst_sample_dir)
                    copy_ledger.append(
                        {"src": str(src_sample_dir.relative_to(ROOT)), "dst": str(dst_sample_dir.relative_to(ROOT))}
                    )
                else:
                    pass
                pred_src = SCREENING_DIR / "pred_masks" / f"{sid}.png"
                pred_dst = FORMAL_V2_REVIEW_DIR / "pred_masks" / f"{sid}.png"
                if pred_src.exists():
                    pred_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(pred_src, pred_dst)
                    pred_rel = str(pred_dst.relative_to(ROOT))
                else:
                    pred_rel = ""
            else:
                move_dir(FORMAL_V2_DIR / "samples" / sid, FORMAL_V2_REVIEW_DIR / "samples" / sid)
                pred_rel = ""

            move_file(
                FORMAL_V2_DIR / "panels" / f"{sid}_panel.png",
                FORMAL_V2_REVIEW_DIR / "panels" / f"{sid}_panel.png",
            )
            rewritten = rewrite_formal_row_paths(sample, sid, is_shared_pos, is_supplement=False)
            rev_bench_samples.append(rewritten)

            sc = scores_by_id.get(sid) if is_shared_pos else None
            render_diagnostic_quad(
                rewritten,
                ROOT / pred_rel if pred_rel else None,
                f"{sid} | {scene} | {'IoU=' + str(round(float(sc['iou']), 3)) if sc else ','.join(bench_q_reasons.get(sid, []))}",
                FORMAL_V2_REVIEW_DIR / "diagnostics" / f"{sid}_diag.png",
            )
            formal_review_queue.append(
                {
                    "id": sid,
                    "source_dataset": "formal_benchmark_v2:benchmark",
                    "original_split": "test",
                    "source": str(sample.get("region_id", "")),
                    "scene_type": scene,
                    "screening_model": (
                        "Xiaomi-Lens-0 + full-merged-finetune-prefetch1/best.pt"
                        if is_shared_pos
                        else "nonpos_policy_and_audit"
                    ),
                    "screening_iou": round(float(sc["iou"]), 6) if sc else None,
                    "screening_dice": round(float(sc["dice"]), 6) if sc else None,
                    "true_pixels": int(sc["true_pixels"]) if sc else 0,
                    "predicted_pixels": int(sc["predicted_pixels"]) if sc else 0,
                    "valid_pixels": int(sc["valid_pixels"]) if sc else 0,
                    "defect_tags": bench_q_reasons.get(sid, []),
                    "priority": assign_priority(sc, is_nonpos=not is_shared_pos),
                    "original_paths": {"images": sample.get("images"), "mask": sample.get("mask"), "valid": sample.get("valid")},
                    "current_paths": {"images": rewritten.get("images"), "mask": rewritten.get("mask"), "valid": rewritten.get("valid")},
                    "pred_mask_path": pred_rel,
                    "review_status": "pending",
                    "human_reviewed": False,
                }
            )
        else:
            kept_bench_samples.append(sample)

    benchmark_data["samples"] = kept_bench_samples
    benchmark_data["n_total"] = len(kept_bench_samples)
    write_json(FORMAL_V2_DIR / "benchmark.json", benchmark_data)

    rev_benchmark_payload: JsonObject = {
        "schema_version": benchmark_data.get("schema_version", "formal_benchmark_v2"),
        "calibration_model": benchmark_data.get("calibration_model", ""),
        "n_total": len(rev_bench_samples),
        "samples": rev_bench_samples,
    }
    write_json(FORMAL_V2_REVIEW_DIR / "benchmark.json", rev_benchmark_payload)

    kept_cands = [r for r in candidates_rows if str(r["id"]) not in bench_q_ids]
    rev_cands = [
        rewrite_formal_row_paths(
            r,
            str(r["id"]),
            str(r.get("scene_type", "")) in ("regular", "hidden_conflict"),
            is_supplement=False,
        )
        for r in candidates_rows
        if str(r["id"]) in bench_q_ids
    ]
    write_jsonl(FORMAL_V2_DIR / "formal_candidates.jsonl", kept_cands)
    write_jsonl(FORMAL_V2_REVIEW_DIR / "formal_candidates.jsonl", rev_cands)

    kept_cal = [r for r in cal_cache_rows if str(r["id"]) not in bench_q_ids]
    rev_cal = [r for r in cal_cache_rows if str(r["id"]) in bench_q_ids]
    write_jsonl(FORMAL_V2_DIR / "gemini4_calibration_cache.jsonl", kept_cal)
    write_jsonl(FORMAL_V2_REVIEW_DIR / "gemini4_calibration_cache.jsonl", rev_cal)

    # 补充集与负例池处理
    supp_rows = jsonlines(FORMAL_V2_DIR / "train_neg_abstain_supplement.jsonl")
    neg_pool_rows = jsonlines(FORMAL_V2_DIR / "train_negative_pool.jsonl")

    def row_is_q_supp(row: JsonObject) -> bool:
        scene = str(row.get("scene_type", ""))
        is_neg = bool(row.get("is_negative", False)) or scene == "negative_confusion"
        if nonpos_policy == "all_nonpos":
            return True
        elif nonpos_policy == "all_negatives" and is_neg:
            return True
        else:
            return False

    kept_supp = [r for r in supp_rows if not row_is_q_supp(r)]
    rev_supp_raw = [r for r in supp_rows if row_is_q_supp(r)]
    kept_neg_pool = [r for r in neg_pool_rows if not row_is_q_supp(r)]
    rev_neg_pool_raw = [r for r in neg_pool_rows if row_is_q_supp(r)]

    # 仅移动不再被任何留存记录引用的 train_supplement_samples 子目录
    retained_supp_dirs: set[str] = set()
    for row in kept_supp + kept_neg_pool:
        if isinstance(row.get("mask"), str):
            retained_supp_dirs.add(Path(str(row["mask"])).parent.name)
        else:
            pass

    moved_supp_dirs: set[str] = set()
    for row in rev_supp_raw + rev_neg_pool_raw:
        if isinstance(row.get("mask"), str):
            dname = Path(str(row["mask"])).parent.name
            if dname not in retained_supp_dirs and dname not in moved_supp_dirs:
                move_dir(
                    FORMAL_V2_DIR / "train_supplement_samples" / dname,
                    FORMAL_V2_REVIEW_DIR / "train_supplement_samples" / dname,
                )
                moved_supp_dirs.add(dname)
            else:
                pass
        else:
            pass

    rev_supp = [
        rewrite_formal_row_paths(r, str(r["id"]), is_shared_positive=False, is_supplement=True)
        for r in rev_supp_raw
    ]
    rev_neg_pool = [
        rewrite_formal_row_paths(r, str(r["id"]), is_shared_positive=False, is_supplement=True)
        for r in rev_neg_pool_raw
    ]
    write_jsonl(FORMAL_V2_DIR / "train_neg_abstain_supplement.jsonl", kept_supp)
    write_jsonl(FORMAL_V2_REVIEW_DIR / "train_neg_abstain_supplement.jsonl", rev_supp)
    write_jsonl(FORMAL_V2_DIR / "train_negative_pool.jsonl", kept_neg_pool)
    write_jsonl(FORMAL_V2_REVIEW_DIR / "train_negative_pool.jsonl", rev_neg_pool)

    seen_train_q: set[str] = set()
    for orig_row, rev_row in zip(rev_supp_raw + rev_neg_pool_raw, rev_supp + rev_neg_pool):
        sid = str(orig_row["id"])
        if sid in seen_train_q:
            continue
        else:
            seen_train_q.add(sid)
        formal_review_queue.append(
            {
                "id": sid,
                "source_dataset": "formal_benchmark_v2:train_supplement",
                "original_split": "train",
                "source": str(orig_row.get("region_id", "")),
                "scene_type": str(orig_row.get("scene_type", "")),
                "screening_model": "nonpos_policy_and_audit",
                "screening_iou": None,
                "screening_dice": None,
                "true_pixels": int(orig_row.get("positive_pixels", 0)),
                "predicted_pixels": 0,
                "valid_pixels": int(orig_row.get("valid_pixels", 0)),
                "defect_tags": [f"nonpos_policy:{nonpos_policy}"],
                "priority": "P0_corrupt_or_zero_iou",
                "original_paths": {"images": orig_row.get("images"), "mask": orig_row.get("mask"), "valid": orig_row.get("valid")},
                "current_paths": {"images": rev_row.get("images"), "mask": rev_row.get("mask"), "valid": rev_row.get("valid")},
                "pred_mask_path": "",
                "review_status": "pending",
                "human_reviewed": False,
            }
        )

    write_jsonl(FORMAL_V2_REVIEW_DIR / "review_queue.jsonl", formal_review_queue)

    # 3. 核查并同步 rag/cases.json 与 rag_cases_audit.json
    cases_path = FORMAL_V2_DIR / "rag/cases.json"
    cases_payload = json.loads(cases_path.read_text(encoding="utf-8"))
    q_case_reasons: dict[str, str] = plan["formal_benchmark_v2"]["rag_cases_quarantine_reasons"]  # type: ignore[index]
    kept_cases: list[JsonObject] = []
    removed_cases: list[JsonObject] = []
    for case in cases_payload["cases"]:
        cid = str(case["case_id"])
        if cid in q_case_reasons:
            removed_cases.append({"case_id": cid, "source_sample_id": case.get("source_sample_id"), "case_type": case.get("case_type"), "reason": q_case_reasons[cid], "case": case})
        else:
            kept_cases.append(case)
    cases_payload["cases"] = kept_cases
    cases_payload["n_cases"] = len(kept_cases)
    cases_payload["region_counts"] = dict(collections.Counter(str(c["region_id"]) for c in kept_cases))
    cases_payload["case_type_counts"] = dict(collections.Counter(str(c["case_type"]) for c in kept_cases))
    write_json(cases_path, cases_payload)
    write_json(
        FORMAL_V2_DIR / "rag/rag_cases_audit.json",
        {
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "original_n_cases": len(kept_cases) + len(removed_cases),
            "retained_n_cases": len(kept_cases),
            "quarantined_n_cases": len(removed_cases),
            "quarantined_cases": [
                {k: v for k, v in item.items() if k != "case"} for item in removed_cases
            ],
        },
    )
    write_json(FORMAL_V2_REVIEW_DIR / "rag_cases_quarantined.json", {"cases": [x["case"] for x in removed_cases]})

    # 更新 formal_benchmark_v2/meta.json 与 physical_stats_cache.json
    removed_all_ids = bench_q_ids | seen_train_q
    for rsid in removed_all_ids:
        stats_cache.pop(rsid, None)
    write_json(FORMAL_V2_DIR / "physical_stats_cache.json", stats_cache)

    meta_path = FORMAL_V2_DIR / "meta.json"
    if meta_path.exists():
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_obj["n_total"] = len(kept_bench_samples)
        meta_obj["scene_counts"] = dict(collections.Counter(str(s["scene_type"]) for s in kept_bench_samples))
        meta_obj["region_counts"] = dict(collections.Counter(str(s["region_id"]) for s in kept_bench_samples))
        meta_obj["train_negative_pool_count"] = len(kept_neg_pool)
        meta_obj["train_supplement_count"] = len(kept_supp)
        meta_obj["train_supplement_scene_counts"] = dict(collections.Counter(str(s["scene_type"]) for s in kept_supp))
        meta_obj["train_supplement_region_counts"] = dict(collections.Counter(str(s["region_id"]) for s in kept_supp))
        write_json(meta_path, meta_obj)
    else:
        pass

    # 4. 写出 transfer_manifest.json 与 audit_report.md
    timestamp = datetime.now(timezone.utc).isoformat()
    transfer_manifest: JsonObject = {
        "created_at": timestamp,
        "nonpos_policy": nonpos_policy,
        "summary": plan,
        "moves": move_ledger,
        "copies": copy_ledger,
    }
    write_json(FULL_POS_REVIEW_DIR / "transfer_manifest.json", transfer_manifest)
    write_json(FORMAL_V2_REVIEW_DIR / "transfer_manifest.json", transfer_manifest)

    write_audit_reports(plan, scores_by_id)
    verify_post_quarantine_integrity(plan)
    logger.info("物理剪切、标准化待核查目录构建及零断链核验全部完成！")


def write_audit_reports(plan: JsonObject, scores_by_id: dict[str, JsonObject]) -> None:
    """在两个 *_to_review 目录生成中文汇总审计报告 audit_report.md。"""
    fp = plan["full_positive_v1"]
    fv2 = plan["formal_benchmark_v2"]
    assert isinstance(fp, dict) and isinstance(fv2, dict)

    iou_bins = {"zero": 0, "lt_0.2": 0, "0.2_to_0.5": 0, "0.5_to_0.7": 0, "ge_0.7": 0}
    for sc in scores_by_id.values():
        val = float(sc["iou"])
        if val == 0.0:
            iou_bins["zero"] += 1
        elif val < 0.2:
            iou_bins["lt_0.2"] += 1
        elif val < 0.5:
            iou_bins["0.2_to_0.5"] += 1
        elif val < 0.7:
            iou_bins["0.5_to_0.7"] += 1
        else:
            iou_bins["ge_0.7"] += 1

    lines = [
        "# 第一步全量模型筛选与低质量/负样本隔离审计报告",
        "",
        f"- 筛选模型：`checkpoints/Xiaomi-Lens-0` + `outputs/full-merged-finetune-prefetch1/best.pt`（`rgb_only=False`）",
        f"- 非正例策略：`{plan['nonpos_policy']}`",
        "",
        "## 一、核心集 1（`landslide_lens_full_positive_v1`）统计",
        "",
        f"- 原始总量：`{fp['total']}` | 留存（IoU >= 0.5 且完整）：`{fp['keep']}` | 迁出待核查：`{fp['quarantine']}`（占比 `{float(fp['quarantine_rate']) * 100:.2f}%`）",
        f"- IoU 分段分布：`0.0`={iou_bins['zero']} | `(0, 0.2)`={iou_bins['lt_0.2']} | `[0.2, 0.5)`={iou_bins['0.2_to_0.5']} | `[0.5, 0.7)`={iou_bins['0.5_to_0.7']} | `[0.7, 1.0]`={iou_bins['ge_0.7']}",
        "",
        "| 划分:数据源 | 原始数 | 留存数 | 迁出数 |",
        "|---|---:|---:|---:|",
    ]
    breakdown = fp["breakdown"]
    assert isinstance(breakdown, dict)
    for bucket, vals in sorted(breakdown.items()):
        assert isinstance(vals, dict)
        lines.append(f"| `{bucket}` | {vals['total']} | {vals['keep']} | {vals['quarantine']} |")

    lines.extend(
        [
            "",
            "## 二、核心集 2（`formal_benchmark_v2`）统计",
            "",
            f"- 评测集：原始 `{fv2['benchmark_total']}` -> 留存 `{fv2['benchmark_keep']}` / 迁出 `{fv2['benchmark_quarantine']}`",
            f"- 补充集：原始 `{fv2['supplement_total']}` -> 留存 `{fv2['supplement_keep']}` / 迁出 `{fv2['supplement_quarantine']}`",
            f"- 负例池：原始 `{fv2['neg_pool_total']}` -> 留存 `{fv2['neg_pool_keep']}` / 迁出 `{fv2['neg_pool_quarantine']}`",
            f"- RAG 案例库：原始 `{fv2['rag_cases_total']}` -> 留存 `{fv2['rag_cases_keep']}` / 迁出 `{fv2['rag_cases_quarantine']}`",
            "",
            "| 评测场景 | 原始数 | 留存数 | 迁出数 |",
            "|---|---:|---:|---:|",
        ]
    )
    b_break = fv2["benchmark_breakdown"]
    assert isinstance(b_break, dict)
    for scene, vals in sorted(b_break.items()):
        assert isinstance(vals, dict)
        lines.append(f"| `{scene}` | {vals['total']} | {vals['keep']} | {vals['quarantine']} |")

    lines.extend(
        [
            "",
            "## 三、第二步修复与标注软件对接建议",
            "",
            "1. 使用 `apps/geohazard_studio/` 直接加载 `review_queue.jsonl` 与 `pred_masks/`、四联诊断图逐项核查边界错位、漏标与小目标。",
            "2. 对全零负样本如后续确需重建，应从原始景中独立补采并严格通过五重空间防泄漏验证后再并回。",
        ]
    )
    report_text = "\n".join(lines) + "\n"
    (FULL_POS_REVIEW_DIR / "audit_report.md").write_text(report_text, encoding="utf-8")
    (FORMAL_V2_REVIEW_DIR / "audit_report.md").write_text(report_text, encoding="utf-8")


def verify_post_quarantine_integrity(plan: JsonObject) -> None:
    """断言数量守恒、ID 零重叠以及所有保留和待核查路径 100% 实盘存在。"""
    kept_pos_ids: set[str] = set()
    rev_pos_ids: set[str] = set()
    for split in ("train", "val", "test"):
        kept_rows = jsonlines(FULL_POS_DIR / f"{split}.jsonl")
        rev_rows = jsonlines(FULL_POS_REVIEW_DIR / f"{split}.jsonl")
        for r in kept_rows:
            kept_pos_ids.add(str(r["id"]))
            for rel in list(r.get("images", [])) + [r.get("mask"), r.get("valid")]:
                if not resolve_repo_path(str(rel)).exists():
                    raise AssertionError(f"留存正样本路径缺失: {r['id']} -> {rel}")
                else:
                    pass
            for raw_rel in dict(r.get("raw_files", {})).values():
                if not resolve_repo_path(str(raw_rel)).exists():
                    raise AssertionError(f"留存正样本 raw 缺失: {r['id']} -> {raw_rel}")
                else:
                    pass
        for r in rev_rows:
            rev_pos_ids.add(str(r["id"]))
            for rel in list(r.get("images", [])) + [r.get("mask"), r.get("valid")]:
                if not resolve_repo_path(str(rel)).exists():
                    raise AssertionError(f"待核查正样本路径缺失: {r['id']} -> {rel}")
                else:
                    pass
            for raw_rel in dict(r.get("raw_files", {})).values():
                if not resolve_repo_path(str(raw_rel)).exists():
                    raise AssertionError(f"待核查正样本 raw 缺失: {r['id']} -> {raw_rel}")
                else:
                    pass

    assert len(kept_pos_ids) + len(rev_pos_ids) == 18987, "核心集 1 数量不守恒"
    assert not (kept_pos_ids & rev_pos_ids), "核心集 1 留存与待核查 ID 存在重叠"

    kept_bm = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))["samples"]
    rev_bm = json.loads((FORMAL_V2_REVIEW_DIR / "benchmark.json").read_text(encoding="utf-8"))["samples"]
    kept_bm_ids = {str(s["id"]) for s in kept_bm}
    rev_bm_ids = {str(s["id"]) for s in rev_bm}
    assert len(kept_bm_ids) + len(rev_bm_ids) == 200, "核心集 2 评测集数量不守恒"
    assert not (kept_bm_ids & rev_bm_ids), "核心集 2 评测集 ID 存在重叠"

    for s in kept_bm + rev_bm:
        for rel in list(s.get("images", [])) + [s.get("mask"), s.get("valid")]:
            if not resolve_repo_path(str(rel)).exists():
                raise AssertionError(f"评测基准样本路径缺失: {s['id']} -> {rel}")
            else:
                pass

    kept_supp = jsonlines(FORMAL_V2_DIR / "train_neg_abstain_supplement.jsonl")
    rev_supp = jsonlines(FORMAL_V2_REVIEW_DIR / "train_neg_abstain_supplement.jsonl")
    assert len(kept_supp) + len(rev_supp) == 300, "补充集数量不守恒"
    for s in kept_supp + rev_supp:
        for rel in list(s.get("images", [])) + [s.get("mask"), s.get("valid")]:
            if not resolve_repo_path(str(rel)).exists():
                raise AssertionError(f"补充集样本路径缺失: {s['id']} -> {rel}")
            else:
                pass
    logger.info("数量守恒 (18,987 / 200 / 300)、ID 零重叠与全量路径实盘存在校验全部通过！")


def rollback_quarantine() -> None:
    """依据 transfer_manifest.json 将已迁出目录精确移回原位置（清单需按原渠道重建或由 git 恢复）。"""
    manifest_path = FULL_POS_REVIEW_DIR / "transfer_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"未找到迁移台账: {manifest_path}")
    else:
        pass
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in reversed(manifest.get("moves", [])):
        src = resolve_repo_path(entry["src"])
        dst = resolve_repo_path(entry["dst"])
        if dst.exists() and not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
        else:
            pass
    for split in ("train", "val", "test"):
        link_path = FULL_POS_DIR / f"{split}.jsonl"
        target_rel = Path(f"review/merged_descriptions/{split}.jsonl")
        if link_path.exists() and not link_path.is_symlink():
            link_path.unlink()
        else:
            pass
        if not link_path.exists():
            link_path.symlink_to(target_rel)
        else:
            pass
    logger.info("已依据 transfer_manifest.json 将移动目录及软链恢复至原位置。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="低质量正样本与负样本剪切隔离工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--execute", action="store_true")
    group.add_argument("--rollback", action="store_true")
    parser.add_argument(
        "--nonpos-policy",
        choices=("all_negatives", "all_nonpos", "defects_only"),
        default="all_negatives",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    if args.dry_run:
        plan = collect_quarantine_plan(nonpos_policy=args.nonpos_policy)
        write_json(SCREENING_DIR / "dry_run_plan.json", plan)
        summary_view = {
            "nonpos_policy": plan["nonpos_policy"],
            "full_positive_v1": {
                k: v for k, v in plan["full_positive_v1"].items() if k != "quarantine_ids"  # type: ignore[union-attr]
            },
            "formal_benchmark_v2": {
                k: v
                for k, v in plan["formal_benchmark_v2"].items()  # type: ignore[union-attr]
                if k not in ("benchmark_quarantine_ids", "benchmark_quarantine_reasons")
            },
        }
        print(json.dumps(summary_view, ensure_ascii=False, indent=2))
    elif args.execute:
        execute_quarantine(nonpos_policy=args.nonpos_policy)
    elif args.rollback:
        rollback_quarantine()
    else:
        pass


if __name__ == "__main__":
    main()
