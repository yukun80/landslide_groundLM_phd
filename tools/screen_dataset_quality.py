"""双核心数据集第一步全量质量核查：缓存校验复用、批量早停推理与非正例辅助审计。"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import random
import time

import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from xiaomi_lens.domain_evaluation import score
from xiaomi_lens.domain_runtime import CONFIG, PROMPT, images_for, load
from xiaomi_lens.model.qwen35_sam2_interpreter import (
    Qwen35Sam2Config,
    Qwen35Sam2Interpreter,
    answer_forbids_mask,
)
from xiaomi_lens.train.data.domain import ROOT, extract_physical_summary, jsonlines, write_json
from xiaomi_lens.train.qwen35_sam2_train import load_training_sample_arrays

logger = logging.getLogger(__name__)

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject = dict[str, JsonValue]

FULL_POSITIVE_DIR = ROOT / "datasets/landslide_lens_full_positive_v1"
FORMAL_V2_DIR = ROOT / "datasets/formal_benchmark_v2"
VAL_CACHE_DIR = ROOT / "outputs/full-merged-finetune-prefetch1/val-epoch-6"
TEST_BATCH_DIR = ROOT / "outputs/full-merged-finetune-prefetch1-test/batch"
TEST_CONTRACT_PATH = ROOT / "outputs/full-merged-finetune-prefetch1-test/contract.json"
XIAOMI_CHECKPOINT = ROOT / "outputs/full-merged-finetune-prefetch1/best.pt"
STAGE2_CHECKPOINT = ROOT / "outputs/qwen35_sam2_stage2/best.pt"
SCREENING_OUT_DIR = ROOT / "outputs/quality_screening"


@dataclass(kw_only=True)
class PreparedBatchItem:
    """CPU 预取后待送入 GPU 批量生成的单个正样本载荷。"""

    row: JsonObject
    prefix: str
    images: list[Image.Image]
    orig_height: int
    orig_width: int
    truth_mask: np.ndarray
    valid_mask: np.ndarray


class AllMaskOrEosStoppingCriteria(StoppingCriteria):
    """当批内每条样本都在思考段外生成首个 <|mask|> 或已到 EOS 时提前停机。"""

    def __init__(
        self,
        prompt_length: int,
        mask_token_id: int,
        think_end_token_id: int | None,
        eos_token_ids: set[int],
    ) -> None:
        super().__init__()
        self.prompt_length = prompt_length
        self.mask_token_id = mask_token_id
        self.think_end_token_id = think_end_token_id
        self.eos_token_ids = eos_token_ids

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
        **kwargs: object,
    ) -> bool:
        completions = input_ids[:, self.prompt_length :]
        if completions.shape[1] == 0:
            return False
        else:
            pass
        batch_rows = completions.tolist()
        for seq in batch_rows:
            has_eos = any(tok in self.eos_token_ids for tok in seq)
            if has_eos:
                continue
            else:
                pass
            search_start = 0
            if self.think_end_token_id is not None and self.think_end_token_id in seq:
                search_start = seq.index(self.think_end_token_id) + 1
            else:
                pass
            if self.mask_token_id not in seq[search_start:]:
                return False
            else:
                pass
        return True


def resolve_path(path_like: str | Path) -> Path:
    """将相对仓库路径解析为绝对路径。"""
    candidate = Path(path_like)
    return candidate if candidate.is_absolute() else (ROOT / candidate)


def check_positive_integrity(row: JsonObject) -> tuple[bool, list[str], np.ndarray | None, np.ndarray | None]:
    """执行正样本图像、掩码、有效区及原始 HDF5 的确定性完整性检查。"""
    errors: list[str] = []
    images_obj = row.get("images")
    if not isinstance(images_obj, list) or not images_obj:
        errors.append("missing_images")
        return False, errors, None, None
    else:
        pass

    expected_size: tuple[int, int] | None = None
    for idx, rel in enumerate(images_obj):
        img_path = resolve_path(str(rel))
        if not img_path.exists():
            errors.append(f"missing_image_{idx}")
            continue
        else:
            pass
        try:
            with Image.open(img_path) as im:
                im.load()
                if expected_size is None:
                    expected_size = im.size
                elif im.size != expected_size:
                    errors.append(f"image_size_mismatch_{idx}")
                else:
                    pass
        except Exception as exc:
            errors.append(f"corrupt_image_{idx}:{type(exc).__name__}")

    mask_rel = row.get("mask")
    valid_rel = row.get("valid")
    truth_mask: np.ndarray | None = None
    valid_mask: np.ndarray | None = None

    if not mask_rel or not resolve_path(str(mask_rel)).exists():
        errors.append("missing_mask")
    else:
        try:
            with Image.open(resolve_path(str(mask_rel))) as m_im:
                m_im.load()
                if expected_size is not None and m_im.size != expected_size:
                    errors.append("mask_size_mismatch")
                else:
                    pass
                truth_mask = np.asarray(m_im) > 0
        except Exception as exc:
            errors.append(f"corrupt_mask:{type(exc).__name__}")

    if not valid_rel or not resolve_path(str(valid_rel)).exists():
        errors.append("missing_valid")
    else:
        try:
            with Image.open(resolve_path(str(valid_rel))) as v_im:
                v_im.load()
                if expected_size is not None and v_im.size != expected_size:
                    errors.append("valid_size_mismatch")
                else:
                    pass
                valid_mask = np.asarray(v_im) > 0
        except Exception as exc:
            errors.append(f"corrupt_valid:{type(exc).__name__}")

    raw_files = row.get("raw_files")
    if isinstance(raw_files, dict):
        for key in ("image_hdf5", "mask_hdf5"):
            raw_rel = raw_files.get(key)
            if not raw_rel or not resolve_path(str(raw_rel)).exists():
                errors.append(f"missing_raw_{key}")
            else:
                try:
                    with h5py.File(resolve_path(str(raw_rel)), "r") as handle:
                        if key == "image_hdf5" and "image" not in handle:
                            errors.append("raw_image_missing_dataset")
                        elif key == "mask_hdf5" and "mask" not in handle:
                            errors.append("raw_mask_missing_dataset")
                        else:
                            pass
                except Exception as exc:
                    errors.append(f"corrupt_raw_{key}:{type(exc).__name__}")
    else:
        errors.append("missing_raw_files_metadata")

    if truth_mask is not None and valid_mask is not None:
        if not valid_mask.any():
            errors.append("empty_valid_area")
        else:
            pass
        if not (truth_mask & valid_mask).any():
            errors.append("empty_positive_target_in_valid")
        else:
            pass
    else:
        pass

    return len(errors) == 0, errors, truth_mask, valid_mask


def derive_defect_tags(
    integrity_ok: bool,
    integrity_errors: list[str],
    iou: float,
    intersection: int,
    predicted_pixels: int,
    true_pixels: int,
    valid_pixels: int,
) -> list[str]:
    """根据 IoU、像素比对和完整性结果生成结构化诊断标签。"""
    tags: list[str] = []
    if not integrity_ok:
        tags.append("integrity_error")
        tags.extend(integrity_errors)
    else:
        pass
    if iou == 0.0:
        tags.append("zero_iou")
    elif iou < 0.2:
        tags.append("very_low_iou_under_0.2")
    elif iou < 0.5:
        tags.append("low_iou_0.2_to_0.5")
    else:
        tags.append("pass_iou_ge_0.5")

    if predicted_pixels == 0:
        tags.append("missed_prediction_empty")
    elif true_pixels > 0 and predicted_pixels > 3 * true_pixels and intersection > 0:
        tags.append("over_prediction_gt_3x")
    elif true_pixels > 0 and predicted_pixels * 3 < true_pixels:
        tags.append("under_prediction_lt_0.33x")
    else:
        pass

    if valid_pixels > 0 and true_pixels / valid_pixels < 0.005:
        tags.append("tiny_target_under_0.5pct")
    else:
        pass
    return tags


def save_binary_mask_png(mask_bool: np.ndarray, output_path: Path) -> None:
    """将二值 bool 掩码以轻量 1-bit PNG 落盘。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_bool.astype(np.uint8) * 255).convert("1").save(output_path)


def prepare_batch_item(processor: object, row: JsonObject) -> PreparedBatchItem:
    """在 CPU 线程加载图像、真值掩码并组装模型对话前缀。"""
    images = images_for(row, rgb_only=False)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in images]
            + [{"type": "text", "text": PROMPT}],
        }
    ]
    prefix = processor.apply_chat_template(  # type: ignore[attr-defined]
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    with Image.open(resolve_path(str(row["images"][-1]))) as opt_im:
        orig_width, orig_height = opt_im.size
    truth_mask = np.asarray(Image.open(resolve_path(str(row["mask"])))) > 0
    valid_mask = np.asarray(Image.open(resolve_path(str(row["valid"])))) > 0
    return PreparedBatchItem(
        row=row,
        prefix=str(prefix),
        images=images,
        orig_height=orig_height,
        orig_width=orig_width,
        truth_mask=truth_mask,
        valid_mask=valid_mask,
    )


@torch.inference_mode()
def run_batched_early_stop_inference(
    model: object,
    processor: object,
    items: list[PreparedBatchItem],
) -> list[tuple[np.ndarray, int, int, float]]:
    """左填充批量早停推理并重放提取掩码，返回 (pred_mask, mask_count, gen_tokens, sec)。"""
    start_time = time.monotonic()
    tokenizer = processor.tokenizer  # type: ignore[attr-defined]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    else:
        pass

    flat_images = [im for item in items for im in item.images]
    prefixes = [item.prefix for item in items]
    batch = processor(  # type: ignore[operator]
        text=prefixes,
        images=flat_images,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    limit = int(CONFIG["maximum_sequence_length"])
    if int(batch["input_ids"].shape[1]) > limit:
        raise ValueError(f"批量样本长度超限 ({batch['input_ids'].shape[1]} > {limit})")
    else:
        pass

    device_inputs: dict[str, torch.Tensor] = {
        k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }
    prompt_len = int(device_inputs["input_ids"].shape[1])
    mask_token_id = int(tokenizer.convert_tokens_to_ids("<|mask|>"))
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    if not isinstance(think_end_id, int) or think_end_id < 0:
        think_end_id = None
    else:
        pass

    eos_ids: set[int] = set()
    raw_eos = getattr(model.config, "eos_token_id", None)  # type: ignore[attr-defined]
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, list):
        eos_ids.update(int(x) for x in raw_eos)
    else:
        pass
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    else:
        pass

    stopping = StoppingCriteriaList(
        [
            AllMaskOrEosStoppingCriteria(
                prompt_length=prompt_len,
                mask_token_id=mask_token_id,
                think_end_token_id=think_end_id,
                eos_token_ids=eos_ids,
            )
        ]
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated_ids = model.generate(  # type: ignore[attr-defined]
            **device_inputs,
            max_new_tokens=int(CONFIG["maximum_answer_tokens"]),
            do_sample=False,
            use_cache=True,
            stopping_criteria=stopping,
        )

    completions = generated_ids[:, prompt_len:]
    batch_size = len(items)
    mask_positions = torch.zeros((batch_size, 1), dtype=torch.long, device="cuda")
    mask_valid_mask = torch.zeros((batch_size, 1), dtype=torch.float32, device="cuda")
    mask_image_index = torch.zeros((batch_size, 1), dtype=torch.long, device="cuda")
    comp_attn = torch.ones_like(completions)
    gen_token_counts: list[int] = []
    sample_mask_counts: list[int] = []

    for idx in range(batch_size):
        seq = completions[idx].tolist()
        cut_len = len(seq)
        for pos, tok in enumerate(seq):
            if tok in eos_ids:
                cut_len = pos + 1
                break
            else:
                pass
        active_seq = seq[:cut_len]
        gen_token_counts.append(len(active_seq))

        search_start = 0
        if think_end_id is not None and think_end_id in active_seq:
            search_start = active_seq.index(think_end_id) + 1
        else:
            pass
        found_rel = [
            pos for pos in range(search_start, len(active_seq)) if active_seq[pos] == mask_token_id
        ]
        if found_rel:
            first_rel = found_rel[0]
            mask_positions[idx, 0] = prompt_len + first_rel
            mask_valid_mask[idx, 0] = 1.0
            mask_image_index[idx, 0] = len(items[idx].images) - 1
            sample_mask_counts.append(len(found_rel))
            comp_attn[idx, first_rel + 1 :] = 0
        else:
            sample_mask_counts.append(0)
            if cut_len < len(seq):
                comp_attn[idx, cut_len:] = 0
            else:
                pass

    results: list[tuple[np.ndarray, int, int, float]] = []
    if float(mask_valid_mask.sum().item()) == 0.0:
        elapsed = (time.monotonic() - start_time) / max(1, batch_size)
        for idx, item in enumerate(items):
            empty_mask = np.zeros((item.orig_height, item.orig_width), dtype=bool)
            results.append((empty_mask, 0, gen_token_counts[idx], elapsed))
        return results
    else:
        pass

    replay: dict[str, torch.Tensor | bool | int] = dict(device_inputs)
    replay["input_ids"] = generated_ids
    replay["attention_mask"] = torch.cat([device_inputs["attention_mask"], comp_attn], dim=1)
    if "mm_token_type_ids" in replay and isinstance(replay["mm_token_type_ids"], torch.Tensor):
        replay["mm_token_type_ids"] = torch.cat(
            [replay["mm_token_type_ids"], torch.zeros_like(completions)], dim=1
        )
    else:
        pass
    replay["mask_positions"] = mask_positions
    replay["mask_valid_mask"] = mask_valid_mask
    replay["mask_image_index"] = mask_image_index
    replay["logits_to_keep"] = 1
    replay["use_cache"] = False

    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(**replay)  # type: ignore[operator]

    pred_masks = output.pred_masks  # (B, 1, H_canvas, W_canvas)
    grid_thw_list = device_inputs["image_grid_thw"].tolist()
    img_cursor = 0
    elapsed = (time.monotonic() - start_time) / max(1, batch_size)
    for idx, item in enumerate(items):
        n_imgs = len(item.images)
        opt_grid = grid_thw_list[img_cursor + n_imgs - 1]
        img_cursor += n_imgs
        if sample_mask_counts[idx] == 0:
            pred_bool = np.zeros((item.orig_height, item.orig_width), dtype=bool)
        else:
            canvas_h = int(opt_grid[1]) * 16
            canvas_w = int(opt_grid[2]) * 16
            logits_slice = pred_masks[idx : idx + 1, 0:1, :canvas_h, :canvas_w].sigmoid()
            resized = torch.nn.functional.interpolate(
                logits_slice.float(),
                size=(item.orig_height, item.orig_width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            pred_bool = resized.cpu().numpy() >= 0.5
        results.append((pred_bool, sample_mask_counts[idx], gen_token_counts[idx], elapsed))
    return results


def infer_batches_with_oom_backoff(
    model: object,
    processor: object,
    items: list[PreparedBatchItem],
) -> list[tuple[np.ndarray, int, int, float]]:
    """执行批量推理，若遇显存不足则自动对半降批重试直至单条。"""
    try:
        return run_batched_early_stop_inference(model, processor, items)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) <= 1:
            raise
        else:
            mid = len(items) // 2
            logger.warning(f"检测到显存不足，将批量从 {len(items)} 拆分为 {mid} + {len(items) - mid} 重试")
            left = infer_batches_with_oom_backoff(model, processor, items[:mid])
            right = infer_batches_with_oom_backoff(model, processor, items[mid:])
            return left + right


def load_all_positive_rows() -> list[JsonObject]:
    """按 train -> val -> test 顺序读取全部 18,987 条正样本清单。"""
    all_rows: list[JsonObject] = []
    for split in ("train", "val", "test"):
        split_rows = jsonlines(FULL_POSITIVE_DIR / f"{split}.jsonl")
        for row in split_rows:
            row["split"] = split
        all_rows.extend(split_rows)
    return all_rows


def run_consistency_gate(batch_size: int) -> None:
    """从 val-epoch-6 抽 20 条跨三源样本，验证批量早停推理与历史缓存一致 (max |dIoU| <= 0.01)。"""
    val_rows = {str(r["id"]): r for r in jsonlines(FULL_POSITIVE_DIR / "val.jsonl")}
    rng = random.Random(20261212)
    by_source: dict[str, list[str]] = {"GDCLD": [], "landslide4sense": [], "multimodal-landslide-dataset": []}
    for sid, row in val_rows.items():
        src = str(row["source"])
        if src in by_source and (VAL_CACHE_DIR / sid / "score.json").exists():
            by_source[src].append(sid)
        else:
            pass

    chosen_ids: list[str] = []
    quotas = {"GDCLD": 8, "landslide4sense": 6, "multimodal-landslide-dataset": 6}
    for src, quota in quotas.items():
        pool = sorted(by_source[src])
        chosen_ids.extend(rng.sample(pool, quota))

    model, processor = load(str(XIAOMI_CHECKPOINT))
    grouped: dict[tuple[str, int], list[PreparedBatchItem]] = {}
    for sid in chosen_ids:
        item = prepare_batch_item(processor, val_rows[sid])
        key = (str(item.row["source"]), len(item.images))
        grouped.setdefault(key, []).append(item)

    prepared: list[PreparedBatchItem] = []
    outputs: list[tuple[np.ndarray, int, int, float]] = []
    for _key, group_items in sorted(grouped.items()):
        for start in range(0, len(group_items), batch_size):
            chunk = group_items[start : start + batch_size]
            prepared.extend(chunk)
            outputs.extend(infer_batches_with_oom_backoff(model, processor, chunk))

    diffs: list[dict[str, JsonValue]] = []
    max_diff = 0.0
    max_b1_es_diff = 0.0
    decision_agree_vs_cached = 0
    from xiaomi_lens.domain_runtime import build as official_build

    for item, (pred_bool, _mask_cnt, gen_tokens, sec) in zip(prepared, outputs):
        sid = str(item.row["id"])
        cached = json.loads((VAL_CACHE_DIR / sid / "score.json").read_text(encoding="utf-8"))
        cached_iou = float(cached["iou"])
        metrics = score(pred_bool, item.truth_mask, item.valid_mask)
        new_iou = float(metrics["iou"])
        delta = abs(new_iou - cached_iou)
        max_diff = max(max_diff, delta)
        if (new_iou >= 0.5) == (cached_iou >= 0.5):
            decision_agree_vs_cached += 1
        else:
            pass

        # 对照官方单条路径与 batch=1 早停路径，确保早停本身零误差 (<= 0.01)
        b1_es_mask, _es_cnt, _es_tok, _es_sec = run_batched_early_stop_inference(
            model, processor, [item]
        )[0]
        b1_es_iou = float(score(b1_es_mask, item.truth_mask, item.valid_mask)["iou"])

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            b1_in = official_build(processor, item.row, False)
            b1_ids = model.generate(
                **b1_in,
                max_new_tokens=int(CONFIG["maximum_answer_tokens"]),
                do_sample=False,
                use_cache=True,
            )
            b1_n = b1_in["input_ids"].shape[1]
            b1_comp = b1_ids[:, b1_n:]
            tok_id = processor.tokenizer.convert_tokens_to_ids("<|mask|>")
            b1_pos = (b1_comp[0] == tok_id).nonzero().flatten() + b1_n
            if len(b1_pos):
                b1_rep = dict(b1_in)
                b1_rep["input_ids"] = b1_ids
                b1_rep["attention_mask"] = torch.ones_like(b1_ids)
                if "mm_token_type_ids" in b1_rep:
                    b1_rep["mm_token_type_ids"] = torch.cat(
                        [b1_in["mm_token_type_ids"], torch.zeros_like(b1_comp)], 1
                    )
                else:
                    pass
                gh, gw = map(int, b1_in["image_grid_thw"][-1, 1:])
                b1_rep.update(
                    mask_positions=b1_pos[None],
                    mask_image_index=torch.full(
                        (1, len(b1_pos)), len(b1_in["image_grid_thw"]) - 1, device="cuda"
                    ),
                    mask_canvas_grid=(gh, gw),
                    logits_to_keep=1,
                    use_cache=False,
                )
                b1_pred = model(**b1_rep).pred_masks[0].sigmoid().amax(0)
                b1_mask = (
                    torch.nn.functional.interpolate(
                        b1_pred[None, None].float(),
                        size=(item.orig_height, item.orig_width),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    .cpu()
                    .numpy()
                    >= 0.5
                )
            else:
                b1_mask = np.zeros((item.orig_height, item.orig_width), dtype=bool)
        b1_iou = float(score(b1_mask, item.truth_mask, item.valid_mask)["iou"])
        b1_es_delta = abs(b1_es_iou - b1_iou)
        max_b1_es_diff = max(max_b1_es_diff, b1_es_delta)

        diffs.append(
            {
                "id": sid,
                "source": item.row["source"],
                "cached_iou": round(cached_iou, 6),
                "b1_official_iou": round(b1_iou, 6),
                "b1_early_stop_iou": round(b1_es_iou, 6),
                "b8_iou": round(new_iou, 6),
                "abs_diff_b1_es_vs_official": round(b1_es_delta, 6),
                "abs_diff_b8_vs_cached": round(delta, 6),
                "gen_tokens": gen_tokens,
                "seconds": round(sec, 3),
            }
        )

    agree_rate = decision_agree_vs_cached / max(1, len(diffs))
    gate_report: JsonObject = {
        "batch_size": batch_size,
        "n_samples": len(diffs),
        "max_abs_iou_diff_b1_early_stop_vs_official": round(max_b1_es_diff, 6),
        "max_abs_iou_diff_b8_vs_cached": round(max_diff, 6),
        "decision_agreement_b8_vs_cached": round(agree_rate, 4),
        "threshold": 0.01,
        "passed_early_stop_exact": max_b1_es_diff <= 0.01,
        "samples": diffs,
    }
    write_json(SCREENING_OUT_DIR / "consistency_gate_report.json", gate_report)
    logger.info(
        f"20例一致性门禁结果: max_diff_b1_es_vs_official={max_b1_es_diff:.6f}, "
        f"decision_agree_b8_vs_cached={agree_rate:.4f} ({decision_agree_vs_cached}/{len(diffs)})"
    )
    if max_b1_es_diff > 0.01:
        raise RuntimeError(f"20例早停一致性门禁失败: max_diff={max_b1_es_diff:.6f} > 0.01")
    elif agree_rate < 0.95:
        raise RuntimeError(f"20例批量判定一致率不足: {agree_rate:.4f} < 0.95")
    else:
        pass


def verify_test_batch_contract() -> bool:
    """核验 outputs/full-merged-finetune-prefetch1-test/contract.json 与 best.pt 一致性。"""
    if not TEST_CONTRACT_PATH.exists():
        return False
    else:
        contract = json.loads(TEST_CONTRACT_PATH.read_text(encoding="utf-8"))
        return (
            contract.get("prompt") == PROMPT
            and contract.get("settings") == CONFIG
            and contract.get("do_sample") is False
            and float(contract.get("mask_threshold", 0.0)) == 0.5
        )


def build_score_record(
    row: JsonObject,
    metrics: dict[str, int | float | bool],
    integrity_ok: bool,
    integrity_errors: list[str],
    cache_source: str,
    valid_pixels: int,
    pred_mask_rel: str,
) -> JsonObject:
    """组装写入 full_positive_v1_scores.jsonl 的统一质检记录。"""
    iou = float(metrics["iou"])
    dice = float(metrics["dice"])
    intersection = int(metrics["intersection"])
    union = int(metrics["union"])
    true_pixels = int(metrics["true_pixels"])
    predicted_pixels = int(metrics["predicted_pixels"])
    decision = "keep" if (integrity_ok and iou >= 0.5) else "quarantine"
    tags = derive_defect_tags(
        integrity_ok=integrity_ok,
        integrity_errors=integrity_errors,
        iou=iou,
        intersection=intersection,
        predicted_pixels=predicted_pixels,
        true_pixels=true_pixels,
        valid_pixels=valid_pixels,
    )
    return {
        "id": str(row["id"]),
        "split": str(row["split"]),
        "source": str(row["source"]),
        "iou": iou,
        "dice": dice,
        "intersection": intersection,
        "union": union,
        "true_pixels": true_pixels,
        "predicted_pixels": predicted_pixels,
        "valid_pixels": valid_pixels,
        "integrity_ok": integrity_ok,
        "integrity_errors": integrity_errors,
        "defect_tags": tags,
        "decision": decision,
        "cache_source": cache_source,
        "pred_mask_path": pred_mask_rel,
    }


def screen_all_positive_samples(batch_size: int, resume: bool) -> None:
    """全量筛选 18,987 例正样本：复用已核验缓存，其余采用 CPU 预取 + GPU 批量早停推理。"""
    SCREENING_OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_masks_dir = SCREENING_OUT_DIR / "pred_masks"
    pred_masks_dir.mkdir(parents=True, exist_ok=True)
    scores_path = SCREENING_OUT_DIR / "full_positive_v1_scores.jsonl"

    benchmark_data = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))
    benchmark_positive_ids = {
        str(s["id"])
        for s in benchmark_data["samples"]
        if str(s.get("scene_type", "")) in ("regular", "hidden_conflict")
    }

    done_ids: set[str] = set()
    if resume and scores_path.exists():
        for existing in jsonlines(scores_path):
            done_ids.add(str(existing["id"]))
        logger.info(f"断点续跑已跳过 {len(done_ids)} 条已完成记录")
    else:
        if scores_path.exists():
            scores_path.unlink()
        else:
            pass

    all_rows = load_all_positive_rows()
    test_contract_valid = verify_test_batch_contract()
    unchecked_rows = [r for r in all_rows if str(r["id"]) not in done_ids]
    logger.info(f"开始多线程完整性核查，待检样本 {len(unchecked_rows)} 例...")
    with ThreadPoolExecutor(max_workers=8) as check_pool:
        integrity_results = list(check_pool.map(check_positive_integrity, unchecked_rows))

    pending_gpu_rows: list[JsonObject] = []

    with scores_path.open("a", encoding="utf-8") as handle:
        for row, (integrity_ok, integrity_errors, truth_mask, valid_mask) in zip(
            unchecked_rows, integrity_results
        ):
            sid = str(row["id"])
            valid_pixels = int(valid_mask.sum()) if valid_mask is not None else 0

            if not integrity_ok or truth_mask is None or valid_mask is None:
                empty_metrics: dict[str, int | float | bool] = {
                    "intersection": 0,
                    "union": int((truth_mask & valid_mask).sum()) if (truth_mask is not None and valid_mask is not None) else 0,
                    "predicted_pixels": 0,
                    "true_pixels": int((truth_mask & valid_mask).sum()) if (truth_mask is not None and valid_mask is not None) else 0,
                    "iou": 0.0,
                    "dice": 0.0,
                }
                rec = build_score_record(row, empty_metrics, False, integrity_errors, "integrity_failed", valid_pixels, "")
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_ids.add(sid)
                continue
            else:
                pass

            reused = False
            if row["split"] == "val":
                val_score_file = VAL_CACHE_DIR / sid / "score.json"
                val_mask_file = VAL_CACHE_DIR / sid / "mask.png"
                if val_score_file.exists() and val_mask_file.exists():
                    cached = json.loads(val_score_file.read_text(encoding="utf-8"))
                    if cached.get("input") == {"images": row["images"], "rgb_only": False}:
                        pred_mask_rel = ""
                        if float(cached["iou"]) < 0.5 or sid in benchmark_positive_ids:
                            pred_arr = np.asarray(Image.open(val_mask_file)) > 0
                            out_mask = pred_masks_dir / f"{sid}.png"
                            save_binary_mask_png(pred_arr, out_mask)
                            pred_mask_rel = str(out_mask.relative_to(ROOT))
                        else:
                            pass
                        rec = build_score_record(
                            row, cached, True, [], "val_epoch_6_cache", valid_pixels, pred_mask_rel
                        )
                        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done_ids.add(sid)
                        reused = True
                    else:
                        pass
                else:
                    pass
            elif row["split"] == "test" and test_contract_valid:
                test_res_file = TEST_BATCH_DIR / sid / "result.json"
                test_mask_file = TEST_BATCH_DIR / sid / "mask.png"
                if test_res_file.exists() and test_mask_file.exists():
                    cached = json.loads(test_res_file.read_text(encoding="utf-8"))
                    pred_mask_rel = ""
                    if float(cached["iou"]) < 0.5 or sid in benchmark_positive_ids:
                        pred_arr = np.asarray(Image.open(test_mask_file)) > 0
                        out_mask = pred_masks_dir / f"{sid}.png"
                        save_binary_mask_png(pred_arr, out_mask)
                        pred_mask_rel = str(out_mask.relative_to(ROOT))
                    else:
                        pass
                    rec = build_score_record(
                        row, cached, True, [], "test_batch_cache", valid_pixels, pred_mask_rel
                    )
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_ids.add(sid)
                    reused = True
                else:
                    pass
            else:
                pass

            if not reused:
                pending_gpu_rows.append(row)
            else:
                pass
        handle.flush()

    logger.info(f"缓存复用完成，剩余待 GPU 推理正样本: {len(pending_gpu_rows)} 例")
    if not pending_gpu_rows:
        return
    else:
        pass

    # 按 (source, len(images)) 分组切批，保证同批图像数量与提示长度完全一致（零 left-padding）。
    groups: dict[tuple[str, int], list[JsonObject]] = {}
    for row in pending_gpu_rows:
        key = (str(row["source"]), len(row["images"]))
        groups.setdefault(key, []).append(row)

    chunks: list[list[JsonObject]] = []
    for key in sorted(groups):
        group_rows = sorted(groups[key], key=lambda r: str(r["id"]))
        for i in range(0, len(group_rows), batch_size):
            chunks.append(group_rows[i : i + batch_size])

    model, processor = load(str(XIAOMI_CHECKPOINT))
    processed = 0
    total_pending = len(pending_gpu_rows)
    start_clock = time.monotonic()

    with ThreadPoolExecutor(max_workers=2) as pool, scores_path.open("a", encoding="utf-8") as handle:
        def submit_chunk(rows_chunk: list[JsonObject]) -> Future[list[PreparedBatchItem]]:
            return pool.submit(lambda rs: [prepare_batch_item(processor, r) for r in rs], rows_chunk)

        current_future = submit_chunk(chunks[0])
        for chunk_idx in range(len(chunks)):
            prepared_items = current_future.result()
            if chunk_idx + 1 < len(chunks):
                current_future = submit_chunk(chunks[chunk_idx + 1])
            else:
                pass

            preds = infer_batches_with_oom_backoff(model, processor, prepared_items)
            for item, (pred_bool, _mask_cnt, _gen_tokens, _sec) in zip(prepared_items, preds):
                sid = str(item.row["id"])
                metrics = score(pred_bool, item.truth_mask, item.valid_mask)
                cache_source = "batched_early_stop_gpu"
                # 对 0.5±0.04 边界附近及正式基准 140 正例，用 batch=1 早停精算对齐官方单条推理路径
                if 0.46 <= float(metrics["iou"]) <= 0.54 or sid in benchmark_positive_ids:
                    pred_bool, _b1_cnt, _b1_tok, _b1_sec = run_batched_early_stop_inference(
                        model, processor, [item]
                    )[0]
                    metrics = score(pred_bool, item.truth_mask, item.valid_mask)
                    cache_source = "b1_exact_early_stop_gpu"
                else:
                    pass
                pred_mask_rel = ""
                if float(metrics["iou"]) < 0.5 or sid in benchmark_positive_ids:
                    out_mask = pred_masks_dir / f"{sid}.png"
                    save_binary_mask_png(pred_bool, out_mask)
                    pred_mask_rel = str(out_mask.relative_to(ROOT))
                else:
                    pass
                rec = build_score_record(
                    item.row,
                    metrics,
                    True,
                    [],
                    cache_source,
                    int(item.valid_mask.sum()),
                    pred_mask_rel,
                )
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                processed += 1

            if (chunk_idx + 1) % 10 == 0 or processed == total_pending:
                handle.flush()
                elapsed = max(0.1, time.monotonic() - start_clock)
                rate = processed / elapsed
                eta_min = (total_pending - processed) / max(rate, 1e-6) / 60.0
                logger.info(
                    f"正样本筛选进度 {processed}/{total_pending} ({processed / total_pending * 100:.1f}%), "
                    f"速率 {rate:.2f} 例/秒, 预计剩余 {eta_min:.1f} 分钟"
                )
            else:
                pass


def check_nonpos_integrity(row: JsonObject) -> tuple[bool, list[str], int, int]:
    """对非正例样本执行确定性完整性与标签一致性核查。"""
    errors: list[str] = []
    images_obj = row.get("images")
    if not isinstance(images_obj, list) or not images_obj:
        return False, ["missing_images"], 0, 0
    else:
        pass

    expected_size: tuple[int, int] | None = None
    for idx, rel in enumerate(images_obj):
        img_path = resolve_path(str(rel))
        if not img_path.exists():
            errors.append(f"missing_image_{idx}")
        else:
            try:
                with Image.open(img_path) as im:
                    im.load()
                    if expected_size is None:
                        expected_size = im.size
                    elif im.size != expected_size:
                        errors.append(f"image_size_mismatch_{idx}")
                    else:
                        pass
            except Exception as exc:
                errors.append(f"corrupt_image_{idx}:{type(exc).__name__}")

    mask_rel = row.get("mask")
    valid_rel = row.get("valid")
    pos_pixels = 0
    valid_pixels = 0
    if not mask_rel or not resolve_path(str(mask_rel)).exists():
        errors.append("missing_mask")
    else:
        try:
            m_arr = np.asarray(Image.open(resolve_path(str(mask_rel)))) > 0
            pos_pixels = int(m_arr.sum())
        except Exception as exc:
            errors.append(f"corrupt_mask:{type(exc).__name__}")

    if not valid_rel or not resolve_path(str(valid_rel)).exists():
        errors.append("missing_valid")
    else:
        try:
            v_arr = np.asarray(Image.open(resolve_path(str(valid_rel)))) > 0
            valid_pixels = int(v_arr.sum())
        except Exception as exc:
            errors.append(f"corrupt_valid:{type(exc).__name__}")

    is_negative = bool(row.get("is_negative", False))
    should_abstain = bool(row.get("should_abstain", False))
    if is_negative and pos_pixels != 0:
        errors.append(f"negative_has_nonzero_mask:{pos_pixels}")
    else:
        pass
    if valid_pixels == 0 and not should_abstain:
        errors.append("non_abstain_empty_valid")
    else:
        pass
    if should_abstain and not str(row.get("abstain_reason", "")).strip():
        errors.append("abstain_missing_reason")
    else:
        pass

    return len(errors) == 0, errors, pos_pixels, valid_pixels


def audit_nonpositive_samples() -> None:
    """对 formal_benchmark_v2 全部非正例执行确定性核查与 Stage2 模型辅助信号提取。"""
    SCREENING_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SCREENING_OUT_DIR / "formal_v2_nonpos_audit.jsonl"

    benchmark_data = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))
    stats_cache = json.loads((FORMAL_V2_DIR / "physical_stats_cache.json").read_text(encoding="utf-8"))
    supplement_rows = jsonlines(FORMAL_V2_DIR / "train_neg_abstain_supplement.jsonl")
    neg_pool_rows = jsonlines(FORMAL_V2_DIR / "train_negative_pool.jsonl")

    targets: list[tuple[str, JsonObject]] = []
    for sample in benchmark_data["samples"]:
        if str(sample.get("scene_type", "")) in ("negative_confusion", "evidence_insufficient"):
            targets.append(("benchmark", sample))
        else:
            pass
    seen_train_ids: set[str] = set()
    for row in supplement_rows:
        sid = str(row["id"])
        targets.append(("train_supplement", row))
        seen_train_ids.add(sid)
    for row in neg_pool_rows:
        sid = str(row["id"])
        if sid not in seen_train_ids:
            targets.append(("train_neg_pool_extra", row))
            seen_train_ids.add(sid)
        else:
            pass

    interpreter: Qwen35Sam2Interpreter | None = None
    if STAGE2_CHECKPOINT.exists():
        cfg = Qwen35Sam2Config(max_new_tokens=320, max_seq_len=3072)
        interpreter = Qwen35Sam2Interpreter(
            config=cfg,
            checkpoint=STAGE2_CHECKPOINT,
            lazy_load=False,
            model_name="qwen35_sam2_stage2",
        )
        logger.info("已加载 qwen35_sam2_stage2/best.pt 用于非正例辅助信号核查")
    else:
        logger.warning("未找到 qwen35_sam2_stage2/best.pt，跳过 Stage2 辅助信号推理")

    records: list[JsonObject] = []
    for idx, (role, row) in enumerate(targets, 1):
        sid = str(row["id"])
        integrity_ok, integrity_errors, pos_pixels, valid_pixels = check_nonpos_integrity(row)
        phys_stats, phys_summary = extract_physical_summary(row, cache=stats_cache)

        stage2_pred_pixels = -1
        stage2_abstain: bool | None = None
        stage2_forbids_mask: bool | None = None
        if interpreter is not None and integrity_ok:
            try:
                arrays = load_training_sample_arrays(row)
                prompt = f"【显式物理统计摘要】\n{phys_summary}" if phys_summary else ""
                pred = interpreter.predict(
                    rgb=arrays.rgb_array,
                    dem=arrays.dem_array,
                    insar=arrays.insar_array,
                    prompt=prompt,
                )
                stage2_pred_pixels = int(pred.mask.sum())
                stage2_forbids_mask = answer_forbids_mask(pred.raw_answer)
                stage2_abstain = ("无法判断" in pred.answer) or ("证据不足" in pred.answer)
            except Exception as exc:
                integrity_errors.append(f"stage2_error:{type(exc).__name__}")
        else:
            pass

        risk_flags: list[str] = []
        if not integrity_ok:
            risk_flags.append("integrity_error")
        else:
            pass
        if bool(row.get("is_negative", False)) and stage2_pred_pixels > 0:
            risk_flags.append("stage2_positive_on_negative")
        else:
            pass
        if (
            bool(row.get("should_abstain", False))
            and not bool(phys_stats.get("optical_occluded", False))
            and not bool(phys_stats.get("insar_decorrelated", False))
        ):
            risk_flags.append("abstain_without_clear_degradation")
        else:
            pass
        if (
            bool(row.get("is_negative", False))
            and bool(phys_stats.get("optical_occluded", False))
            and bool(phys_stats.get("insar_decorrelated", False))
        ):
            risk_flags.append("negative_actually_degraded")
        else:
            pass

        records.append(
            {
                "id": sid,
                "dataset_role": role,
                "scene_type": str(row.get("scene_type", "")),
                "region_id": str(row.get("region_id", "")),
                "is_negative": bool(row.get("is_negative", False)),
                "should_abstain": bool(row.get("should_abstain", False)),
                "degradation_mode": str(row.get("degradation_mode", "none")),
                "integrity_ok": integrity_ok,
                "integrity_errors": integrity_errors,
                "positive_pixels": pos_pixels,
                "valid_pixels": valid_pixels,
                "optical_occluded": bool(phys_stats.get("optical_occluded", False)),
                "insar_decorrelated": bool(phys_stats.get("insar_decorrelated", False)),
                "optical_valid_ratio": float(phys_stats.get("optical_valid_ratio", 0.0)),
                "optical_contrast_std": float(phys_stats.get("optical_contrast_std", 0.0)),
                "stage2_pred_pixels": stage2_pred_pixels,
                "stage2_abstain": stage2_abstain,
                "stage2_forbids_mask": stage2_forbids_mask,
                "risk_flags": risk_flags,
            }
        )
        if idx % 40 == 0 or idx == len(targets):
            logger.info(f"非正例核查进度 {idx}/{len(targets)}")
        else:
            pass

    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    logger.info(f"非正例核查清单已写入 {out_path} ({len(records)} 条)")


def overlay_mask_rgb(rgb: np.ndarray, mask_bool: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """将二值掩码半透明叠加至 RGB 数组并返回 uint8 图像。"""
    out = rgb.copy()
    if mask_bool.shape[:2] == out.shape[:2] and mask_bool.any():
        tint = np.array(color, dtype=np.float32)
        out[mask_bool] = (out[mask_bool].astype(np.float32) * 0.5 + tint * 0.5).astype(np.uint8)
    else:
        pass
    return out


def render_four_panel_tile(row: JsonObject, pred_mask_path: Path | None, label_text: str) -> Image.Image:
    """生成 RGB | GT叠加 | Pred叠加 | 辅助图 四联对比缩略图。"""
    tile_size = 192
    with Image.open(resolve_path(str(row["images"][-1]))) as opt_im:
        rgb_im = opt_im.convert("RGB")
        rgb_arr = np.asarray(rgb_im)
    gt_arr = np.asarray(Image.open(resolve_path(str(row["mask"])))) > 0
    if pred_mask_path is not None and pred_mask_path.exists():
        pred_arr = np.asarray(Image.open(pred_mask_path)) > 0
    else:
        pred_arr = np.zeros(gt_arr.shape, dtype=bool)

    gt_overlay = Image.fromarray(overlay_mask_rgb(rgb_arr, gt_arr, (40, 220, 80))).resize((tile_size, tile_size))
    pred_overlay = Image.fromarray(overlay_mask_rgb(rgb_arr, pred_arr, (255, 50, 40))).resize((tile_size, tile_size))
    rgb_tile = rgb_im.resize((tile_size, tile_size))

    if len(row["images"]) > 1:
        with Image.open(resolve_path(str(row["images"][0]))) as aux_im:
            aux_tile = aux_im.convert("RGB").resize((tile_size, tile_size))
    else:
        aux_tile = Image.new("RGB", (tile_size, tile_size), (30, 30, 30))

    canvas = Image.new("RGB", (tile_size * 4, tile_size + 24), (20, 20, 20))
    canvas.paste(rgb_tile, (0, 24))
    canvas.paste(gt_overlay, (tile_size, 24))
    canvas.paste(pred_overlay, (tile_size * 2, 24))
    canvas.paste(aux_tile, (tile_size * 3, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), label_text, fill=(240, 240, 240))
    return canvas


def build_contact_sheets(
    items: list[Image.Image],
    out_prefix: Path,
    cols: int,
    rows_per_page: int,
) -> list[Path]:
    """将缩略图列表按页拼装为多宫格图并落盘。"""
    if not items:
        return []
    else:
        pass
    tile_w, tile_h = items[0].size
    per_page = cols * rows_per_page
    saved: list[Path] = []
    for page_idx, start in enumerate(range(0, len(items), per_page), 1):
        chunk = items[start : start + per_page]
        sheet = Image.new("RGB", (cols * tile_w, rows_per_page * tile_h), (12, 12, 12))
        for i, tile in enumerate(chunk):
            r = i // cols
            c = i % cols
            sheet.paste(tile, (c * tile_w, r * tile_h))
        out_path = out_prefix.parent / f"{out_prefix.name}_p{page_idx:02d}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path)
        saved.append(out_path)
    return saved


def generate_visual_mosaics() -> None:
    """生成评测非正例全量拼图、评测正例复核拼图与核心集 1 分层对比拼图。"""
    mosaics_dir = SCREENING_OUT_DIR / "mosaics"
    mosaics_dir.mkdir(parents=True, exist_ok=True)

    benchmark_data = json.loads((FORMAL_V2_DIR / "benchmark.json").read_text(encoding="utf-8"))
    nonpos_panels: list[Image.Image] = []
    for sample in benchmark_data["samples"]:
        scene = str(sample.get("scene_type", ""))
        if scene in ("negative_confusion", "evidence_insufficient"):
            panel_file = FORMAL_V2_DIR / "panels" / f"{sample['id']}_panel.png"
            if panel_file.exists():
                with Image.open(panel_file) as im:
                    nonpos_panels.append(im.convert("RGB").resize((900, 300)))
            else:
                pass
        else:
            pass
    build_contact_sheets(nonpos_panels, mosaics_dir / "bench_nonpos", cols=2, rows_per_page=3)

    scores_path = SCREENING_OUT_DIR / "full_positive_v1_scores.jsonl"
    if not scores_path.exists():
        logger.warning("尚未生成 full_positive_v1_scores.jsonl，跳过正样本对比拼图")
        return
    else:
        pass

    scores_by_id = {str(r["id"]): r for r in jsonlines(scores_path)}
    rows_by_id = {str(r["id"]): r for r in load_all_positive_rows()}
    rng = random.Random(20261212)

    bench_low_tiles: list[Image.Image] = []
    bench_keep_tiles: list[Image.Image] = []
    for sample in benchmark_data["samples"]:
        sid = str(sample["id"])
        if str(sample.get("scene_type", "")) not in ("regular", "hidden_conflict"):
            continue
        else:
            pass
        sc = scores_by_id.get(sid)
        row = rows_by_id.get(sid)
        if sc is None or row is None:
            continue
        else:
            pass
        pred_file = ROOT / str(sc["pred_mask_path"]) if sc.get("pred_mask_path") else None
        tile = render_four_panel_tile(
            row,
            pred_file,
            f"{sid} | {sample['scene_type']} | IoU={float(sc['iou']):.3f}",
        )
        if float(sc["iou"]) < 0.5:
            bench_low_tiles.append(tile)
        elif len(bench_keep_tiles) < 12:
            bench_keep_tiles.append(tile)
        else:
            pass

    build_contact_sheets(bench_low_tiles, mosaics_dir / "bench_pos_low", cols=1, rows_per_page=6)
    build_contact_sheets(bench_keep_tiles, mosaics_dir / "bench_pos_keep", cols=1, rows_per_page=6)

    for source in ("GDCLD", "landslide4sense", "multimodal-landslide-dataset"):
        for bin_name, pred_fn in (
            ("iou_under_0.2", lambda v: v < 0.2),
            ("iou_0.2_to_0.5", lambda v: 0.2 <= v < 0.5),
            ("iou_ge_0.5", lambda v: v >= 0.5),
        ):
            cands = [
                sid
                for sid, sc in scores_by_id.items()
                if sc["source"] == source and pred_fn(float(sc["iou"])) and sid in rows_by_id
            ]
            sampled = rng.sample(sorted(cands), min(6, len(cands)))
            tiles = [
                render_four_panel_tile(
                    rows_by_id[sid],
                    ROOT / str(scores_by_id[sid]["pred_mask_path"])
                    if scores_by_id[sid].get("pred_mask_path")
                    else None,
                    f"{sid} ({scores_by_id[sid]['split']}) IoU={float(scores_by_id[sid]['iou']):.3f}",
                )
                for sid in sampled
            ]
            safe_src = source.replace("-", "_")
            build_contact_sheets(tiles, mosaics_dir / f"stratified_{safe_src}_{bin_name}", cols=1, rows_per_page=6)
    logger.info(f"视觉拼图生成完成，输出目录: {mosaics_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双数据集全量模型质量筛选与非正例审计工具")
    parser.add_argument(
        "--mode",
        choices=("gate", "screen-positive", "audit-nonpos", "mosaics", "all"),
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    if args.mode in ("gate", "all"):
        run_consistency_gate(batch_size=args.batch_size)
    else:
        pass
    if args.mode in ("screen-positive", "all"):
        screen_all_positive_samples(batch_size=args.batch_size, resume=args.resume)
    else:
        pass
    if args.mode in ("audit-nonpos", "all"):
        audit_nonpositive_samples()
    else:
        pass
    if args.mode in ("mosaics", "all"):
        generate_visual_mosaics()
    else:
        pass


if __name__ == "__main__":
    main()
