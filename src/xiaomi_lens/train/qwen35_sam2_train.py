"""24 GB 单卡两阶段训练与无泄漏内部验证管线：Stage 1 物理对齐 + Stage 2 均衡多源/负拒答 LoRA 联合微调。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random
import re
import shutil
import time

import h5py
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from ..domain_evaluation import parse_structured_answer, score as score_binary_mask
from ..model.base_interpreter import (
    JsonValue,
    RagContextInput,
    format_rag_prompt,
    load_rgb_array,
    load_single_channel_array,
)
from ..model.physical_adapter import PhysicalTensorBatch, build_physical_feature_tensor
from ..model.qwen35_sam2_interpreter import (
    LightProxyTokenizer,
    Qwen35Sam2Config,
    Qwen35Sam2Interpreter,
    Qwen35Sam2LandslideModel,
    rgb_array_to_sam2_tensor,
)
from ..rag import BimodalRetriever, CaseStore, RuleStore
from .data.domain import (
    ROOT,
    compute_physical_stats_from_arrays,
    extract_physical_summary,
    format_physical_summary,
    jsonlines,
    write_json,
)

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class SampleArrays:
    """单个训练或验证样本的对齐光学图、原始物理波段与二值掩码。"""

    rgb_array: np.ndarray
    dem_array: np.ndarray | None
    insar_array: np.ndarray | None
    dem_valid: np.ndarray | None
    insar_valid: np.ndarray | None
    mask_array: np.ndarray
    valid_array: np.ndarray
    pixel_resolution_meters: tuple[float, float]
    geotransform: list[float] | None = None


def resolve_repo_path(path_like: str | Path) -> Path:
    """将相对路径解析到仓库根目录，绝对路径原样返回。"""
    candidate = Path(path_like)
    if candidate.is_absolute():
        return candidate
    else:
        return ROOT / candidate


def seed_everything(seed: int) -> None:
    """固定 CPU 与 CUDA 随机种子，保障训练与冒烟复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    else:
        pass


def estimate_pixel_resolution_meters(geotransform: list[float] | None) -> tuple[float, float]:
    """根据 Affine 六参数估算像元地面分辨率（米），缺省按 10 米处理。"""
    if not geotransform or len(geotransform) < 6:
        return 10.0, 10.0
    else:
        pixel_x = float(geotransform[0])
        pixel_y = float(geotransform[4])
        origin_lat = float(geotransform[5])
        if abs(pixel_x) > 0.1 or abs(pixel_y) > 0.1:
            return max(abs(pixel_x), 1e-3), max(abs(pixel_y), 1e-3)
        else:
            lat_rad = np.deg2rad(np.clip(origin_lat, -85.0, 85.0))
            dx_m = max(abs(pixel_x) * 111320.0 * max(float(np.cos(lat_rad)), 0.1), 1.0)
            dy_m = max(abs(pixel_y) * 111320.0, 1.0)
            return dx_m, dy_m


def collect_forbidden_test_identities(
    benchmark_paths: list[str],
) -> tuple[set[str], set[str]]:
    """收集现有评测基准的样本 ID 与图像 SHA256，防止训练阶段发生任何数据泄漏。"""
    forbidden_ids: set[str] = set()
    forbidden_hashes: set[str] = set()
    for raw_path in benchmark_paths:
        bench_path = resolve_repo_path(raw_path)
        if not bench_path.exists():
            continue
        else:
            parsed = json.loads(bench_path.read_text(encoding="utf-8"))
            samples = parsed.get("samples", parsed) if isinstance(parsed, dict) else parsed
            if isinstance(samples, list):
                for item in samples:
                    if not isinstance(item, dict):
                        continue
                    else:
                        sample_id = str(item.get("id", "")).strip()
                        source_id = str(item.get("source_sample_id", "")).strip()
                        image_sha = str(item.get("image_sha256", "")).strip()
                        if sample_id:
                            forbidden_ids.add(sample_id)
                        else:
                            pass
                        if source_id:
                            forbidden_ids.add(source_id)
                        else:
                            pass
                        if image_sha:
                            forbidden_hashes.add(image_sha)
                        else:
                            pass
            else:
                pass
    return forbidden_ids, forbidden_hashes


def validate_training_rows_isolation(
    rows: list[dict[str, object]],
    benchmark_paths: list[str],
) -> None:
    """强校验地理与划分隔离红线：训练清单只允许 split=='train' 且严禁命中评测集。"""
    forbidden_ids, forbidden_hashes = collect_forbidden_test_identities(benchmark_paths)
    for row in rows:
        sample_id = str(row.get("id", "<unknown>"))
        split_name = str(row.get("split", "")).strip().lower()
        if split_name != "train":
            raise ValueError(
                f"地理隔离违规：训练数据禁止包含非训练集样本 id={sample_id}, split={split_name!r}"
            )
        else:
            pass
        source_sample_id = str(row.get("source_sample_id", "")).strip()
        image_sha = str(row.get("image_sha256", "")).strip()
        if sample_id in forbidden_ids or (source_sample_id and source_sample_id in forbidden_ids):
            raise ValueError(f"地理隔离违规：训练样本 id={sample_id} 命中评测基准 ID")
        else:
            pass
        if image_sha and image_sha in forbidden_hashes:
            raise ValueError(f"地理隔离违规：训练样本 id={sample_id} 命中评测基准图像哈希")
        else:
            pass


def split_supplement_train_val(
    supplement_rows: list[dict[str, object]],
    val_count: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """按场景与区域分层切出内部无泄漏负样本/拒答验证集，与训练子集严格零重叠。"""
    if val_count <= 0 or not supplement_rows:
        return list(supplement_rows), []
    else:
        capped_val = min(val_count, max(1, len(supplement_rows) // 2))
        buckets: dict[tuple[str, str], list[dict[str, object]]] = {}
        for row in supplement_rows:
            scene = str(row.get("scene_type", "negative_confusion" if row.get("is_negative") else "evidence_insufficient"))
            region = str(row.get("region_id", "unknown"))
            key = (scene, region)
            if key not in buckets:
                buckets[key] = []
            else:
                pass
            buckets[key].append(row)

        rng = random.Random(seed)
        sorted_keys = sorted(buckets.keys())
        val_rows: list[dict[str, object]] = []
        train_rows: list[dict[str, object]] = []
        total_len = len(supplement_rows)
        quotas: dict[tuple[str, str], int] = {}
        assigned = 0
        for key in sorted_keys:
            bucket_size = len(buckets[key])
            raw_quota = int(round(capped_val * bucket_size / float(total_len)))
            quota = min(bucket_size - 1, raw_quota) if bucket_size > 1 else 0
            quotas[key] = quota
            assigned += quota

        for key in sorted_keys:
            if assigned >= capped_val:
                break
            else:
                pass
            if len(buckets[key]) - quotas[key] > 1:
                quotas[key] += 1
                assigned += 1
            else:
                pass

        for key in sorted_keys:
            items = list(buckets[key])
            rng.shuffle(items)
            q = quotas[key]
            val_rows.extend(items[:q])
            train_rows.extend(items[q:])

        val_ids = {str(r.get("id", "")) for r in val_rows}
        train_ids = {str(r.get("id", "")) for r in train_rows}
        assert not (val_ids & train_ids), "内部验证切分与训练补充集存在重叠样本"
        return train_rows, val_rows


def select_balanced_positive_rows(
    base_rows: list[dict[str, object]],
    max_samples_per_source: dict[str, int] | None,
    seed: int,
) -> list[dict[str, object]]:
    """按来源执行确定性上限采样，避免纯光学样本淹没多源 DEM+InSAR 特征与负/拒答监督。"""
    if not max_samples_per_source:
        return list(base_rows)
    else:
        grouped: dict[str, list[dict[str, object]]] = {}
        for row in base_rows:
            source_name = str(row.get("source", "unknown"))
            if source_name not in grouped:
                grouped[source_name] = []
            else:
                pass
            grouped[source_name].append(row)

        selected: list[dict[str, object]] = []
        rng = random.Random(seed)
        for source_name in sorted(grouped.keys()):
            items = list(grouped[source_name])
            limit_val = max_samples_per_source.get(source_name)
            if limit_val is not None and int(limit_val) > 0 and len(items) > int(limit_val):
                rng.shuffle(items)
                items = items[: int(limit_val)]
            else:
                pass
            selected.extend(items)
        return selected


def load_training_sample_arrays(row: dict[str, object]) -> SampleArrays:
    """从训练或验证行读取光学 RGB、原始 H5 多源物理通道与掩码（单次 H5 读取）。"""
    images_obj = row.get("images")
    if not isinstance(images_obj, list) or not images_obj:
        raise ValueError(f"样本缺少 images 字段: id={row.get('id')}")
    else:
        pass
    rgb_path = resolve_repo_path(str(images_obj[-1]))
    rgb_array = load_rgb_array(rgb_path)
    height, width = rgb_array.shape[:2]

    dem_array: np.ndarray | None = None
    insar_array: np.ndarray | None = None
    dem_valid: np.ndarray | None = None
    insar_valid: np.ndarray | None = None
    geotransform: list[float] | None = None

    raw_files = row.get("raw_files")
    raw_h5_value = row.get("raw_h5")
    if raw_h5_value is None and isinstance(raw_files, dict):
        raw_h5_value = raw_files.get("image_hdf5")
    else:
        pass

    if raw_h5_value is not None:
        h5_path = resolve_repo_path(str(raw_h5_value))
        if h5_path.exists():
            with h5py.File(h5_path, "r") as handle:
                cube = handle["image"][:]
                if "pixel_valid" in handle:
                    pixel_valid = handle["pixel_valid"][:].astype(bool)
                else:
                    pixel_valid = np.ones(cube.shape, dtype=bool)
                if "channel_valid" in handle:
                    pixel_valid &= handle["channel_valid"][:].astype(bool)[:, None, None]
                else:
                    pass
                gt_attr = handle.attrs.get("geotransform")
                if gt_attr is not None:
                    geotransform = [float(val) for val in gt_attr]
                else:
                    pass
            # 多源 5 通道 HDF5 固定布局为 [R, G, B, DEM, InSAR]。
            if cube.ndim == 3 and cube.shape[0] == 5:
                dem_array = cube[3].astype(np.float32)
                dem_valid = pixel_valid[3].astype(bool)
                insar_array = cube[4].astype(np.float32)
                insar_valid = pixel_valid[4].astype(bool)
            else:
                pass
        else:
            pass
    else:
        pass

    if dem_array is None and row.get("dem_tif"):
        dem_path = resolve_repo_path(str(row["dem_tif"]))
        if dem_path.exists():
            dem_array = load_single_channel_array(dem_path)
        else:
            pass
    else:
        pass
    if insar_array is None and row.get("insar_tif"):
        insar_path = resolve_repo_path(str(row["insar_tif"]))
        if insar_path.exists():
            insar_array = load_single_channel_array(insar_path)
        else:
            pass
    else:
        pass

    if geotransform is None:
        source_record = row.get("source_record")
        if isinstance(source_record, dict) and isinstance(source_record.get("geotransform"), list):
            geotransform = [float(val) for val in source_record["geotransform"]]
        else:
            pass
    else:
        pass

    mask_path_val = row.get("mask")
    if mask_path_val is not None and resolve_repo_path(str(mask_path_val)).exists():
        mask_array = np.asarray(Image.open(resolve_repo_path(str(mask_path_val)))) > 0
    else:
        mask_array = np.zeros((height, width), dtype=np.bool_)

    valid_path_val = row.get("valid")
    if valid_path_val is not None and resolve_repo_path(str(valid_path_val)).exists():
        valid_array = np.asarray(Image.open(resolve_repo_path(str(valid_path_val)))) > 0
    else:
        valid_array = np.ones((height, width), dtype=np.bool_)

    return SampleArrays(
        rgb_array=rgb_array,
        dem_array=dem_array,
        insar_array=insar_array,
        dem_valid=dem_valid,
        insar_valid=insar_valid,
        mask_array=mask_array,
        valid_array=valid_array,
        pixel_resolution_meters=estimate_pixel_resolution_meters(geotransform),
        geotransform=geotransform,
    )


def compute_sample_physical_summary(
    row: dict[str, object],
    sample_arrays: SampleArrays | None,
) -> tuple[dict[str, object], str]:
    """优先复用行内缓存或已加载内存数组计算物理摘要，避免训练期二次读取 H5。"""
    existing_stats = row.get("physical_stats")
    existing_summary = str(row.get("physical_summary", "") or "").strip()
    if isinstance(existing_stats, dict) and existing_summary:
        return existing_stats, existing_summary
    elif isinstance(existing_stats, dict):
        return existing_stats, str(format_physical_summary(existing_stats))
    elif sample_arrays is not None:
        stats = compute_physical_stats_from_arrays(
            sample_arrays.rgb_array,
            dem=sample_arrays.dem_array,
            insar=sample_arrays.insar_array,
            optical_valid=sample_arrays.valid_array,
            dem_valid=sample_arrays.dem_valid,
            insar_valid=sample_arrays.insar_valid,
            geotransform=sample_arrays.geotransform,
        )
        return stats, str(format_physical_summary(stats))
    else:
        try:
            stats, summary = extract_physical_summary(row)
            return stats, str(summary)
        except Exception:
            return {}, ""


def build_rag_prompt_retriever(data_cfg: dict[str, object]) -> BimodalRetriever | None:
    """按需加载双模态 RAG 检索器用于 Stage 2 提示词混合训练（严格防泄漏过滤）。"""
    if not bool(data_cfg.get("rag_prompt_mix", False)):
        return None
    else:
        rules_raw = data_cfg.get("rules_path")
        cases_raw = data_cfg.get("cases_path")
        rule_store: RuleStore | None = None
        case_store: CaseStore | None = None
        if rules_raw is not None:
            rules_path = resolve_repo_path(str(rules_raw))
            if rules_path.exists():
                rule_store = RuleStore.from_json(rules_path)
            else:
                logger.warning(f"未找到规则库 {rules_path}，RAG 混合训练将跳过规则检索")
        else:
            pass
        if cases_raw is not None:
            cases_path = resolve_repo_path(str(cases_raw))
            if cases_path.exists():
                case_store = CaseStore.from_json(cases_path)
            else:
                logger.warning(f"未找到案例库 {cases_path}，RAG 混合训练将跳过案例检索")
        else:
            pass
        if rule_store is None and case_store is None:
            return None
        else:
            return BimodalRetriever(
                rule_store=rule_store,
                case_store=case_store,
                repo_root=ROOT,
            )


def build_structured_training_pair(
    row: dict[str, object],
    seg_token: str,
    use_physical_summary_prompt: bool,
    sample_arrays: SampleArrays | None = None,
    retriever: BimodalRetriever | None = None,
    prompt_mode: str = "phys_only",
) -> tuple[str, str, bool]:
    """构造五段式结构化提示词与目标回答；负样本和拒答样本绝不输出 [SEG]。"""
    phys_stats: dict[str, object] = {}
    physical_summary = ""
    if use_physical_summary_prompt or prompt_mode in ("phys_only", "full_rag"):
        phys_stats, physical_summary = compute_sample_physical_summary(row, sample_arrays)
    else:
        pass

    rag_context: RagContextInput
    if prompt_mode == "base_only":
        rag_context = {
            "physical_summary": "",
            "use_phys_summary": False,
            "use_rule_rag": False,
            "use_case_rag": False,
            "structured_output": True,
        }
    elif prompt_mode == "full_rag" and retriever is not None and phys_stats:
        images_obj = row.get("images")
        image_paths = [str(item) for item in images_obj] if isinstance(images_obj, list) else []
        footprint_obj = row.get("footprint")
        footprint_list = [float(val) for val in footprint_obj] if isinstance(footprint_obj, list) else None
        dhash_raw = row.get("dhash")
        dhash_int = int(dhash_raw) if isinstance(dhash_raw, (int, float)) else None
        ret = retriever.retrieve(
            phys_stats,
            image_paths,
            use_rule_rag=retriever.rule_store is not None,
            use_case_rag=retriever.case_store is not None,
            top_k_rules=3,
            top_k_cases=2,
            query_id=str(row.get("id", "")) or None,
            query_source_id=str(row.get("source_sample_id", "")) or None,
            query_image_sha256=str(row.get("image_sha256", "") or ""),
            query_optical_sha256=str(row.get("optical_sha256", "") or ""),
            query_dhash=dhash_int,
            query_footprint=footprint_list,
        )
        rag_context = {
            "physical_summary": physical_summary,
            "retrieved_rules": ret.rules,  # type: ignore[typeddict-item]
            "retrieved_cases": ret.cases,  # type: ignore[typeddict-item]
            "use_phys_summary": bool(physical_summary),
            "use_rule_rag": bool(ret.rules),
            "use_case_rag": bool(ret.cases),
            "structured_output": True,
            "abstention_gated": bool(getattr(ret, "abstention_gated", False)),
        }
    else:
        rag_context = {
            "physical_summary": physical_summary,
            "use_phys_summary": bool(physical_summary) and use_physical_summary_prompt,
            "use_rule_rag": False,
            "use_case_rag": False,
            "structured_output": True,
        }

    prompt_text, _meta = format_rag_prompt(
        rag_context=rag_context,
        seg_token=seg_token,
    )

    should_abstain = bool(row.get("should_abstain", False))
    positive_pixels = int(row.get("positive_pixels", 0) or 0)
    is_negative = bool(row.get("is_negative", False)) or (not should_abstain and positive_pixels == 0)

    explicit_structured = str(row.get("structured_answer", "") or "").strip()
    if not explicit_structured:
        raw_answer_candidate = str(row.get("answer", "") or "").strip()
        if "[判断状态]" in raw_answer_candidate and "[定位区域]" in raw_answer_candidate:
            explicit_structured = raw_answer_candidate
        else:
            pass
    else:
        pass

    if explicit_structured:
        target_text = explicit_structured.replace("<|mask|>", seg_token)
        if should_abstain or is_negative:
            target_text = target_text.replace(seg_token, "")
            return prompt_text, target_text, False
        else:
            has_target_mask = seg_token in target_text
            return prompt_text, target_text, has_target_mask
    else:
        pass

    if should_abstain:
        reason = str(row.get("abstain_reason", "") or "光学影像存在严重遮挡或辅助观测失相干，有效证据不足。")
        target_text = (
            f"[形态部位] {reason}\n"
            "[周边环境] 周边未见明显人工设施或无法辨认。\n"
            f"[证据依据] {physical_summary if physical_summary else '多源有效观测不足，无法可靠判别。'}\n"
            "[判断状态] 无法判断（证据不足）\n"
            "[定位区域] 无"
        )
        return prompt_text, target_text, False
    elif is_negative:
        target_text = (
            "[形态部位] 图像内未见明确滑坡体边界与典型滑动形态，坡面或地表纹理连续。\n"
            "[周边环境] 周边未见明显人工设施或无法辨认。\n"
            f"[证据依据] {physical_summary if physical_summary else '光学影像与辅助特征未呈现一致的滑坡迹象。'}\n"
            "[判断状态] 可判断：未检测到滑坡\n"
            "[定位区域] 无"
        )
        return prompt_text, target_text, False
    else:
        raw_answer = str(row.get("answer", "") or "")
        bbox_match = re.search(r"<bbox>.*?</bbox>", raw_answer, flags=re.S)
        bbox_token = bbox_match.group(0) if bbox_match is not None else ""
        cleaned_morph = re.sub(r"<bbox>.*?</bbox>|<\|[^>]+\|>|</?mask>", "", raw_answer, flags=re.S).strip()
        if not cleaned_morph:
            cleaned_morph = "光学图像中可见滑坡区域。"
        else:
            pass
        evidence_line = physical_summary if physical_summary else "光学图像呈现明确滑坡形态依据。"
        target_text = (
            f"[形态部位] {cleaned_morph}\n"
            "[周边环境] 周边未见明显人工设施或无法辨认。\n"
            f"[证据依据] {evidence_line}\n"
            "[判断状态] 可判断：检测到滑坡\n"
            f"[定位区域] {bbox_token}{seg_token}"
        )
        return prompt_text, target_text, True


def prepare_vlm_training_tensors(
    model: Qwen35Sam2LandslideModel,
    rgb_array: np.ndarray,
    prompt_text: str,
    target_text: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """编码单个样本的图文输入与仅监督回复段的 labels（提示词段置为 -100）。"""
    if model.config.llm_backend == "qwen3_5":
        rgb_pil = Image.fromarray(rgb_array)
        bound = model.config.vlm_image_edge
        ratio = bound / max(rgb_pil.size)
        resized_size = (
            max(32, round(rgb_pil.size[0] * ratio / 32) * 32),
            max(32, round(rgb_pil.size[1] * ratio / 32) * 32),
        )
        rgb_resized = rgb_pil.resize(resized_size, Image.Resampling.BICUBIC)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb_resized},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        prefix = model.processor.apply_chat_template(  # type: ignore[attr-defined]
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = f"{prefix}{target_text}<|im_end|>"
        prefix_batch = model.processor(  # type: ignore[operator]
            text=[prefix],
            images=[rgb_resized],
            return_tensors="pt",
            add_special_tokens=False,
        )
        full_batch = model.processor(  # type: ignore[operator]
            text=[full_text],
            images=[rgb_resized],
            return_tensors="pt",
            add_special_tokens=False,
        )
        if int(full_batch["input_ids"].shape[1]) > model.config.max_seq_len:
            raise ValueError(
                f"训练样本长度 {int(full_batch['input_ids'].shape[1])} 超出上限 {model.config.max_seq_len}"
            )
        else:
            pass
        prefix_len = int(prefix_batch["input_ids"].shape[1])
        labels = full_batch["input_ids"].clone()
        labels[:, :prefix_len] = -100
        vlm_inputs = {
            key: value.to(device)
            for key, value in full_batch.items()
            if isinstance(value, torch.Tensor)
        }
        return vlm_inputs, labels.to(device)
    else:
        assert isinstance(model.processor, LightProxyTokenizer)
        prefix_ids = model.processor.encode_text(prompt_text)
        target_ids = model.processor.encode_text(target_text)
        full_ids = torch.tensor([prefix_ids + target_ids], device=device, dtype=torch.long)
        labels = full_ids.clone()
        labels[:, : len(prefix_ids)] = -100
        return {"input_ids": full_ids}, labels


def prepare_mask_target_tensors(
    mask_array: np.ndarray,
    valid_array: np.ndarray,
    target_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """缩放掩码与有效区至解码分辨率，极小目标通过最大池化保活避免最近邻漏检。"""
    mask_resized = (
        np.asarray(
            Image.fromarray(mask_array.astype(np.uint8) * 255).resize(
                (target_size, target_size), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    valid_resized = (
        np.asarray(
            Image.fromarray(valid_array.astype(np.uint8) * 255).resize(
                (target_size, target_size), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    if (mask_array & valid_array).any() and not (mask_resized & valid_resized).any():
        source = torch.tensor((mask_array & valid_array)[None, None], dtype=torch.float32)
        pooled = F.adaptive_max_pool2d(source, (target_size, target_size))[0, 0].numpy() > 0
        mask_resized = pooled
        valid_resized = valid_resized | pooled
    else:
        pass
    mask_tensor = torch.from_numpy(mask_resized.astype(np.uint8))[None, None].to(device)
    valid_tensor = torch.from_numpy(valid_resized.astype(np.bool_))[None, None].to(device)
    return mask_tensor, valid_tensor


def save_stage_checkpoint(
    destination: Path,
    model: Qwen35Sam2LandslideModel,
    stage: int,
    epoch: int,
    step: int,
    metrics: dict[str, JsonValue],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    best_score: float = -1.0,
    epoch_completed: bool = False,
) -> None:
    """原子保存可训练权重、优化器与调度器状态，支持断线后精确续训。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".partial")
    payload: dict[str, object] = {
        "stage": int(stage),
        "epoch": int(epoch),
        "step": int(step),
        "epoch_completed": bool(epoch_completed),
        "best_score": float(best_score),
        "trainable": model.trainable_state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "parameter_summary": model.parameter_summary(),
        "metrics": metrics,
    }
    torch.save(payload, str(temp_path))
    temp_path.replace(destination)


def build_optimizer(
    model: Qwen35Sam2LandslideModel,
    adapter_lr: float,
    decoder_lr: float,
    lora_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """按物理适配器、分割解码头与语言 LoRA/[SEG] 嵌入增量分别设置学习率组。"""
    adapter_params: list[torch.nn.Parameter] = []
    decoder_params: list[torch.nn.Parameter] = []
    lora_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        elif name.startswith("physical_adapter."):
            adapter_params.append(param)
        elif "lora_" in name or name.startswith("vlm.") or name == "seg_token_embedding_delta":
            lora_params.append(param)
        else:
            decoder_params.append(param)

    param_groups: list[dict[str, object]] = []
    if adapter_params:
        param_groups.append({"params": adapter_params, "lr": adapter_lr, "weight_decay": weight_decay})
    else:
        pass
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": decoder_lr, "weight_decay": weight_decay})
    else:
        pass
    if lora_params and lora_lr > 0.0:
        param_groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.0})
    else:
        pass
    if not param_groups:
        raise RuntimeError("未找到任何可训练参数，请检查 stage 冻结配置")
    else:
        pass
    return torch.optim.AdamW(param_groups)  # type: ignore[arg-type]


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_optimizer_steps: int,
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """线性预热 + 余弦退火学习率调度器，防止长程训练后期振荡。"""
    safe_total = max(1, int(total_optimizer_steps))
    warmup_steps = max(1, int(round(safe_total * float(warmup_ratio)))) if safe_total >= 10 else 0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        elif safe_total <= warmup_steps:
            return 1.0
        else:
            progress = min(1.0, float(current_step - warmup_steps) / float(max(1, safe_total - warmup_steps)))
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine_factor)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def load_yaml_config(config_path: Path) -> dict[str, object]:
    """读取训练 YAML 配置。"""
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"配置文件顶层必须为映射结构: {config_path}")
    else:
        return loaded


def assemble_training_and_val_rows(
    data_cfg: dict[str, object],
    stage: int,
    seed: int,
    supplement_override: Path | None,
    allow_missing_supplement: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """加载训练集、正样本验证集与无泄漏切分出的负/拒答内部验证集，并执行地理隔离校验。"""
    train_path = resolve_repo_path(str(data_cfg["train_jsonl"]))
    if not train_path.exists():
        raise FileNotFoundError(f"未找到训练清单: {train_path}")
    else:
        pass
    base_rows: list[dict[str, object]] = jsonlines(train_path)
    multisource_only = bool(data_cfg.get("multisource_only", False))
    if multisource_only:
        base_rows = [
            row for row in base_rows if str(row.get("source", "")) == "multimodal-landslide-dataset"
        ]
    else:
        pass

    max_per_source_raw = data_cfg.get("max_samples_per_source")
    if isinstance(max_per_source_raw, dict):
        max_per_source = {str(k): int(v) for k, v in max_per_source_raw.items() if v is not None}
    else:
        max_per_source = None
    balanced_positive_rows = select_balanced_positive_rows(base_rows, max_per_source, seed=seed)

    combined_rows: list[dict[str, object]] = list(balanced_positive_rows)
    supplement_val_rows: list[dict[str, object]] = []
    supplement_cfg_path = supplement_override if supplement_override is not None else data_cfg.get("supplement_jsonl")
    if stage == 2 and supplement_cfg_path is not None:
        supp_path = resolve_repo_path(str(supplement_cfg_path))
        if supp_path.exists():
            supplement_all_rows: list[dict[str, object]] = jsonlines(supp_path)
            val_holdout_count = int(data_cfg.get("supplement_val_count", 30))
            supp_train_rows, supplement_val_rows = split_supplement_train_val(
                supplement_all_rows,
                val_count=val_holdout_count,
                seed=seed,
            )
            repeat_factor = max(1, int(data_cfg.get("supplement_repeat_factor", 1)))
            for _ in range(repeat_factor):
                combined_rows.extend(supp_train_rows)
            logger.info(
                f"已融合子窗口 A 补充集: train_rows={len(supp_train_rows)}, "
                f"val_holdout={len(supplement_val_rows)}, repeat={repeat_factor}"
            )
        elif allow_missing_supplement:
            logger.warning(f"未找到补充集 {supp_path}，因指定 --allow-missing-supplement 仅使用主训练集冒烟")
        else:
            raise FileNotFoundError(
                f"Stage 2 正式训练缺少子窗口 A 负样本/拒答补充集: {supp_path}。"
                "请先等待子窗口 A 产出该文件，或仅在冒烟时传入 --allow-missing-supplement。"
            )
    else:
        pass

    forbidden_paths_obj = data_cfg.get("forbidden_benchmark_paths", [])
    forbidden_paths = [str(item) for item in forbidden_paths_obj] if isinstance(forbidden_paths_obj, list) else []
    validate_training_rows_isolation(combined_rows, forbidden_paths)
    if supplement_val_rows:
        validate_training_rows_isolation(supplement_val_rows, forbidden_paths)
    else:
        pass

    val_rows: list[dict[str, object]] = []
    val_jsonl_raw = data_cfg.get("val_jsonl")
    if val_jsonl_raw is not None:
        val_path = resolve_repo_path(str(val_jsonl_raw))
        if val_path.exists():
            val_rows = jsonlines(val_path)
        else:
            pass
    else:
        pass

    return combined_rows, val_rows, supplement_val_rows


def build_stage2_internal_val_subset(
    val_positive_rows: list[dict[str, object]],
    supplement_val_rows: list[dict[str, object]],
    multisource_pos_limit: int,
    optical_pos_limit: int,
    val_limit: int | None,
    seed: int,
) -> list[dict[str, object]]:
    """构造覆盖多源正样本、缺模态纯光学正样本、负样本与拒答四类的内部验证集。"""
    rng = random.Random(seed + 999)
    mm_pos = [row for row in val_positive_rows if str(row.get("source", "")) == "multimodal-landslide-dataset"]
    opt_pos = [row for row in val_positive_rows if str(row.get("source", "")) == "GDCLD"]
    rng.shuffle(mm_pos)
    rng.shuffle(opt_pos)

    picked_mm = mm_pos[: max(0, multisource_pos_limit)]
    picked_opt = opt_pos[: max(0, optical_pos_limit)]
    neg_rows = [row for row in supplement_val_rows if bool(row.get("is_negative", False))]
    abs_rows = [row for row in supplement_val_rows if bool(row.get("should_abstain", False))]

    if val_limit is not None and val_limit > 0:
        # 冒烟限流模式下优先每类各抽 1 条，确保四类指标均可验证。
        selected: list[dict[str, object]] = []
        for group in (picked_mm, picked_opt, neg_rows, abs_rows):
            if group and len(selected) < val_limit:
                selected.append(group[0])
            else:
                pass
        remaining_pool = picked_mm[1:] + picked_opt[1:] + neg_rows[1:] + abs_rows[1:]
        for item in remaining_pool:
            if len(selected) >= val_limit:
                break
            else:
                selected.append(item)
        return selected
    else:
        return picked_mm + picked_opt + neg_rows + abs_rows


def evaluate_stage1_validation(
    model: Qwen35Sam2LandslideModel,
    val_rows: list[dict[str, object]],
    use_phys_prompt: bool,
    val_limit: int | None,
    device: torch.device,
) -> dict[str, JsonValue]:
    """Stage 1 内部验证：计算多源验证集分割 mIoU 与 F1（严禁引入任何边缘检测指标）。"""
    mm_val = [row for row in val_rows if str(row.get("source", "")) == "multimodal-landslide-dataset"]
    if val_limit is not None and val_limit > 0:
        mm_val = mm_val[:val_limit]
    else:
        pass
    if not mm_val:
        return {
            "stage": 1,
            "val_count": 0,
            "val_mIoU": 0.0,
            "val_F1": 0.0,
            "selection_score": 0.0,
        }
    else:
        pass

    was_training = model.training
    model.eval()
    ious: list[float] = []
    f1s: list[float] = []
    use_autocast = device.type == "cuda"

    with torch.inference_mode():
        for row in mm_val:
            sample_arrays = load_training_sample_arrays(row)
            prompt_text, target_text, has_target_mask = build_structured_training_pair(
                row=row,
                seg_token=model.config.seg_token,
                use_physical_summary_prompt=use_phys_prompt,
                sample_arrays=sample_arrays,
                prompt_mode="phys_only",
            )
            if not has_target_mask:
                continue
            else:
                pass
            vlm_inputs, labels = prepare_vlm_training_tensors(
                model=model,
                rgb_array=sample_arrays.rgb_array,
                prompt_text=prompt_text,
                target_text=target_text,
                device=device,
            )
            rgb_sam2_tensor = rgb_array_to_sam2_tensor(
                rgb_array=sample_arrays.rgb_array,
                target_size=model.config.sam2_image_size,
                device=device,
                dtype=torch.float32,
            )
            if sample_arrays.dem_array is not None or sample_arrays.insar_array is not None:
                physical_batch: PhysicalTensorBatch | None = build_physical_feature_tensor(
                    target_height=model.config.sam2_image_size,
                    target_width=model.config.sam2_image_size,
                    dem_elevation_meters=sample_arrays.dem_array,
                    insar_encoded_values=sample_arrays.insar_array,
                    dem_valid=sample_arrays.dem_valid,
                    insar_valid=sample_arrays.insar_valid,
                    pixel_resolution_meters=sample_arrays.pixel_resolution_meters,
                    device=device,
                    dtype=torch.float32,
                )
            else:
                physical_batch = None

            input_ids = vlm_inputs["input_ids"]
            seg_positions = (input_ids[0] == model.seg_token_id).nonzero(as_tuple=False).flatten()
            assistant_pos = [
                int(pos.item()) for pos in seg_positions if int(labels[0, int(pos.item())].item()) != -100
            ]
            if not assistant_pos:
                continue
            else:
                with torch.autocast(device_type=device.type, dtype=model.compute_dtype, enabled=use_autocast):
                    last_hidden = model.extract_vlm_hidden_states(vlm_inputs, rgb_sam2_tensor)
                pos_idx = torch.tensor(assistant_pos, device=device, dtype=torch.long)
                pred_logits = model.decode_from_seg_hidden(
                    rgb_sam2_tensor=rgb_sam2_tensor,
                    seg_hidden_states=last_hidden[0, pos_idx, :],
                    physical_batch=physical_batch,
                )
                merged_probs = pred_logits.sigmoid().amax(dim=0, keepdim=True)
                resized_probs = F.interpolate(
                    merged_probs.float(),
                    size=sample_arrays.mask_array.shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                pred_mask = (resized_probs.detach().cpu().numpy() >= model.config.mask_threshold).astype(np.bool_)
                metrics = score_binary_mask(pred_mask, sample_arrays.mask_array, sample_arrays.valid_array)
                ious.append(float(metrics["iou"]))
                f1s.append(float(metrics["dice"]))

    if was_training:
        model.train()
    else:
        pass

    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    return {
        "stage": 1,
        "val_count": len(ious),
        "val_mIoU": round(mean_iou, 4),
        "val_F1": round(mean_f1, 4),
        "selection_score": round(mean_iou, 4),
    }


def evaluate_stage2_validation(
    model: Qwen35Sam2LandslideModel,
    val_subset: list[dict[str, object]],
    use_phys_prompt: bool,
    output_preds_path: Path | None = None,
) -> dict[str, JsonValue]:
    """Stage 2 无泄漏内部验证：自由生成并核验 mIoU/F1、五段式合规率、负样本误报率与 Abstention F1。"""
    if not val_subset:
        return {
            "stage": 2,
            "val_count": 0,
            "selection_score": 0.0,
            "acceptance_gates_passed": False,
        }
    else:
        pass

    was_training = model.training
    model.eval()
    interpreter = Qwen35Sam2Interpreter(
        config=model.config,
        lazy_load=True,
        preloaded_model=model,
    )

    mm_ious: list[float] = []
    mm_f1s: list[float] = []
    opt_ious: list[float] = []
    opt_f1s: list[float] = []
    format_compliant_flags: list[bool] = []
    neg_fp_flags: list[bool] = []
    abs_tp = 0
    abs_fp = 0
    abs_fn = 0
    records: list[dict[str, JsonValue]] = []

    for row in val_subset:
        sample_arrays = load_training_sample_arrays(row)
        _stats, physical_summary = compute_sample_physical_summary(row, sample_arrays)
        rag_ctx: RagContextInput = {
            "physical_summary": physical_summary,
            "use_phys_summary": bool(physical_summary) and use_phys_prompt,
            "use_rule_rag": False,
            "use_case_rag": False,
            "structured_output": True,
        }
        pred = interpreter.predict(
            rgb=sample_arrays.rgb_array,
            dem=sample_arrays.dem_array,
            insar=sample_arrays.insar_array,
            rag_context=rag_ctx,
        )
        parsed = parse_structured_answer(
            pred.raw_answer,
            mask_count=pred.mask_count,
            predicted_pixels=int(pred.mask.sum()),
        )
        format_compliant = bool(parsed["format_compliant"])
        format_compliant_flags.append(format_compliant)

        should_abstain = bool(row.get("should_abstain", False))
        is_negative = bool(row.get("is_negative", False))
        predicted_abstain = bool(parsed["predicted_abstain"])
        if should_abstain and predicted_abstain:
            abs_tp += 1
        elif (not should_abstain) and predicted_abstain:
            abs_fp += 1
        elif should_abstain and (not predicted_abstain):
            abs_fn += 1
        else:
            pass

        sample_iou: float | None = None
        sample_f1: float | None = None
        if should_abstain:
            pass
        elif is_negative:
            is_fp = bool(pred.mask.any()) or (pred.mask_count > 0) or bool(parsed["predicted_positive_text"])
            neg_fp_flags.append(is_fp)
        else:
            metrics = score_binary_mask(pred.mask, sample_arrays.mask_array, sample_arrays.valid_array)
            sample_iou = float(metrics["iou"])
            sample_f1 = float(metrics["dice"])
            if sample_arrays.dem_array is not None or sample_arrays.insar_array is not None:
                mm_ious.append(sample_iou)
                mm_f1s.append(sample_f1)
            else:
                opt_ious.append(sample_iou)
                opt_f1s.append(sample_f1)

        records.append(
            {
                "id": str(row.get("id", "")),
                "source": str(row.get("source", "")),
                "scene_type": str(row.get("scene_type", "positive")),
                "is_negative": is_negative,
                "should_abstain": should_abstain,
                "mask_count": pred.mask_count,
                "predicted_pixels": int(pred.mask.sum()),
                "format_compliant": format_compliant,
                "predicted_abstain": predicted_abstain,
                "iou": round(sample_iou, 4) if sample_iou is not None else None,
                "f1": round(sample_f1, 4) if sample_f1 is not None else None,
                "seconds": round(pred.seconds, 3),
                "raw_answer": pred.raw_answer,
            }
        )

    if output_preds_path is not None:
        output_preds_path.parent.mkdir(parents=True, exist_ok=True)
        with output_preds_path.open("w", encoding="utf-8") as handle:
            for item in records:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        pass

    if was_training:
        model.train()
    else:
        pass

    all_pos_ious = mm_ious + opt_ious
    all_pos_f1s = mm_f1s + opt_f1s
    pos_miou = float(np.mean(all_pos_ious)) if all_pos_ious else 0.0
    pos_f1 = float(np.mean(all_pos_f1s)) if all_pos_f1s else 0.0
    mm_miou = float(np.mean(mm_ious)) if mm_ious else 0.0
    mm_f1 = float(np.mean(mm_f1s)) if mm_f1s else 0.0
    opt_miou = float(np.mean(opt_ious)) if opt_ious else 0.0
    opt_f1 = float(np.mean(opt_f1s)) if opt_f1s else 0.0
    format_rate = float(np.mean(format_compliant_flags)) if format_compliant_flags else 0.0
    neg_fp_rate = float(np.mean(neg_fp_flags)) if neg_fp_flags else 0.0
    abs_precision = abs_tp / float(abs_tp + abs_fp) if (abs_tp + abs_fp) > 0 else 0.0
    abs_recall = abs_tp / float(abs_tp + abs_fn) if (abs_tp + abs_fn) > 0 else 0.0
    abs_f1 = (
        2.0 * abs_precision * abs_recall / (abs_precision + abs_recall)
        if (abs_precision + abs_recall) > 0.0
        else 0.0
    )

    selection_score = (
        0.4 * pos_miou
        + 0.2 * format_rate
        + 0.2 * (1.0 - neg_fp_rate)
        + 0.2 * abs_f1
    )
    gates_passed = (
        format_rate > 0.025
        and (not neg_fp_flags or neg_fp_rate < 1.0)
        and ((abs_tp + abs_fn) == 0 or abs_f1 > 0.0)
    )
    return {
        "stage": 2,
        "val_count": len(records),
        "multisource_pos_count": len(mm_ious),
        "optical_only_pos_count": len(opt_ious),
        "negative_count": len(neg_fp_flags),
        "abstain_count": abs_tp + abs_fn,
        "multisource_pos_mIoU": round(mm_miou, 4),
        "multisource_pos_F1": round(mm_f1, 4),
        "optical_only_pos_mIoU": round(opt_miou, 4),
        "optical_only_pos_F1": round(opt_f1, 4),
        "positive_mIoU": round(pos_miou, 4),
        "positive_F1": round(pos_f1, 4),
        "format_compliant_rate": round(format_rate, 4),
        "negative_false_positive_rate": round(neg_fp_rate, 4),
        "abstention_precision": round(abs_precision, 4),
        "abstention_recall": round(abs_recall, 4),
        "abstention_f1": round(abs_f1, 4),
        "selection_score": round(selection_score, 4),
        "acceptance_gates_passed": bool(gates_passed),
    }


def build_model_config_from_args(
    cfg: dict[str, object],
    args: argparse.Namespace,
) -> Qwen35Sam2Config:
    """合并 YAML 与命令行覆盖项，构造 Qwen35Sam2Config。"""
    model_cfg_raw = cfg["model"]
    assert isinstance(model_cfg_raw, dict)
    high_res_raw = model_cfg_raw.get("high_res_channels", [32, 64])
    assert isinstance(high_res_raw, list) and len(high_res_raw) == 2
    return Qwen35Sam2Config(
        qwen_model_path=str(args.qwen_model if args.qwen_model is not None else model_cfg_raw["qwen_model_path"]),
        llm_backend=str(args.llm_backend if args.llm_backend is not None else model_cfg_raw.get("llm_backend", "qwen3_5")),
        sam2_backend=str(args.sam2_backend if args.sam2_backend is not None else model_cfg_raw.get("sam2_backend", "official")),
        sam2_config_name=str(model_cfg_raw.get("sam2_config_name", "configs/sam2.1/sam2.1_hiera_b+.yaml")),
        sam2_checkpoint_path=str(
            args.sam2_checkpoint if args.sam2_checkpoint is not None else model_cfg_raw.get("sam2_checkpoint_path", "")
        ),
        seg_token=str(model_cfg_raw.get("seg_token", "[SEG]")),
        sam2_image_size=int(model_cfg_raw.get("sam2_image_size", 512)),
        vlm_image_edge=int(model_cfg_raw.get("vlm_image_edge", 512)),
        sam2_embed_dim=int(model_cfg_raw.get("sam2_embed_dim", 256)),
        high_res_channels=(int(high_res_raw[0]), int(high_res_raw[1])),
        adapter_base_channels=int(model_cfg_raw.get("adapter_base_channels", 64)),
        num_seg_prompt_tokens=int(model_cfg_raw.get("num_seg_prompt_tokens", 2)),
        mask_threshold=float(model_cfg_raw.get("mask_threshold", 0.5)),
        max_new_tokens=int(model_cfg_raw.get("max_new_tokens", 320)),
        max_seq_len=int(model_cfg_raw.get("max_seq_len", 2560)),
        lora_rank=int(model_cfg_raw.get("lora_rank", 16)),
        lora_alpha=int(model_cfg_raw.get("lora_alpha", 32)),
        lora_dropout=float(model_cfg_raw.get("lora_dropout", 0.05)),
        dice_loss_weight=float(model_cfg_raw.get("dice_loss_weight", 1.0)),
        bce_loss_weight=float(model_cfg_raw.get("bce_loss_weight", 2.0)),
        device=str(args.device if args.device is not None else model_cfg_raw.get("device", "cuda")),
        dtype=str(model_cfg_raw.get("dtype", "bfloat16")),
    )


def choose_stage2_prompt_mode(
    rng: random.Random,
    rag_prompt_mix: bool,
    has_retriever: bool,
) -> str:
    """在 Stage 2 按 35% 基础 / 35% 物理摘要 / 30% 双模态 RAG 混合提示词。"""
    if not rag_prompt_mix:
        return "phys_only"
    else:
        draw = rng.random()
        if draw < 0.35:
            return "base_only"
        elif draw < 0.70 or not has_retriever:
            return "phys_only"
        else:
            return "full_rag"


def run_eval_val_only(args: argparse.Namespace) -> dict[str, JsonValue]:
    """独立执行内部验证集复核（不触发训练，绝不触碰 formal_benchmark_v2 测试集）。"""
    cfg = load_yaml_config(resolve_repo_path(args.config))
    stage = int(args.stage if args.stage is not None else cfg["stage"])
    seed = int(cfg.get("seed", 20261209))
    seed_everything(seed)

    data_cfg_raw = cfg["data"]
    assert isinstance(data_cfg_raw, dict)
    model_config = build_model_config_from_args(cfg, args)
    output_dir = resolve_repo_path(args.output if args.output is not None else str(cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    _train_rows, val_positive_rows, supplement_val_rows = assemble_training_and_val_rows(
        data_cfg=data_cfg_raw,
        stage=stage,
        seed=seed,
        supplement_override=args.supplement_jsonl,
        allow_missing_supplement=bool(args.allow_missing_supplement),
    )

    ckpt_path = args.checkpoint
    if ckpt_path is None:
        best_candidate = output_dir / "best.pt"
        ckpt_path = best_candidate if best_candidate.exists() else (output_dir / "last.pt")
    else:
        ckpt_path = resolve_repo_path(ckpt_path)

    model = Qwen35Sam2LandslideModel(model_config)
    model.configure_training_stage(stage=stage, gradient_checkpointing=False)
    if ckpt_path.exists():
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        trainable_dict = state.get("trainable", state)
        if any("lora_" in key for key in trainable_dict.keys()):
            model.inject_language_lora()
        else:
            pass
        model.load_trainable_state_dict(trainable_dict)
        logger.info(f"独立验证已加载检查点: {ckpt_path}")
    else:
        raise FileNotFoundError(f"未找到待验证检查点: {ckpt_path}")

    target_device = torch.device(model_config.device)
    model.move_modules_to_device(target_device)
    use_phys_prompt = bool(data_cfg_raw.get("use_physical_summary_prompt", True))

    if stage == 1:
        val_summary = evaluate_stage1_validation(
            model=model,
            val_rows=val_positive_rows,
            use_phys_prompt=use_phys_prompt,
            val_limit=args.val_limit,
            device=target_device,
        )
    else:
        val_subset = build_stage2_internal_val_subset(
            val_positive_rows=val_positive_rows,
            supplement_val_rows=supplement_val_rows,
            multisource_pos_limit=int(data_cfg_raw.get("val_multisource_positive_count", 30)),
            optical_pos_limit=int(data_cfg_raw.get("val_optical_only_positive_count", 10)),
            val_limit=args.val_limit,
            seed=seed,
        )
        val_summary = evaluate_stage2_validation(
            model=model,
            val_subset=val_subset,
            use_phys_prompt=use_phys_prompt,
            output_preds_path=output_dir / "val_preds_eval_only.jsonl",
        )

    val_summary["checkpoint"] = str(ckpt_path)
    write_json(output_dir / "val_eval_latest.json", val_summary)
    return val_summary


def run_training(args: argparse.Namespace) -> dict[str, JsonValue]:
    """执行 Stage 1 或 Stage 2 单卡训练、逐轮验证选优与断点保存，返回结构化摘要。"""
    if bool(args.eval_val):
        return run_eval_val_only(args)
    else:
        pass

    cfg = load_yaml_config(resolve_repo_path(args.config))
    stage = int(args.stage if args.stage is not None else cfg["stage"])
    seed = int(cfg.get("seed", 20261209))
    seed_everything(seed)

    data_cfg_raw = cfg["data"]
    assert isinstance(data_cfg_raw, dict)
    train_cfg_raw = cfg["training"]
    assert isinstance(train_cfg_raw, dict)

    model_config = build_model_config_from_args(cfg, args)
    output_dir = resolve_repo_path(args.output if args.output is not None else str(cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, val_positive_rows, supplement_val_rows = assemble_training_and_val_rows(
        data_cfg=data_cfg_raw,
        stage=stage,
        seed=seed,
        supplement_override=args.supplement_jsonl,
        allow_missing_supplement=bool(args.allow_missing_supplement),
    )
    rag_prompt_mix = bool(data_cfg_raw.get("rag_prompt_mix", False)) and stage == 2
    rag_retriever = build_rag_prompt_retriever(data_cfg_raw) if rag_prompt_mix else None

    model = Qwen35Sam2LandslideModel(model_config)
    model.configure_training_stage(
        stage=stage,
        gradient_checkpointing=bool(train_cfg_raw.get("gradient_checkpointing", True)),
    )

    stage1_ckpt_arg = args.stage1_checkpoint if args.stage1_checkpoint is not None else cfg.get("stage1_checkpoint")
    if stage == 2 and args.resume is None and stage1_ckpt_arg is not None:
        stage1_path = resolve_repo_path(str(stage1_ckpt_arg))
        if not stage1_path.exists() and stage1_path.name == "best.pt":
            fallback_last = stage1_path.with_name("last.pt")
            if fallback_last.exists():
                stage1_path = fallback_last
            else:
                pass
        else:
            pass
        if stage1_path.exists():
            state = torch.load(str(stage1_path), map_location="cpu", weights_only=False)
            trainable_dict = state.get("trainable", state)
            missing_trainable, unexpected = model.load_trainable_state_dict(trainable_dict)
            logger.info(
                f"已加载 Stage 1 权重 {stage1_path}: missing_trainable={len(missing_trainable)}, unexpected={len(unexpected)}"
            )
        elif args.allow_missing_supplement:
            logger.warning(f"未找到 Stage 1 权重 {stage1_path}，继续冒烟运行")
        else:
            raise FileNotFoundError(f"Stage 2 训练缺少 Stage 1 检查点: {stage1_path}")
    else:
        pass

    target_device = torch.device(model_config.device)
    model.move_modules_to_device(target_device)
    model.train()

    optimizer = build_optimizer(
        model=model,
        adapter_lr=float(train_cfg_raw.get("adapter_learning_rate", 1e-4)),
        decoder_lr=float(train_cfg_raw.get("decoder_learning_rate", 5e-5)),
        lora_lr=float(train_cfg_raw.get("lora_learning_rate", 1e-4)),
        weight_decay=float(train_cfg_raw.get("weight_decay", 0.01)),
    )

    epochs = int(args.epochs if args.epochs is not None else train_cfg_raw.get("epochs", 1))
    grad_accum = int(
        args.grad_accum if args.grad_accum is not None else train_cfg_raw.get("gradient_accumulation_steps", 8)
    )
    max_grad_norm = float(train_cfg_raw.get("max_grad_norm", 1.0))
    lm_loss_weight = float(train_cfg_raw.get("lm_loss_weight", 0.0 if stage == 1 else 1.0))
    mask_loss_weight = float(train_cfg_raw.get("mask_loss_weight", 1.0))
    use_phys_prompt = bool(data_cfg_raw.get("use_physical_summary_prompt", True))
    max_steps = int(args.max_steps) if args.max_steps is not None else None
    save_every_steps = int(
        args.save_every_steps if args.save_every_steps is not None else train_cfg_raw.get("save_every_steps", 200)
    )
    warmup_ratio = float(train_cfg_raw.get("warmup_ratio", 0.03))
    estimated_steps_per_epoch = max(1, math.ceil(len(rows) / float(grad_accum)))
    total_planned_steps = (
        max_steps if max_steps is not None else max(1, estimated_steps_per_epoch * epochs)
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer=optimizer,
        total_optimizer_steps=total_planned_steps,
        warmup_ratio=warmup_ratio,
        min_lr_ratio=0.1,
    )

    start_epoch = 0
    optimizer_step = 0
    best_score = -1.0
    if args.resume is not None:
        resume_path = resolve_repo_path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"断点续训检查点不存在: {resume_path}")
        else:
            pass
        resume_state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(resume_state.get("trainable", resume_state))
        if resume_state.get("optimizer") is not None:
            optimizer.load_state_dict(resume_state["optimizer"])
        else:
            pass
        if resume_state.get("scheduler") is not None:
            scheduler.load_state_dict(resume_state["scheduler"])
        else:
            pass
        saved_epoch = int(resume_state.get("epoch", 0))
        epoch_completed = bool(resume_state.get("epoch_completed", False))
        start_epoch = saved_epoch + 1 if epoch_completed else saved_epoch
        optimizer_step = int(resume_state.get("step", 0))
        best_score = float(resume_state.get("best_score", -1.0))
        logger.info(
            f"已从断点恢复 {resume_path}: start_epoch={start_epoch}, "
            f"optimizer_step={optimizer_step}, best_score={best_score:.4f}"
        )
    else:
        pass

    use_autocast = target_device.type == "cuda"
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
    else:
        pass

    micro_step = 0
    step_losses: list[float] = []
    grad_norms: list[float] = []
    peak_vram_gb = 0.0
    train_log_path = output_dir / "train.jsonl"
    start_time = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    last_val_summary: dict[str, JsonValue] = {}
    prompt_rng = random.Random(seed + 1337)
    last_completed_epoch = start_epoch - 1

    stop_early = False
    for epoch in range(start_epoch, epochs):
        if stop_early:
            break
        else:
            pass
        ordered_rows = list(rows)
        if args.repeat_first_sample:
            ordered_rows = [ordered_rows[0]] * max(grad_accum * (max_steps or 2), 2)
        else:
            random.Random(seed + epoch).shuffle(ordered_rows)

        pending_micro_steps = 0
        for row_idx, row in enumerate(ordered_rows):
            sample_arrays = load_training_sample_arrays(row)
            prompt_mode = choose_stage2_prompt_mode(
                rng=prompt_rng,
                rag_prompt_mix=rag_prompt_mix,
                has_retriever=rag_retriever is not None,
            )
            prompt_text, target_text, has_target_mask = build_structured_training_pair(
                row=row,
                seg_token=model_config.seg_token,
                use_physical_summary_prompt=use_phys_prompt,
                sample_arrays=sample_arrays,
                retriever=rag_retriever,
                prompt_mode=prompt_mode,
            )
            if stage == 1 and not has_target_mask:
                continue
            else:
                pass

            vlm_inputs, labels = prepare_vlm_training_tensors(
                model=model,
                rgb_array=sample_arrays.rgb_array,
                prompt_text=prompt_text,
                target_text=target_text,
                device=target_device,
            )
            rgb_sam2_tensor = rgb_array_to_sam2_tensor(
                rgb_array=sample_arrays.rgb_array,
                target_size=model_config.sam2_image_size,
                device=target_device,
                dtype=torch.float32,
            )
            if sample_arrays.dem_array is not None or sample_arrays.insar_array is not None:
                physical_batch: PhysicalTensorBatch | None = build_physical_feature_tensor(
                    target_height=model_config.sam2_image_size,
                    target_width=model_config.sam2_image_size,
                    dem_elevation_meters=sample_arrays.dem_array,
                    insar_encoded_values=sample_arrays.insar_array,
                    dem_valid=sample_arrays.dem_valid,
                    insar_valid=sample_arrays.insar_valid,
                    pixel_resolution_meters=sample_arrays.pixel_resolution_meters,
                    device=target_device,
                    dtype=torch.float32,
                )
            else:
                physical_batch = None

            if has_target_mask:
                mask_target, mask_valid = prepare_mask_target_tensors(
                    mask_array=sample_arrays.mask_array,
                    valid_array=sample_arrays.valid_array,
                    target_size=model_config.sam2_image_size,
                    device=target_device,
                )
            else:
                mask_target = None
                mask_valid = None

            with torch.autocast(device_type=target_device.type, dtype=model.compute_dtype, enabled=use_autocast):
                out = model.forward_train(
                    vlm_inputs=vlm_inputs,
                    labels=labels,
                    rgb_sam2_tensor=rgb_sam2_tensor,
                    physical_batch=physical_batch,
                    mask_target=mask_target,
                    mask_valid=mask_valid,
                    stage=stage,
                    lm_loss_weight=lm_loss_weight,
                    mask_loss_weight=mask_loss_weight,
                )

            if not bool(torch.isfinite(out.total_loss).item()):
                raise RuntimeError(f"检测到非有限损失值: sample_id={row.get('id')}, loss={out.total_loss}")
            else:
                pass

            is_last_row_in_epoch = row_idx == len(ordered_rows) - 1
            remaining_in_group = min(grad_accum, len(ordered_rows) - (row_idx // grad_accum) * grad_accum)
            denom = float(max(1, remaining_in_group))
            (out.total_loss / denom).backward()
            micro_step += 1
            pending_micro_steps += 1

            grad_norm_val: float | None = None
            should_step = pending_micro_steps >= grad_accum or is_last_row_in_epoch
            if should_step:
                norm_tensor = torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    max_grad_norm,
                    error_if_nonfinite=True,
                )
                grad_norm_val = float(norm_tensor.item())
                grad_norms.append(grad_norm_val)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                pending_micro_steps = 0
                if save_every_steps > 0 and optimizer_step % save_every_steps == 0:
                    save_stage_checkpoint(
                        destination=output_dir / "last.pt",
                        model=model,
                        stage=stage,
                        epoch=epoch,
                        step=optimizer_step,
                        metrics={"periodic_save_step": optimizer_step},
                        optimizer=optimizer,
                        scheduler=scheduler,
                        best_score=best_score,
                        epoch_completed=False,
                    )
                else:
                    pass
            else:
                pass

            if target_device.type == "cuda":
                current_peak_gb = float(torch.cuda.max_memory_allocated(target_device) / (1024**3))
                peak_vram_gb = max(peak_vram_gb, current_peak_gb)
            else:
                current_peak_gb = 0.0

            loss_val = float(out.total_loss.detach().item())
            step_losses.append(loss_val)
            current_lr = float(optimizer.param_groups[0]["lr"])
            log_record: dict[str, JsonValue] = {
                "stage": stage,
                "epoch": epoch,
                "micro_step": micro_step,
                "optimizer_step": optimizer_step,
                "sample_id": str(row.get("id", "")),
                "prompt_mode": prompt_mode,
                "has_dem": sample_arrays.dem_array is not None,
                "has_insar": sample_arrays.insar_array is not None,
                "seg_token_count": out.seg_token_count,
                "lr": round(current_lr, 8),
                "loss": round(loss_val, 6),
                "lm_loss": round(float(out.lm_loss.detach().item()), 6) if out.lm_loss is not None else None,
                "mask_loss": round(float(out.mask_loss.detach().item()), 6) if out.mask_loss is not None else None,
                "grad_norm": round(grad_norm_val, 6) if grad_norm_val is not None else None,
                "peak_vram_gb": round(current_peak_gb, 3),
                "seconds": round(time.monotonic() - start_time, 3),
            }
            with train_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(log_record, ensure_ascii=False) + "\n")
            print(json.dumps(log_record, ensure_ascii=False), flush=True)

            if max_steps is not None and optimizer_step >= max_steps:
                stop_early = True
                break
            else:
                pass

        epoch_done = not stop_early
        if epoch_done:
            last_completed_epoch = epoch
        else:
            pass

        if not bool(args.skip_val):
            if stage == 1:
                last_val_summary = evaluate_stage1_validation(
                    model=model,
                    val_rows=val_positive_rows,
                    use_phys_prompt=use_phys_prompt,
                    val_limit=args.val_limit,
                    device=target_device,
                )
            else:
                val_subset = build_stage2_internal_val_subset(
                    val_positive_rows=val_positive_rows,
                    supplement_val_rows=supplement_val_rows,
                    multisource_pos_limit=int(data_cfg_raw.get("val_multisource_positive_count", 30)),
                    optical_pos_limit=int(data_cfg_raw.get("val_optical_only_positive_count", 10)),
                    val_limit=args.val_limit,
                    seed=seed,
                )
                last_val_summary = evaluate_stage2_validation(
                    model=model,
                    val_subset=val_subset,
                    use_phys_prompt=use_phys_prompt,
                    output_preds_path=output_dir / f"val_preds_epoch_{epoch}.jsonl",
                )
            write_json(output_dir / f"val_eval_epoch_{epoch}.json", last_val_summary)
            write_json(output_dir / "val_eval_latest.json", last_val_summary)
            val_score = float(last_val_summary.get("selection_score", 0.0) or 0.0)
            improved = val_score > best_score
            if improved:
                best_score = val_score
            else:
                pass
        else:
            improved = best_score < 0.0

        epoch_ckpt_path = output_dir / f"epoch-{epoch}.pt"
        save_stage_checkpoint(
            destination=output_dir / "last.pt",
            model=model,
            stage=stage,
            epoch=epoch,
            step=optimizer_step,
            metrics={"epoch": epoch, "validation": last_val_summary},
            optimizer=optimizer,
            scheduler=scheduler,
            best_score=best_score,
            epoch_completed=epoch_done,
        )
        if epoch_done:
            shutil.copy2(output_dir / "last.pt", epoch_ckpt_path)
        else:
            pass
        if improved or not (output_dir / "best.pt").exists():
            shutil.copy2(output_dir / "last.pt", output_dir / "best.pt")
        else:
            pass

    param_summary = model.parameter_summary()
    summary: dict[str, JsonValue] = {
        "stage": stage,
        "llm_backend": model_config.llm_backend,
        "sam2_backend": model_config.sam2_backend,
        "qwen_model_path": model_config.qwen_model_path,
        "train_rows_per_epoch": len(rows),
        "micro_steps": micro_step,
        "optimizer_steps": optimizer_step,
        "last_completed_epoch": last_completed_epoch,
        "first_loss": round(step_losses[0], 6) if step_losses else None,
        "last_loss": round(step_losses[-1], 6) if step_losses else None,
        "loss_decreased": bool(len(step_losses) >= 2 and step_losses[-1] < step_losses[0]),
        "all_grad_norms_finite": all(np.isfinite(val) for val in grad_norms),
        "max_grad_norm_observed": round(max(grad_norms), 6) if grad_norms else None,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "best_score": round(best_score, 4),
        "validation": last_val_summary,
        "elapsed_seconds": round(time.monotonic() - start_time, 3),
        "parameter_summary": {key: int(val) for key, val in param_summary.items()},
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3.5-4B + SAM-2 + 物理适配器 24 GB 单卡两阶段训练与验证")
    parser.add_argument("--config", type=Path, required=True, help="YAML 配置文件路径")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=None, help="覆盖配置中的训练阶段")
    parser.add_argument("--output", type=Path, default=None, help="覆盖输出目录")
    parser.add_argument("--qwen-model", type=str, default=None, help="覆盖 Qwen3.5-4B 权重目录")
    parser.add_argument("--llm-backend", type=str, choices=("qwen3_5", "light_proxy"), default=None)
    parser.add_argument("--sam2-backend", type=str, choices=("official", "light_proxy"), default=None)
    parser.add_argument("--sam2-checkpoint", type=str, default=None, help="覆盖 SAM-2 权重路径")
    parser.add_argument("--stage1-checkpoint", type=Path, default=None, help="Stage 2 继承的 Stage 1 权重路径")
    parser.add_argument("--resume", type=Path, default=None, help="从已有 last.pt 断点续训")
    parser.add_argument("--checkpoint", type=Path, default=None, help="独立验证模式 --eval-val 指定的权重路径")
    parser.add_argument("--supplement-jsonl", type=Path, default=None, help="覆盖子窗口 A 负样本/拒答补充集")
    parser.add_argument("--allow-missing-supplement", action="store_true", help="仅冒烟用：允许补充集或 Stage 1 权重缺失")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--grad-accum", type=int, default=None, help="覆盖梯度累积步数")
    parser.add_argument("--save-every-steps", type=int, default=None, help="每隔多少优化步保存一次 last.pt")
    parser.add_argument("--max-steps", type=int, default=None, help="最多执行多少个优化器步（冒烟测试用）")
    parser.add_argument("--val-limit", type=int, default=None, help="限制内部验证集样本数（冒烟测试用）")
    parser.add_argument("--skip-val", action="store_true", help="跳过轮末验证评估")
    parser.add_argument("--eval-val", action="store_true", help="仅运行无泄漏内部验证复核，不训练")
    parser.add_argument("--repeat-first-sample", action="store_true", help="仅冒烟用：复用首条多源样本验证单批过拟合降损")
    parser.add_argument("--device", type=str, default=None, help="覆盖计算设备（cuda 或 cpu）")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    summary = run_training(args)
    print(f"运行完成摘要: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
