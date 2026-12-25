"""24 GB 单卡两阶段训练与无泄漏内部验证管线：Stage 1 光学对齐 + Stage 2 可选多源与拒答微调。"""

from __future__ import annotations

import argparse
from collections import Counter
from affine import Affine
from ..rag.isolation import ExclusionIndex, SOURCES, benchmark_rows, demo_records, eligible_rows, reserved, source_name
from ..rag.observations import Layer, Observation, observe, read_layer, fingerprint, SEGMENT, QUESTION, file_sha
from ..model.qwen35_sam2_interpreter import PHYSICAL_VERSION, evidence_prompt, condition_mask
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
    pixel_resolution_meters: tuple[float, float] | None
    observation: Observation | None = None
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


def estimate_pixel_resolution_meters(geotransform,crs=None):
    """没有坐标系时绝不猜测像元间距。"""
    if not geotransform or not crs:
        return None
    from ..rag.observations import metric_basis
    grid = Layer(values=np.zeros((1,1)),valid_mask=np.ones((1,1),bool),transform=Affine(*geotransform[:6]),crs=crs)
    basis = metric_basis(grid)
    return tuple(np.linalg.norm(basis,axis=0)) if basis is not None else None


def collect_forbidden_test_identities(
    benchmark_paths: list[str],
) -> tuple[set[str], set[str]]:
    """收集现有评测基准的样本 ID 与图像 SHA256，防止训练阶段发生任何数据泄漏。"""
    rows = benchmark_rows([resolve_repo_path(p) for p in benchmark_paths])
    ids = {row[key] for row in rows for key in ("id","source_sample_id")}
    hashes = {row[key] for row in rows for key in ("image_sha256","optical_sha256")}
    return ids, hashes


def validate_training_rows_isolation(
    rows: list[dict[str, object]],
    benchmark_paths: list[str],
) -> None:
    """强校验地理与划分隔离红线：训练清单只允许 split=='train' 且严禁命中评测集。"""
    forbidden_ids, forbidden_hashes = collect_forbidden_test_identities(benchmark_paths) if benchmark_paths else (set(),set())
    for row in rows:
        sample_id = str(row.get("id", "<unknown>"))
        split_name = str(row.get("split", "")).strip().lower()
        if split_name != "train" or reserved(row):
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
    if any(int(n)<0 for n in (max_samples_per_source or {}).values() if n is not None):
        raise ValueError("来源名额不能为负")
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
            if limit_val is not None and len(items) > int(limit_val):
                rng.shuffle(items)
                items = items[: int(limit_val)]
            else:
                pass
            selected.extend(items)
        return selected


def allowed_for_row(row,seed,epoch,probability=.5):
    """先决定可读图层，随机流按原图及轮次独立，可从断点复算。"""
    if not 0 <= probability <= 1:
        raise ValueError("丢弃概率须在 0 到 1 之间")
    if row.get("_stage")==1:
        return ()
    rng = random.Random(fingerprint([seed,epoch,row["id"]]))
    return tuple(name for name in ("DEM","InSAR","IR","RGB_pre") if rng.random()>=probability)


def load_training_sample_arrays(row: dict, *, allowed=None) -> SampleArrays:
    images = row.get("images")
    if not images:
        raise ValueError("缺少光学影像")
    rgb = load_rgb_array(resolve_repo_path(images[-1]))
    valid = np.ones(rgb.shape[:2],bool)
    mask = np.zeros_like(valid)
    for key,array in (("valid",valid),("mask",mask)):
        if row.get(key):
            with Image.open(resolve_repo_path(row[key])) as image:
                array[:] = np.asarray(image)>0
    record = row.get("source_record") or {}
    gt = record.get("geotransform")
    grid = dict(transform=Affine(*gt[:6]) if gt else None,crs=record.get("crs_wkt"))
    layers = {"RGB":Layer(values=rgb,valid_mask=valid,**grid)}
    names = set(("DEM","InSAR","IR","RGB_pre") if allowed is None else allowed)
    if row.get("_stage")==1:
        names.clear()
    h5 = row.get("raw_h5") or (row.get("raw_files") or {}).get("image_hdf5")
    if h5 and names.intersection(("DEM","InSAR")):
        with h5py.File(resolve_repo_path(h5),"r") as handle:
            cube = handle["image"]
            if cube.ndim==3 and cube.shape[0]==5:
                for i,name in ((3,"DEM"),(4,"InSAR")):
                    if name not in names or ("channel_valid" in handle and not handle["channel_valid"][i]):
                        continue
                    values = cube[i].astype("f")
                    good = handle["pixel_valid"][i].astype(bool) if "pixel_valid" in handle else np.isfinite(values)
                    layers[name] = Layer(values=values,valid_mask=good,**grid)
    for name in names:
        field = name.lower()+"_tif"
        if row.get(field) and name not in layers:
            layers[name] = read_layer(resolve_repo_path(row[field]))
    state = observe(layers)
    dem,insar = state.layers.get("DEM"),state.layers.get("InSAR")
    return SampleArrays(rgb_array=rgb,mask_array=mask,valid_array=valid,observation=state,
        dem_array=dem.values if dem else None,dem_valid=dem.valid_mask if dem else None,
        insar_array=insar.values if insar else None,insar_valid=insar.valid_mask if insar else None,
        pixel_resolution_meters=None,geotransform=gt)


def compute_sample_physical_summary(row: dict,sample_arrays: SampleArrays | None):
    """不使用记录中的答案、统计或历史摘要。"""
    if sample_arrays is None or sample_arrays.observation is None:
        return {},""
    state = sample_arrays.observation
    return state.stats,state.summary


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
    if sample_arrays is not None and sample_arrays.observation is not None:
        state = sample_arrays.observation
        question = str(row.get("question") or SEGMENT)
        prompt,meta = evidence_prompt(state,question,
            retriever if row.get("_stage")==2 and "rag" in prompt_mode else None,
            {"query_id":row.get("id"),"query_source_id":row.get("source_sample_id"),
             "query_footprint":row.get("footprint"),"query_dhash":row.get("dhash"),
             "query_optical_sha256":row.get("optical_sha256")})
        if row.get("should_abstain") or state.stats["optical_occluded"]:
            return prompt,"[判断状态] 光学有效证据不足，无法判断。\n[定位区域] 无",False
        if row.get("is_negative"):
            return prompt,"[判断状态] 未检测到滑坡。\n[定位区域] 无",False
        if row.get("task")=="T3":
            selected,reason = condition_mask(sample_arrays.mask_array,state,question)
            if reason or state.issues(question):
                return prompt,"",False
            sample_arrays.mask_array = selected
            if not selected.any():
                return prompt,"[判断状态] 无符合条件的目标。\n[定位区域] 无",False
        if not (sample_arrays.mask_array & sample_arrays.valid_array).any():
            return prompt,"",False
        text = str(row.get("answer_optical") or "")
        if re.search(r"坡度|速率|InSAR|DEM|形变|高程|活动性|案例|规则",text,re.I) or row.get("task")=="T3":
            text = ""
        cleaned = re.sub(r"<bbox>.*?</bbox>|<\|mask\|>|\[SEG\]","",text,flags=re.S).strip()
        y,x = np.where(sample_arrays.mask_array & sample_arrays.valid_array)
        h,w = sample_arrays.valid_array.shape
        box = [round(1000*u/n) for u,n in ((x.min(),w),(y.min(),h),(x.max()+1,w),(y.max()+1,h))]
        evidence = state.summary if use_physical_summary_prompt and len(state.layers)>1 else "光学可见形态"
        target = (f"[形态部位] {cleaned or '目标位于所标区域'}\n[周边环境] 未单独标注\n"
                  f"[证据依据] {evidence}\n[判断状态] 检测到滑坡\n[定位区域] <bbox>{box}</bbox>{seg_token}")
        return prompt,target,True
    # 历史纯文本接口只保留原有监督格式，不向新版批次传递。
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
        "physical_version":PHYSICAL_VERSION,
        "cursor":getattr(model,"next_row",0),
        "cpu_rng":torch.get_rng_state(),
        "cuda_rng":torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "data_sha":getattr(model,"data_sha",None),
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
    return torch.optim.AdamW(param_groups,foreach=False)  # type: ignore[arg-type]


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
    paths = [resolve_repo_path(p) for p in data_cfg.get("forbidden_benchmark_paths",[])]
    blocked = benchmark_rows(paths)
    snapshots = list((ROOT/"outputs/anymod_demo").glob("*/snapshot.json"))
    if data_cfg.get("demo_snapshot"):
        snapshots.append(resolve_repo_path(data_cfg["demo_snapshot"]))
    for snapshot in snapshots:
        blocked.extend(demo_records(snapshot))
    audit = {}
    def screen(label,rows,split,excluded,parents=None):
        stats = Counter()
        selected = eligible_rows(rows,stage,split,ExclusionIndex(excluded),stats,parents)
        audit[label] = dict(stats)
        return selected
    val_path = data_cfg.get("val_jsonl")
    val = screen("validation",jsonlines(resolve_repo_path(val_path)) if val_path else [],"val",blocked)
    main = screen("main",jsonlines(train_path),"train",blocked+val)
    supplement,holdout = [],[]
    supplement_path = supplement_override or data_cfg.get("supplement_jsonl")
    if stage==2 and supplement_path:
        path = resolve_repo_path(supplement_path)
        if path.exists() or not allow_missing_supplement:
            parents = {row["id"]:row for row in main}
            candidates = screen("supplement",jsonlines(path),"train",blocked+val,parents)
            supplement,holdout = split_supplement_train_val(candidates,int(data_cfg.get("supplement_val_count",30)),seed)
    main = screen("before_sampling",main,"train",holdout)
    quotas = {}
    for name,n in (data_cfg.get("max_samples_per_source") or {}).items():
        source = source_name({"source":name})
        if n is not None:
            if int(n)<0:
                raise ValueError("来源名额不能为负")
            quotas[source] = int(n)
    selected = select_balanced_positive_rows(main,quotas,seed)
    supplement = screen("supplement_final",supplement,"train",holdout,{r["id"]:r for r in selected})
    merged = selected + supplement*max(1,int(data_cfg.get("supplement_repeat_factor",1)))
    checked = screen("merged",merged,"train",blocked+val+holdout)
    if len(checked)!=len(merged):
        raise ValueError("合并后检测到禁入样本")
    for row in checked+val+holdout:
        row["_stage"] = stage
    audit.update(training=len(checked), validation_total=len(val), supplement_train=len(supplement),
                 supplement_held_out=len(holdout), snapshots=len(snapshots),
                 by_source=dict(Counter(r["source"] for r in checked)))
    data_cfg["_isolation"] = audit
    logger.info("来源隔离 %s",audit)
    return checked,val,holdout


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
    mm_val = [row for row in val_rows if source_name(row) in SOURCES[1]]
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
            if len(sample_arrays.observation.layers)>1:
                physical_batch: PhysicalTensorBatch | None = build_physical_feature_tensor(
                    target_height=model.config.sam2_image_size,
                    target_width=model.config.sam2_image_size,
                    observation=sample_arrays.observation,
                    scale_mm_year=model.config.scale_mm_year, maximum_mm_year=model.config.maximum_mm_year,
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
        pred = interpreter.predict(rgb=sample_arrays.rgb_array,observation=sample_arrays.observation,prompt=SEGMENT)
        parsed = parse_structured_answer(
            pred.raw_answer,
            mask_count=pred.mask_count,
            predicted_pixels=int(pred.mask.sum()),
        )
        format_compliant = bool(parsed["format_compliant"])
        format_compliant_flags.append(format_compliant)

        should_abstain = bool(row.get("should_abstain", False))
        is_negative = bool(row.get("is_negative", False))
        predicted_abstain = bool(parsed["predicted_abstain"] or "RGB" in pred.extra["issues"])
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
        scale_mm_year=float(model_cfg_raw.get("scale_mm_year",10)),
        maximum_mm_year=float(model_cfg_raw.get("maximum_mm_year",200)),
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
        if state.get("physical_version")!=PHYSICAL_VERSION or any(model.load_trainable_state_dict(trainable_dict)):
            raise ValueError("内部选优仅接受当前架构完整的阶段权重")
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


def protect_gpu():
    import subprocess
    if not torch.cuda.is_available():
        raise RuntimeError("单卡不可用")
    free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                     text=True).splitlines()[0])
    if free<12288:
        raise RuntimeError("显存不足，保留其他任务的余量")
    torch.cuda.set_per_process_memory_fraction(.47)
    print(torch.cuda.get_device_name(),free,"MiB free",flush=True)


def dpo_loss(policy, reference, beta=.1):
    """输入最后一维依次存放偏好回答和反例的回答段对数概率和。"""
    if beta<=0:
        raise ValueError("beta 必须为正")
    delta=policy-reference.detach()
    return -F.logsigmoid(beta*(delta[...,0]-delta[...,1])).mean()


def response_log_probability(model,rgb,question,response,device):
    inputs,labels=prepare_vlm_training_tensors(model,rgb,question,response,device)
    if model.config.llm_backend=="qwen3_5":
        labels[:,-1]=-100  # 末尾的对话终止符不属于回复内容
    count=(labels[:,1:]!=-100).sum()
    if count==0:
        raise ValueError("缺少回复 token")
    rgb_tensor=rgb_array_to_sam2_tensor(rgb,model.config.sam2_image_size,device,torch.float32)
    hidden=model.extract_vlm_hidden_states(inputs,rgb_tensor)
    return -model.compute_sparse_lm_loss(hidden,labels)*count


def inspect_gradients(model):
    """逐组保留一个非零梯度处的参数，冻结检查覆盖全部参数的修改计数。"""
    samples={}
    for name,param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise ValueError("冻结参数出现梯度")
            continue
        group="LoRA" if "lora_" in name else name.split(".")[0]
        if param.grad is not None and group not in samples:
            offset=param.grad.detach().abs().argmax()
            if param.grad.flatten()[offset]!=0:
                samples[group]=(name,int(offset),float(param.detach().flatten()[offset]))
    return samples


def check_updates(model,probes,versions):
    params=dict(model.named_parameters())
    changed=[group for group,(k,i,v) in probes.items() if float(params[k].detach().flatten()[i])!=v]
    if not changed or any(params[k]._version!=v for k,v in versions.items()):
        raise RuntimeError("应更新的参数未变或冻结项被修改")
    return dict(nonzero=list(probes),changed=changed,frozen_checked=len(versions))


def reload_step(path,model,optimizer,scheduler=None):
    data=torch.load(path,map_location="cpu",weights_only=False)
    if data["physical_version"]!=PHYSICAL_VERSION:
        raise ValueError("版本不一致")
    if any(not torch.equal(v,data["trainable"][k]) for k,v in model.trainable_state_dict().items()):
        raise RuntimeError("保存前后参数不一致")
    if any(model.load_trainable_state_dict(data["trainable"])):
        raise ValueError("参数不完整")
    optimizer.load_state_dict(data["optimizer"])
    if scheduler:
        scheduler.load_state_dict(data["scheduler"])
    torch.set_rng_state(data["cpu_rng"])
    if data["cuda_rng"] is not None:
        torch.cuda.set_rng_state(data["cuda_rng"])
    if not all(torch.equal(v,data["trainable"][k]) for k,v in model.trainable_state_dict().items()):
        raise ValueError("重载后不一致")
    return data["step"]


def run_preferences(args):
    """显式启用的两步 LoRA 偏好检查。先固定每一对的参考概率，再更新策略。"""
    from ..rag.isolation import preference_pairs
    if not args.output or not args.checkpoint:
        raise ValueError("需指定独立 --output 和第二阶段 --checkpoint")
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    cfg=load_yaml_config(args.config)
    data=cfg["data"]
    seed=cfg["seed"]
    seed_everything(seed)
    rows,val,held=assemble_training_and_val_rows(data,2,seed,None,False)
    blocked=ExclusionIndex(val+held+benchmark_rows(data["forbidden_benchmark_paths"]))
    pairs=preference_pairs(rows,blocked)
    if len(pairs)!=3:
        raise ValueError("独立且可追溯的训练样本不足")
    if args.pairs:
        incoming=jsonlines(args.pairs)
        if incoming!=pairs:
            raise ValueError("偏好数据与本轮训练清单、问题或来源不一致")
    path=output/"dpo_pairs.jsonl"
    path.write_text("".join(json.dumps(pair,ensure_ascii=False)+"\n" for pair in pairs))
    if args.prepare_pairs:
        return {"pairs":len(pairs),"output":str(path)}
    protect_gpu()
    device=torch.device("cuda")
    config=build_model_config_from_args(cfg,args)
    config.vlm_image_edge=192
    model=Qwen35Sam2LandslideModel(config)
    model.configure_training_stage(2,gradient_checkpointing=True)
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if saved.get("stage")!=2 or saved.get("physical_version")!=PHYSICAL_VERSION:
        raise ValueError("只接受兼容的第二阶段权重")
    if any(model.load_trainable_state_dict(saved["trainable"])):
        raise ValueError("第二阶段权重不完整")
    model.move_modules_to_device(device)
    model.eval()
    # 开启语言层重计算，冻结随机失活，使参考与策略使用相同的确定性前向。
    model.vlm.train()
    for module in model.vlm.modules():
        if isinstance(module,torch.nn.Dropout):
            module.eval()
    for name,param in model.named_parameters():
        param.requires_grad_("lora_" in name)
    policy=[p for p in model.parameters() if p.requires_grad]
    if not policy:
        raise ValueError("缺少语言 LoRA")
    optimizer=torch.optim.AdamW(policy,lr=1e-6,weight_decay=0.,foreach=False)
    sources={r["id"]:r for r in rows}
    rgb=[load_training_sample_arrays(sources[p["source_sample_id"]],allowed=()).rgb_array for p in pairs]
    def scores(i):
        with torch.autocast("cuda",dtype=model.compute_dtype):
            return torch.stack([response_log_probability(model,rgb[i],pairs[i]["question"],pairs[i][k],device)
                                for k in ("chosen","rejected")])
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        reference=[scores(i).detach().clone() for i in range(len(pairs))]
    results=[]
    for i in range(2):
        versions={k:p._version for k,p in model.named_parameters() if not p.requires_grad}
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits=scores(i)
        logits.requires_grad_()
        loss=dpo_loss(logits,reference[i])
        if not torch.isfinite(loss) or (i==0 and abs(float(loss.detach())-math.log(2))>1e-5):
            raise RuntimeError("参考策略或损失异常")
        # 链式求导，逐个回答重放并立即反传，最多只保留一条计算图。
        coefficients=torch.autograd.grad(loss,logits)[0]
        for j,key in enumerate(("chosen","rejected")):
            with torch.autocast("cuda",dtype=model.compute_dtype):
                value=response_log_probability(model,rgb[i],pairs[i]["question"],pairs[i][key],device)
            if not torch.allclose(value.detach(),logits[j].detach(),atol=1e-5,rtol=1e-5):
                raise RuntimeError("策略重放不一致")
            (coefficients[j]*value).backward()
        torch.nn.utils.clip_grad_norm_(policy,1.,error_if_nonfinite=True)
        probes=inspect_gradients(model)
        optimizer.step()
        record=check_updates(model,probes,versions)
        record.update(loss=loss.item(),reference=reference[i].tolist(),policy=logits.detach().tolist())
        optimizer.zero_grad(set_to_none=True)
        target=output/"lora.pt"
        save_stage_checkpoint(target,model,2,0,i+1,{"base_sha":file_sha(args.checkpoint),"kind":"LoRA-DPO"},optimizer)
        record["reload_step"]=reload_step(target,model,optimizer)
        results.append(record)
        print(record,flush=True)
    summary=dict(stage="2b",device=torch.cuda.get_device_name(),steps=results,base=str(args.checkpoint),
                 formal_metrics_eligible=False,reference="frozen_before_step_1",vlm_image_edge=config.vlm_image_edge,
                 allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    write_json(output/"summary.json",summary)
    return summary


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
    if args.verify_steps:
        if not args.output or args.resume or args.repeat_first_sample:
            raise ValueError("两步核查只写新目录且不允许重复首图")
        protect_gpu()
        args.grad_accum,args.max_steps,args.skip_val,args.save_every_steps=1,2,True,1
        model_config.vlm_image_edge=256
    output_dir.mkdir(parents=True,exist_ok=not args.verify_steps)
    rows, val_positive_rows, supplement_val_rows = assemble_training_and_val_rows(
        data_cfg=data_cfg_raw,
        stage=stage,
        seed=seed,
        supplement_override=args.supplement_jsonl,
        allow_missing_supplement=bool(args.allow_missing_supplement),
    )
    write_json(output_dir/"isolation.json",data_cfg_raw["_isolation"])
    if not rows:
        raise ValueError("无合格训练样本")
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
            if state.get("physical_version")!=PHYSICAL_VERSION or state.get("stage")!=1:
                raise ValueError("要求新版本第一阶段检查点")
            trainable_dict = state["trainable"]
            missing_trainable, unexpected = model.load_trainable_state_dict(trainable_dict)
            if unexpected or any(k.startswith(("seg_projector.","sam2_module.")) for k in missing_trainable):
                raise ValueError("投影或解码器权重不完整")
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
    resume_cursor = 0
    model.data_sha = fingerprint([rows,seed,stage,grad_accum,data_cfg_raw.get("drop_probability",.5)])
    if args.resume is not None:
        resume_path = resolve_repo_path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"断点续训检查点不存在: {resume_path}")
        else:
            pass
        resume_state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if (resume_state.get("physical_version")!=PHYSICAL_VERSION or resume_state.get("stage")!=stage
                or model.data_sha!=resume_state.get("data_sha")):
            raise ValueError("训练数据、阶段或权重格式发生变化")
        if any(model.load_trainable_state_dict(resume_state["trainable"])):
            raise ValueError("断点参数不完整")
        torch.set_rng_state(resume_state["cpu_rng"])
        if resume_state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(resume_state["cuda_rng"])
        resume_cursor = 0 if resume_state["epoch_completed"] else resume_state["cursor"]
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

    verification=[]
    masked_targets=0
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

        if args.verify_steps and stage==2:
            candidates=[row for row in ordered_rows if not row.get("should_abstain") and row.get("positive_pixels")]
            ordered_rows=[next(row for row in candidates if
                               set(allowed_for_row(row,seed,epoch)) & {"DEM","InSAR"}==wanted)
                          for wanted in ({"DEM","InSAR"},set())]
        pending_micro_steps = 0
        for row_idx, row in enumerate(ordered_rows):
            if epoch==start_epoch and row_idx<resume_cursor:
                continue
            model.next_row = row_idx+1
            allowed = allowed_for_row(row,seed,epoch,float(data_cfg_raw.get("drop_probability",.5)))
            sample_arrays = load_training_sample_arrays(row,allowed=allowed)
            prompt_rng = random.Random(fingerprint([seed,epoch,row_idx,"prompt"]))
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
            if not target_text:
                logger.warning("无法按当前输入重建监督，屏蔽 %s",row["id"])
                masked_targets+=1
                continue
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
            if len(sample_arrays.observation.layers)>1:
                physical_batch: PhysicalTensorBatch | None = build_physical_feature_tensor(
                    target_height=model_config.sam2_image_size,
                    target_width=model_config.sam2_image_size,
                    observation=sample_arrays.observation,
                    scale_mm_year=model.config.scale_mm_year, maximum_mm_year=model.config.maximum_mm_year,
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

            if args.verify_steps:
                versions={k:p._version for k,p in model.named_parameters() if not p.requires_grad}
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
                if args.verify_steps:
                    probes=inspect_gradients(model)
                optimizer.step()
                if args.verify_steps:
                    changes=check_updates(model,probes,versions)
                    changes["layers"]=list(sample_arrays.observation.layers)
                    verification.append(changes)
                    print(changes,flush=True)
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
                    if args.verify_steps:
                        changes["reload_step"]=reload_step(output_dir/"last.pt",model,optimizer,scheduler)
                        if changes["reload_step"]!=optimizer_step:
                            raise ValueError("断点步数不匹配")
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
                "masked_targets":masked_targets,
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
        "formal_metrics_eligible":False, "verification":verification,
        "device":torch.cuda.get_device_name() if use_autocast else "cpu",
        "allocated":torch.cuda.max_memory_allocated() if use_autocast else None,
        "reserved":torch.cuda.max_memory_reserved() if use_autocast else None,
        "model_config":vars(model_config),"seed":seed,"masked_targets":masked_targets,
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
    parser.add_argument("--stage2b",action="store_true")
    parser.add_argument("--pairs",type=Path)
    parser.add_argument("--prepare-pairs",action="store_true")
    parser.add_argument("--verify-steps",action="store_true",help="独立目录，真实训练两步并核验冻结和恢复")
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


DEMO_ROOT = ROOT / "outputs/anymod_demo"
DEMO_PROMPT = SEGMENT+"\n"+QUESTION
DEMO_VIEWS = (("RGB",),("RGB","DEM"),("RGB","DEM","InSAR"))


def demo_identity(checkpoint: Path | None, knowledge: Path | None, seed: int) -> dict:
    """计算本次权重、代码与知识的内容身份。只读取本地文件。"""
    import inspect
    src = ROOT/"src/xiaomi_lens"
    paths = [*sorted((src/"rag").glob("*.py")),
             *(src/"model"/name for name in ("base_interpreter.py","qwen35_sam2_interpreter.py","physical_adapter.py"))]
    model = Qwen35Sam2Config()
    weights = [*sorted(Path(model.qwen_model_path).glob("*.safetensors")),
               *sorted(Path(model.qwen_model_path).glob("*.json")),Path(model.sam2_checkpoint_path)]
    if checkpoint:
        weights.append(checkpoint)
    model_files = {str(p):file_sha(p) for p in weights}
    return dict(schema="anymod-view-v2",seed=seed,weights=model_files,checkpoint=str(checkpoint) if checkpoint else None,
                prompt=DEMO_PROMPT,model=vars(model),torch=str(torch.__version__),
                knowledge=str(knowledge) if knowledge else None,
                knowledge_id=file_sha(knowledge/"knowledge_manifest.json") if knowledge else None,
                code=fingerprint([*(file_sha(p) for p in paths),inspect.getsource(run_demo),inspect.getsource(preview_questions),inspect.getsource(demo_views)]))


def demo_views(row):
    seen=set()
    for view in (*DEMO_VIEWS,("RGB","IR"),("RGB","RGB_pre"),("RGB","InSAR")):
        if view==("RGB","InSAR") and "DEM" in row["paths"]:
            continue
        if set(view).issubset(row["paths"]) and view not in seen:
            seen.add(view)
            yield view


def save_overlay(directory,stem,rgb,mask):
    overlay=rgb.copy()
    overlay[mask]=.48*overlay[mask]+.52*np.array([255,96,32])
    Image.fromarray(overlay).save(directory/(stem+".png"))
    Image.fromarray(mask.astype(np.uint8)*255).save(directory/(stem+"-mask.png"))


def reference_overlay(directory,sample,site,rgb):
    """仅在完成该图所有预测后读取未参与推理的独立参考。"""
    if not sample.get("reference"):
        return None
    from ..rag.snapshots import inside
    path=inside(Path(sample["package"]),sample["reference"])
    with Image.open(path) as image:
        labels=np.asarray(image.convert("L"))
    if labels.shape!=rgb.shape[:2]:
        raise ValueError("参考网格与光学图不一致")
    overlay=rgb.copy()
    selected=labels>0
    overlay[selected]=.45*overlay[selected]+.55*np.array([40,225,215])
    Image.fromarray(overlay).save(directory/(site+"-reference.png"))
    return dict(sha256=file_sha(path),path=site+"-reference.png",tier=sample["tier"],
                overlay_sha=file_sha(directory/(site+"-reference.png")))


def preview_questions(backend,sample,retriever):
    """同地点追问。只用本次可见观测，未提供道路真值或条件掩膜。"""
    from ..rag.snapshots import snapshot_layers
    questions=[
        ("T1",("RGB",),QUESTION),
        ("T3",("RGB","DEM"),"只分割距道路小于100米的滑坡"),
        ("T3",("RGB","DEM","InSAR"),"只分割距道路小于100米且年形变速率大于10毫米/年的滑坡"),
        ("T4",("RGB","DEM"),"全图有效区的平均坡度和最近道路距离是多少？"),
        ("T5",("RGB","DEM","InSAR"),"给出本地滑坡解译报告，说明形变速率、依据和缺失资料。"),
    ]
    results=[]
    for task,allowed,question in questions:
        state=observe(snapshot_layers(sample,allowed))
        pred=backend.predict(state.layers["RGB"].values,prompt=question,task=task,
            observation=state,retriever=retriever,query={"query_id":sample["image_id"],"query_source_id":sample["key"],
                                                       "query_footprint":sample.get("footprint")})
        results.append(dict(site="L01",view=list(state.layers),task=task,question=question,answer=pred.answer,
                            input_sha=fingerprint([state.identity(),task,question]),issues=pred.extra["issues"],
                            citations=pred.extra["prompt_meta"].get("citations",[]),seconds=pred.seconds,
                            predicted_pixels=int(pred.mask.sum()),formal_metrics_eligible=False))
    return results


def render_details(out,manifest):
    import html
    def escape(value):
        return html.escape(str(value))
    lines=['<section><h2>同地点追问 · L01</h2>']
    for row in manifest["followups"]:
        lines.append(f'<details><summary>{row["task"]}　{escape(row["question"])}</summary>'
                     f'<small>{escape(" + ".join(row["view"]))}</small><pre>{escape(row["answer"])}</pre></details>')
    lines.append('</section><section><h2>窗口核对 · L01</h2><p>以下仅为真实裁剪区。橙框是候选，青框是扩展后的范围。'
                 '裁剪范围很小，扩展后可能覆盖整张图。三种扫描方式使用相同模型和问题。</p>'
                 '<details><summary id="scene">展开对比窗口与耗时</summary><div class="grid">')
    for name,group in manifest["scene"].items():
        title="仅光学" if name=="RGB" else "同地点多源"
        lines.append(f'<article><h3>{title} · {group["count"]} 个候选</h3><img style="width:200px" src="scene/{name}.png" alt="窗口范围">')
        for strategy,label in (("brute_force_sliding_window","逐窗扫描"),("optical_coarse_to_fine","光学筛选"),
                              ("physical_prior_coarse_to_fine","光学保底并补充辅助候选")):
            row=group["rows"][strategy]
            timing=f'{row["total_seconds"]:.1f} 秒' if row["total_seconds"] is not None else "N/A"
            lines.append(f'<p>{label}　{row["windows_executed"]} 窗　{timing}　'
                         f'<a href="scene/{name}/{strategy}/hazard_cards.json">查看记录</a></p>')
        lines.append('</article>')
    lines.append('</div></details><small>同一策略内的相同视窗只算一次，保留每个候选。只记录本次用时，模型加载另计。无整景真值，无法判断速度收益和遗漏情况。</small></section>')
    return "".join(lines)


def run_demo(argv):
    """逐图、逐视图推理，预测与参考分开存放。复算严格只读。"""
    import datetime
    import shlex
    import subprocess
    import uuid
    from ..model.base_interpreter import build_interpreter
    from ..rag.snapshots import discover,snapshot_layers
    from ..rag.knowledge import load_pack
    from ..large_scale.pipeline import preview_crop
    parser=argparse.ArgumentParser(description="离线滑坡小样本演示")
    parser.add_argument("--limit",type=int,default=8)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--package",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--knowledge-pack",type=Path)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--offline","--replay",type=Path,metavar="RUN")
    modes.add_argument("--eval-only",type=Path,metavar="RUN")
    args=parser.parse_args(argv)
    if args.offline:
        index=args.offline/"index.html"
        if not index.is_file():
            raise FileNotFoundError(index)
        print(index.resolve().as_uri())
        return
    if args.eval_only:
        out=args.eval_only.resolve()
        previous=json.loads((out/"manifest.json").read_text())
        args.package=args.package or out/"snapshot.json"
        old=previous["identity"]
        if args.checkpoint is None and old["checkpoint"]:
            args.checkpoint=Path(old["checkpoint"])
        if args.knowledge_pack is None and old["knowledge"]:
            args.knowledge_pack=Path(old["knowledge"])
        if args.seed is None:
            args.seed=old["seed"]
    else:
        run_id=datetime.datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid.uuid4().hex[:8]
        out=DEMO_ROOT/run_id
        out.mkdir(parents=True,exist_ok=False)
        print(out,flush=True)
    seed=args.seed if args.seed is not None else 42
    snapshot=discover(args.package,min(8,args.limit),seed)
    rows=snapshot["samples"]
    if not rows or snapshot["release"].get("test_only"):
        raise ValueError("没有可用的非测试图像")
    if not args.eval_only:
        write_json(out/"snapshot.json",snapshot)
    checkpoint=args.checkpoint
    if checkpoint is None:
        for folder in (Path("outputs/anymod_train/stage2"),Path("outputs/qwen35_sam2_stage2")):
            if (folder/"best.pt").is_file() and (folder/"train.jsonl").is_file():
                checkpoint=folder/"best.pt"
                break
    retriever=BimodalRetriever(*load_pack(args.knowledge_pack)) if args.knowledge_pack else None
    if retriever is not None and retriever.case_store:
        # 案例与所有演示地点隔离，在初判之前完成，不依赖预测结果。
        exclusion = ExclusionIndex(demo_records(out/"snapshot.json"))
        retriever.case_store.cases = [
            item for item in retriever.case_store.cases if not exclusion.conflict(item.to_dict())
        ]
    identity=demo_identity(checkpoint,args.knowledge_pack,seed)
    model_key=fingerprint(identity)
    print("model",model_key,flush=True)
    records=[]
    references={}
    if args.eval_only:
        if file_sha(out/"snapshot.json")!=previous.get("source_sha"):
            raise ValueError("冻结清单已改变")
        if model_key!=previous.get("model_key") or file_sha(out/"predictions.jsonl")!=previous["prediction_sha"]:
            raise ValueError("模型、知识、策略、代码或预测内容变更")
        if fingerprint(json.loads((out/"questions.json").read_text()))!=fingerprint(previous["followups"]):
            raise ValueError("追问文件变化")
        cached={rec["view_id"]:rec for rec in jsonlines(out/"predictions.jsonl")}
    else:
        seed_everything(seed)
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到可用单卡，不能代用模拟模型")
        memory=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
        if int(memory.splitlines()[0]) < 12288:
            raise RuntimeError("显存余量不足，已为其他任务保留资源")
        torch.cuda.set_per_process_memory_fraction(.47)
        started=time.perf_counter()
        backend=build_interpreter("qwen35_sam2",checkpoint=checkpoint)
        backend.load_model()
        warmup=time.perf_counter()-started
    for i,row in enumerate(rows,1):
        site=f"L{i:02}"
        for view in demo_views(row):
            state=observe(snapshot_layers(row,view))
            rgb=state.layers["RGB"].values
            identifier=site+"-"+"-".join(view)
            inputs=fingerprint([model_key,row["version"],row["revision"],row["window"],state.identity(),
                                row["image_id"],view,row.get("footprint"),row["flip"]])
            if args.eval_only:
                rec=cached[identifier]
                if not np.array_equal(np.asarray(Image.open(out/(site+".png"))),rgb):
                    raise ValueError("展示原图与实际输入不符")
                if (inputs!=rec["input_sha"] or rec["image_sha"]!=file_sha(out/(identifier+".png"))
                        or rec["mask_sha"]!=file_sha(out/(identifier+"-mask.png"))):
                    raise ValueError(f"缓存证据不匹配 {identifier}")
            else:
                original=out/(site+".png")
                if not original.exists():
                    Image.fromarray(rgb).save(original)
                query=dict(query_id=row["image_id"],query_source_id=row["key"],query_footprint=row.get("footprint"),
                           query_optical_sha256=row["sha"],query_phash=row.get("phash"),excluded_ids=[x["key"] for x in rows])
                pred=backend.predict(rgb,prompt=DEMO_PROMPT,task="T2",observation=state,retriever=retriever,query=query)
                save_overlay(out,identifier,rgb,pred.mask)
                rec=dict(site=site,view_id=identifier,view=view,parent_version=[row["version"],row["revision"]],
                         input_sha=inputs,question=QUESTION,answer=pred.answer,extra=pred.extra,
                         pixels=int(pred.mask.sum()),seconds=pred.seconds,image_sha=file_sha(out/(identifier+".png")),
                         mask_sha=file_sha(out/(identifier+"-mask.png")),formal_metrics_eligible=False)
                with (out/"predictions.jsonl").open("a") as handle:
                    handle.write(json.dumps(rec,ensure_ascii=False)+"\n")
                print(site,view,rec["pixels"],pred.seconds,pred.extra["issues"],flush=True)
            records.append(rec)
        if args.eval_only:
            ref=previous["references"][site]
            if ref and (file_sha(Path(row["package"])/row["reference"])!=ref["sha256"]
                        or file_sha(out/ref["path"])!=ref["overlay_sha"]):
                raise ValueError("评分参考已改变")
        else:
            references[site]=reference_overlay(out,row,site,rgb)
    # 第一张图的跨尺度流程使用同一套模型。三种策略中仅候选机制不同。
    selected=observe(snapshot_layers(rows[0],tuple(rows[0]["paths"])))
    scene=preview_crop(selected.layers,None if args.eval_only else backend,out/"scene",seed,eval_only=bool(args.eval_only))
    if args.eval_only:
        for group, expected in previous["scene"].items():
            comparison = json.loads((out/"scene"/group/"comparison_metrics.json").read_text())
            if comparison["strategies"] != expected["rows"] or scene[group]["count"] != expected["count"]:
                raise ValueError("大图证据已改变")
        if len(records)!=previous["views"] or len(cached)!=len(records):
            raise ValueError("缓存数量不一致")
        print("已核验，未重新推理",len(records),"个视图。真实金标不足，评分 N/A")
        return
    followups=preview_questions(backend,rows[0],retriever)
    write_json(out/"questions.json",followups)
    counts=dict(images=len(rows),views=len(records),events=len(set(r["event"] for r in rows)) if all(r.get("event") for r in rows) else None)
    manifest=dict(run_id=run_id,release=snapshot["release"],identity=identity,model_key=model_key,
                  scene=scene,followups=followups,
                  source_sha=file_sha(out/"snapshot.json"),
                  status=backend.weight_status,formal_metrics_eligible=False,references=references,
                  prediction_sha=file_sha(out/"predictions.jsonl"),score_sha=fingerprint([references,counts,"preview"]),
                  device=torch.cuda.get_device_name(),load_seconds=warmup,allocated=torch.cuda.max_memory_allocated(),
                  reserved=torch.cuda.max_memory_reserved(),**counts)
    write_json(out/"manifest.json",manifest)
    write_json(out/"metrics.json",dict(**counts,formal_metrics_eligible=False,
        official=None,reason="演示池未独立核验。历史权重可能见过同源画面。没有人工隐蔽标签、道路距离和现场年速率真值。",
        timing="单次调用，含生成、解码和提示处理，不含模型加载与制图。缓存复看不计时。"))
    render_demo(out,manifest,records)
    repeat=["bash","scripts/train_qwen35_sam2.sh","demo-v2","--limit",str(len(rows)),"--seed",str(seed),
            "--package",str(out/"snapshot.json")]
    if checkpoint:
        repeat+=["--checkpoint",str(checkpoint)]
    if args.knowledge_pack:
        repeat+=["--knowledge-pack",str(args.knowledge_pack)]
    (out/"reproduce.sh").write_text("#!/usr/bin/env bash\nset -eu\ncd "+shlex.quote(str(ROOT))+"\n"+shlex.join(repeat)+"\n")
    (out/"acceptance.md").write_text(f"# 小样本预览\n\n{len(rows)} 张图，{len(records)} 个视图。权重状态 {backend.weight_status}。详见 manifest.json。正式评测未运行。\n")
    print(out/"index.html",flush=True)


def render_demo(out,manifest,records):
    """本机 file 协议可用，无外链、网络请求和 HTML 答案插值。"""
    data=dict(title=manifest["release"]["mode"]+" · "+manifest["release"]["id"],status=manifest["status"],images=manifest["images"],
              views=manifest["views"],records=records,refs=manifest["references"])
    page="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同地观测 · 滑坡解译</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f3ed;color:#143735;font:16px/1.6 system-ui,sans-serif}
main{max-width:1480px;margin:auto;padding:30px 4%}header{background:#103735;color:white;padding:28px 4%}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(26px,3vw,42px);font-weight:600;letter-spacing:.02em}
small,.brand{font-size:14px;letter-spacing:.06em;color:#59756e}.brand{color:#9bd8c4}header p{color:#e0f3eb}
nav,.row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:16px}button{cursor:pointer;border:1px solid #c7d4ca;background:#fff;color:#20433c;border-radius:5px;font:inherit;padding:6px 15px}
button.on{background:#13594d;color:white}button:hover{outline:2px solid #80beaa}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:16px}
article{padding:14px;background:white;border-radius:9px;border:1px solid #dee4da}article h3{margin:0 0 9px}img{display:block;width:100%;background:#eee;border-radius:4px;aspect-ratio:1;object-fit:contain;image-rendering:pixelated}
pre{font:15px/1.55 inherit;font-family:inherit;white-space:pre-wrap;overflow-wrap:anywhere}aside{border-left:4px solid #d88041;background:#faf0df;padding:16px 18px;margin:18px 0}
summary{cursor:pointer;padding:11px;font-weight:600}details{background:#fff;border-bottom:1px solid #ccc;padding:0 12px}section{margin-top:25px}a{color:#12574d}strong{color:#b74918}.spacer{flex:1}.legend{color:#137976}li{margin:.4em 0}
</style></head><body><header><div class="brand" id="release"></div><h1>同一地点，多一层观测会改变什么？</h1>
<p id="status"></p><p>可以复查每次预测与缺项。未经独立核验，无法证明准确率、速度或隐蔽目标召回有所提高。</p></header>
<main><nav id="sites"></nav><div class="row"><h2 id="question"></h2><div class="spacer"></div><button id="overlay" class="on">预测叠加</button><button id="mask">只看掩膜</button><button id="original">隐藏预测</button><button id="reference">查看参考</button></div>
<p><strong>橙色　模型预测</strong>　<span class="legend">青色　独立显示的参考区</span>　白色　单独掩膜中的目标　·　各栏共用原图网格</p>
<div class="grid" id="cards"></div><aside id="caution"></aside><div id="more"></div>
<section><h2>三分钟讲解</h2><ol><li>第 1 分钟　选一个地点，先看光学图。隐藏预测后复看原图，再打开叠加图。</li>
<li>第 2 分钟　从左到右核对同一个问题，比较圈出的范围和能够报告的量值。查看参考图，只讨论分歧。</li>
<li>第 3 分钟　切换地点检查反例。查看窗口与拒答原因，区分已验证的行为和还需独立观测的判断。</li></ol></section>
<p><a href="manifest.json">输入和权重记录</a>　<a href="metrics.json">适用范围</a>　<a href="acceptance.md">验收记录</a></p>
</main><script>
const d=DATA_HERE,el=id=>document.getElementById(id),sites=Object.keys(d.refs);
let site=sites[0],mode='overlay',reference=false;
el('release').textContent='滑坡解译   /   '+d.title+'　·　'+d.images+' 张真实切片　/　'+d.views+' 个视图　/　仅供内部讨论';
el('status').textContent='Qwen3.5-4B + SAM-2　·　'+(d.status.includes('historical')?'历史模型，新增辅助分支未经训练':d.status)+'　·　'+[...new Set(sites.map(k=>d.refs[k]?.tier||'仅预览'))].join('、');
function add(parent,tag,text){const n=document.createElement(tag);n.textContent=text;parent.appendChild(n);return n}
function card(title,path,body,note){
 const block=add(el('cards'),'article','');add(block,'h3',title);
 const img=add(block,'img','');img.alt=title;img.src=path;
 add(block,'small',note);add(block,'pre',body);
}
function show(){
 const rows=d.records.filter(r=>r.site==site),ref=d.refs[site];
 el('sites').replaceChildren();el('cards').replaceChildren();
 sites.forEach(k=>{const b=add(el('sites'),'button',k);b.onclick=()=>{site=k;show()};b.className=k==site?'on':''});
 for(const id of ['overlay','mask','original'])el(id).className=mode==id?'on':'';
 el('reference').disabled=!ref;el('reference').className=reference?'on':'';
 el('question').textContent=rows[0].question;
 card(site+'　光学原图',reference&&ref?ref.path:site+'.png',reference&&ref?'青色仅供对照。未作为模型输入。':'所有预测使用同一张原图。可切换参考图核对。',ref?ref.tier:'无参考');
 rows.forEach(r=>{const x=r.extra,c=x.prompt_meta.citations||[];
 card(r.view.join(' + '),mode=='original'?site+'.png':r.view_id+(mode=='mask'?'-mask':'')+'.png',
 r.answer+'\\n\\n引用　'+(c.length?c.join('、'):'无')+'\\n实际使用　'+x.active_modalities.join('、')+
 (Object.keys(x.rejected).length?'\\n未使用　'+Object.values(x.rejected).join('、'):''),
 r.pixels.toLocaleString()+' 个预测像素 · '+r.seconds.toFixed(1)+' 秒')});
 el('caution').textContent='本图的限制　'+(rows.some(r=>r.pixels===0)?'至少一个视图没有圈出目标。无预测不能证明没有滑坡。':
 '不同输入下的圈选范围为 '+rows.map(r=>r.pixels).join(' → ')+' 像素。范围变化不能说明哪一次更准。')+
 (rows.some(r=>r.extra.issues.InSAR)?' 缺少可靠的年速率，不能从形变图的明暗推断沉降。':'')+
 (rows.length<3?' 部分输入缺失，不可比较。':'');
}
for(const id of ['overlay','mask','original'])el(id).onclick=()=>{mode=id;show()};
el('reference').onclick=()=>{reference=!reference;show()};show();
</script></body></html>"""
    page=page.replace('<div id="more"></div>',render_details(out,manifest))
    (out/"index.html").write_text(page.replace("DATA_HERE",json.dumps(data,ensure_ascii=False).replace("<","\\u003c")))


def main() -> None:
    import sys
    if sys.argv[1:2]==["--demo-v2"]:
        return run_demo(sys.argv[2:])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args()
    summary = run_preferences(args) if args.stage2b else run_training(args)
    print(f"运行完成摘要: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
