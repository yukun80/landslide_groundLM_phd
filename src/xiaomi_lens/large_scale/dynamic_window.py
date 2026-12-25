"""兼顾周边承灾体的动态视窗自适应外扩、多源窗口组装与零耦合精细解译模块。"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
import json
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio

from xiaomi_lens.large_scale.prior_screening import (
    OpticalImageMetadata,
    PriorRegionOfInterest,
    extract_wgs84_bbox,
)
from xiaomi_lens.local_demo.geoio import read_window
from xiaomi_lens.local_demo.geojob import axis_windows
from xiaomi_lens.model.base_interpreter import (
    BaseLandslideInterpreter,
    JsonValue,
)
from xiaomi_lens.rag.retriever import BimodalRetriever
from xiaomi_lens.rag.observations import observe, fingerprint, file_sha, SEGMENT
from .prior_screening import read_registered, grid_layer
import inspect

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class DynamicWindowConfig:
    """动态视窗外扩与子视窗切分超参数。"""

    min_window_edge_pixels: int = 512
    max_single_window_edge_pixels: int = 1024
    context_margin_ratio: float = 0.35
    min_context_margin_pixels: int = 96
    downslope_extra_margin_pixels: int = 64
    sub_window_edge_pixels: int = 512
    sub_window_overlap_pixels: int = 128
    use_phys_summary: bool = True
    use_rule_rag: bool = False
    use_case_rag: bool = False
    top_k_rules: int = 3
    top_k_cases: int = 2
    structured_output: bool = True
    seed: int = 42
    knowledge_version: str = ""
    model_version: str = ""
    task: str = "T2"
    coherence_min: float = .3


@dataclass(kw_only=True)
class ExpandedWindowPlan:
    """经周边承灾体缓冲外扩后的精细解译视窗计划。"""

    roi_id: str
    core_window_xywh: list[int]
    expanded_window_xywh: list[int]
    sub_windows_xywh: list[list[int]]
    prior_score: float
    prior_sources: list[str]
    prior_mode: str
    wgs84_bbox: list[float] | None
    expansion_direction_xy: list[float]
    downslope_aspect_deg: float | None = None
    coarse_mode: str = "optical_only"
    active_modalities: list[str] = field(default_factory=lambda:["RGB"])

    def to_contract_dict(self) -> dict[str, JsonValue]:
        wgs84_value: JsonValue = (
            [float(val) for val in self.wgs84_bbox]
            if self.wgs84_bbox is not None
            else None
        )
        return {
            "roi_id": self.roi_id,
            "core_window_xywh": [int(val) for val in self.core_window_xywh],
            "expanded_window_xywh": [int(val) for val in self.expanded_window_xywh],
            "sub_windows_xywh": [[int(v) for v in win] for win in self.sub_windows_xywh],
            "prior_score": round(float(self.prior_score), 4),
            "prior_sources": list(self.prior_sources),
            "prior_mode": self.prior_mode,
            "wgs84_bbox": wgs84_value,
            "downslope_aspect_deg":self.downslope_aspect_deg,
            "coarse_mode":self.coarse_mode,
            "active_modalities":self.active_modalities,
            "expansion_direction_xy": [
                round(float(self.expansion_direction_xy[0]), 4),
                round(float(self.expansion_direction_xy[1]), 4),
            ],
        }


@dataclass(kw_only=True)
class WindowInterpretationRecord:
    """单个精细视窗的解译输出与落盘缓存索引记录。"""

    window_id: str
    roi_id: str
    window_xywh: list[int]
    core_window_xywh: list[int]
    expanded_window_xywh: list[int]
    prior_score: float
    prior_sources: list[str]
    prior_mode: str
    wgs84_bbox: list[float] | None
    model_name: str
    seconds: float
    prompt_tokens: int
    generated_tokens: int
    mask_count: int
    predicted_pixels: int
    answer: str
    raw_answer: str
    physical_summary: str
    physical_stats: dict[str, JsonValue]
    prob_map_path: str
    mask_path: str
    from_cache: bool = False
    evidence: dict = field(default_factory=dict)

    def to_json_dict(self):
        return asdict(self)


def clamp_window_to_image(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    image_width: int,
    image_height: int,
    min_width: int,
    min_height: int,
) -> list[int]:
    """将外扩窗口约束在主图范围内并保证达到最小上下文边长。"""
    target_min_w = min(image_width, min_width)
    target_min_h = min(image_height, min_height)
    width = x1 - x0
    height = y1 - y0
    if width < target_min_w:
        pad = target_min_w - width
        x0 -= pad // 2
        x1 += pad - pad // 2
    else:
        pass
    if height < target_min_h:
        pad = target_min_h - height
        y0 -= pad // 2
        y1 += pad - pad // 2
    else:
        pass
    if x0 < 0:
        x1 = min(image_width, x1 - x0)
        x0 = 0
    else:
        pass
    if y0 < 0:
        y1 = min(image_height, y1 - y0)
        y0 = 0
    else:
        pass
    if x1 > image_width:
        x0 = max(0, x0 - (x1 - image_width))
        x1 = image_width
    else:
        pass
    if y1 > image_height:
        y0 = max(0, y0 - (y1 - image_height))
        y1 = image_height
    else:
        pass
    return [int(x0), int(y0), int(max(1, x1 - x0)), int(max(1, y1 - y0))]


def split_expanded_window(
    expanded_window_xywh: list[int],
    config: DynamicWindowConfig,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> list[list[int]]:
    """当外扩视窗超过单次推理上限时，复用 geojob.axis_windows 拆分为重叠子视窗并裁剪空白角块。"""
    if not 0<=config.sub_window_overlap_pixels<config.sub_window_edge_pixels:
        raise ValueError("子窗重叠须小于子窗宽度")
    exp_x, exp_y, exp_w, exp_h = expanded_window_xywh
    if (
        exp_w <= config.max_single_window_edge_pixels
        and exp_h <= config.max_single_window_edge_pixels
    ):
        return [[exp_x, exp_y, exp_w, exp_h]]
    else:
        x_slices = axis_windows(
            exp_w,
            edge=config.sub_window_edge_pixels,
            overlap=config.sub_window_overlap_pixels,
        )
        y_slices = axis_windows(
            exp_h,
            edge=config.sub_window_edge_pixels,
            overlap=config.sub_window_overlap_pixels,
        )
        sub_windows: list[list[int]] = []
        margin_blocks = max(1, int(math.ceil(config.min_context_margin_pixels / float(block_size_pixels))))
        for sub_y, sub_h, _, _ in y_slices:
            for sub_x, sub_w, _, _ in x_slices:
                win_x = exp_x + sub_x
                win_y = exp_y + sub_y
                if active_block_mask is not None and active_block_mask.size > 0:
                    rows, cols = active_block_mask.shape
                    r0 = max(0, (win_y // block_size_pixels) - margin_blocks)
                    r1 = min(rows, int(math.ceil((win_y + sub_h) / float(block_size_pixels))) + margin_blocks)
                    c0 = max(0, (win_x // block_size_pixels) - margin_blocks)
                    c1 = min(cols, int(math.ceil((win_x + sub_w) / float(block_size_pixels))) + margin_blocks)
                    if not active_block_mask[r0:r1, c0:c1].any():
                        continue
                    else:
                        pass
                else:
                    pass
                sub_windows.append([win_x, win_y, sub_w, sub_h])
        if not sub_windows:
            return [[exp_x, exp_y, min(exp_w, config.sub_window_edge_pixels), min(exp_h, config.sub_window_edge_pixels)]]
        else:
            return sub_windows


def merge_overlapping_window_plans(
    plans: list[ExpandedWindowPlan],
    optical_meta: OpticalImageMetadata,
    config: DynamicWindowConfig,
    overlap_merge_threshold: float = 0.45,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> list[ExpandedWindowPlan]:
    """合并高度重叠的外扩候选视窗，避免相邻碎斑反复触发冗余推理。"""
    if len(plans) <= 1:
        return plans
    else:
        ordered = sorted(plans, key=lambda p: (-p.prior_score, p.expanded_window_xywh[1], p.expanded_window_xywh[0]))
        merged: list[ExpandedWindowPlan] = []
        for candidate in ordered:
            cx0, cy0, cw, ch = candidate.expanded_window_xywh
            cx1 = cx0 + cw
            cy1 = cy0 + ch
            cand_area = max(1, cw * ch)
            merged_idx: int | None = None
            for idx, existing in enumerate(merged):
                ex0, ey0, ew, eh = existing.expanded_window_xywh
                ex1 = ex0 + ew
                ey1 = ey0 + eh
                ix0 = max(cx0, ex0)
                iy0 = max(cy0, ey0)
                ix1 = min(cx1, ex1)
                iy1 = min(cy1, ey1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                else:
                    pass
                inter = (ix1 - ix0) * (iy1 - iy0)
                exist_area = max(1, ew * eh)
                overlap_ratio = inter / float(min(cand_area, exist_area))
                if overlap_ratio >= overlap_merge_threshold:
                    merged_idx = idx
                    break
                else:
                    pass
            if merged_idx is None:
                merged.append(candidate)
            else:
                existing = merged[merged_idx]
                ex0, ey0, ew, eh = existing.expanded_window_xywh
                nx0 = min(cx0, ex0)
                ny0 = min(cy0, ey0)
                nx1 = max(cx1, ex0 + ew)
                ny1 = max(cy1, ey0 + eh)
                new_exp = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                ec0, er0, ecw, ech = existing.core_window_xywh
                cc0, cr0, ccw, cch = candidate.core_window_xywh
                ncx0 = min(ec0, cc0)
                ncy0 = min(er0, cr0)
                ncx1 = max(ec0 + ecw, cc0 + ccw)
                ncy1 = max(er0 + ech, cr0 + cch)
                new_core = [ncx0, ncy0, ncx1 - ncx0, ncy1 - ncy0]
                merged[merged_idx] = ExpandedWindowPlan(
                    roi_id=existing.roi_id,
                    core_window_xywh=new_core,
                    expanded_window_xywh=new_exp,
                    sub_windows_xywh=split_expanded_window(
                        new_exp,
                        config,
                        active_block_mask=active_block_mask,
                        block_size_pixels=block_size_pixels,
                    ),
                    prior_score=max(existing.prior_score, candidate.prior_score),
                    prior_sources=list(dict.fromkeys(existing.prior_sources + candidate.prior_sources)),
                    prior_mode=existing.prior_mode,
                    wgs84_bbox=extract_wgs84_bbox([nx0, ny0, nx1, ny1], optical_meta),
                    expansion_direction_xy=list(existing.expansion_direction_xy),
                )
        return merged


def expand_roi_window(
    roi: PriorRegionOfInterest,
    optical_meta: OpticalImageMetadata,
    config: DynamicWindowConfig | None = None,
    active_block_mask: np.ndarray | None = None,
    block_size_pixels: int = 128,
) -> ExpandedWindowPlan:
    """结合滑体主轴、下坡坡向缓冲与最小上下文保障，将核心 ROI 外扩为精细视窗。"""
    effective_config = config if config is not None else DynamicWindowConfig()
    core_x, core_y, core_w, core_h = roi.core_window_xywh
    major_edge = max(core_w, core_h)
    contextual = effective_config.task in ("T3","T4","T5")
    margin=max(effective_config.min_context_margin_pixels,int(round(effective_config.context_margin_ratio*major_edge)))
    base_margin_y=base_margin_x=margin if contextual else min(margin,max(8,int(.12*major_edge)))

    grad_x = float(roi.dominant_gradient_xy[0]) if len(roi.dominant_gradient_xy) >= 2 else 0.0
    grad_y = float(roi.dominant_gradient_xy[1]) if len(roi.dominant_gradient_xy) >= 2 else 0.0
    grad_norm = math.hypot(grad_x, grad_y)
    extra_left = 0
    extra_right = 0
    extra_top = 0
    extra_bottom = 0
    direction_xy = [0.0, 0.0]
    if contextual and roi.downslope_aspect_deg is not None and grad_norm > 1e-4:
        unit_x = grad_x / grad_norm
        unit_y = grad_y / grad_norm
        direction_xy = [unit_x, unit_y]
        if unit_x > 0.0:
            extra_right = int(round(effective_config.downslope_extra_margin_pixels * unit_x))
        else:
            extra_left = int(round(effective_config.downslope_extra_margin_pixels * (-unit_x)))
        if unit_y > 0.0:
            extra_bottom = int(round(effective_config.downslope_extra_margin_pixels * unit_y))
        else:
            extra_top = int(round(effective_config.downslope_extra_margin_pixels * (-unit_y)))
    else:
        pass

    expanded_xywh = clamp_window_to_image(
        x0=core_x - base_margin_x - extra_left,
        y0=core_y - base_margin_y - extra_top,
        x1=core_x + core_w + base_margin_x + extra_right,
        y1=core_y + core_h + base_margin_y + extra_bottom,
        image_width=optical_meta["width"],
        image_height=optical_meta["height"],
        min_width=effective_config.min_window_edge_pixels,
        min_height=effective_config.min_window_edge_pixels,
    )
    sub_windows = split_expanded_window(
        expanded_xywh,
        effective_config,
        active_block_mask=active_block_mask,
        block_size_pixels=block_size_pixels,
    )
    exp_xyxy = [
        expanded_xywh[0],
        expanded_xywh[1],
        expanded_xywh[0] + expanded_xywh[2],
        expanded_xywh[1] + expanded_xywh[3],
    ]
    return ExpandedWindowPlan(
        roi_id=roi.roi_id,
        core_window_xywh=list(roi.core_window_xywh),
        expanded_window_xywh=expanded_xywh,
        sub_windows_xywh=sub_windows,
        prior_score=roi.prior_score,
        prior_sources=list(roi.prior_sources),
        prior_mode=roi.prior_mode,
        wgs84_bbox=extract_wgs84_bbox(exp_xyxy, optical_meta),
        expansion_direction_xy=direction_xy,
        downslope_aspect_deg=roi.downslope_aspect_deg if contextual else None,
    )


def compute_window_cache_id(strategy_name,roi_id,window_xywh,model_name,*,evidence=None):
    return fingerprint(["window-v2",strategy_name,roi_id,window_xywh,model_name,evidence])


def model_dependencies(interpreter, previous=None):
    """只读复算时核查原模型内容。显式传入模型时同时比较配置及身份。"""
    if interpreter is None:
        if not previous:
            raise ValueError("复算缺少模型指纹")
        paths=previous["files"]
        identity=dict(previous)
    else:
        config=getattr(interpreter,"config",None)
        checkpoint=getattr(interpreter,"checkpoint",None)
        paths=[str(checkpoint)] if checkpoint else []
        if getattr(config,"sam2_checkpoint_path",None) and getattr(config,"sam2_backend",None)=="official":
            paths.append(config.sam2_checkpoint_path)
        if getattr(config,"qwen_model_path",None) and getattr(config,"llm_backend",None)=="qwen3_5":
            paths.extend(str(p) for p in Path(config.qwen_model_path).iterdir() if p.suffix in (".json",".safetensors"))
        identity=dict(name=interpreter.model_name,config=str(config),version=getattr(interpreter,"cache_version",None),
            options={key:getattr(interpreter,key,None) for key in ("max_new_tokens","max_seq_len","rgb_only")})
    identity["files"]={str(p):file_sha(p) for p in paths}
    return identity


def load_cached_window_records(log_path):
    cached={}
    if log_path.is_file():
        with log_path.open() as handle:
            for line in handle:
                try:
                    row=json.loads(line)
                    checksum=row.pop("checksum")
                    if checksum==fingerprint(row) and row.get("evidence",{}).get("version")==2:
                        record=WindowInterpretationRecord(**row)
                        record.from_cache=True
                        cached[record.window_id]=record
                except (KeyError,TypeError,ValueError):
                    continue
    return cached


def window_observation(optical_path,meta,window,paths,coherence_min):
    image,valid=read_window(optical_path,meta,window=window)
    layers={"RGB":grid_layer(meta,window,np.asarray(image),valid)}
    rejected={}
    for name,path in paths.items():
        if not path or name not in ("DEM","InSAR","IR","RGB_pre","roads"):
            continue
        try:
            with rasterio.open(path) as dataset:
                layer=read_registered(dataset,meta,window,bands=(1,2,3) if name=="RGB_pre" else (1,))
            if name=="InSAR" and paths.get("coherence"):
                with rasterio.open(paths["coherence"]) as quality:
                    q=read_registered(quality,meta,window)
                    layer.valid_mask &= q.valid_mask & (q.values>=coherence_min)
            layers[name]=layer
        except (ValueError,IndexError) as exc:
            rejected[name]=str(exc)
    state=observe(layers)
    state.rejected.update(rejected)
    state.supplied.update(rejected)
    return state


def interpret_window_plans(
    strategy_name: str,
    window_plans: list[ExpandedWindowPlan],
    optical_path: Path,
    optical_meta: OpticalImageMetadata,
    interpreter: BaseLandslideInterpreter | None,
    output_dir: Path,
    dem_path: Path | None = None,
    insar_path: Path | None = None,
    coherence_path: Path | None = None,
    sar_pre_path: Path | None = None,
    sar_post_path: Path | None = None,
    retriever: BimodalRetriever | None = None,
    config: DynamicWindowConfig | None = None,
    prompt_override: str = "",
    eval_only: bool = False,
    *, ir_path=None,rgb_pre_path=None,roads_path=None,policy=None,model_identity=None,
) -> list[WindowInterpretationRecord]:
    """以实际输入、策略、窗口、权重及知识的内容身份读写缓存。"""
    config=config or DynamicWindowConfig()
    paths=dict(RGB=optical_path,DEM=dem_path,InSAR=insar_path,coherence=coherence_path,
               SAR_pre=sar_pre_path,SAR_post=sar_post_path,IR=ir_path,RGB_pre=rgb_pre_path,roads=roads_path)
    windows_dir=output_dir/"windows"
    log_path=output_dir/"roi_logs.jsonl"
    receipt=output_dir/"window_run.json"
    prior=json.loads(receipt.read_text()) if eval_only else {}
    model=model_identity or model_dependencies(interpreter,prior.get("model"))
    package=Path(__file__).resolve().parents[1]
    sources=[*sorted((package/"large_scale").glob("*.py")),*sorted((package/"rag").glob("*.py")),
             *(package/"model"/k for k in ("base_interpreter.py","physical_adapter.py","qwen35_sam2_interpreter.py",
                                          "xiaomi_lens_interpreter.py"))]
    knowledge=None
    if retriever:
        from copy import copy
        retriever=copy(retriever)
        if not config.use_rule_rag:
            retriever.rule_store=None
        if not config.use_case_rag:
            retriever.case_store=None
        knowledge={k:v for k,v in vars(retriever).items() if k not in ("rule_store","case_store")}
        knowledge.update(rules=vars(retriever.rule_store) if retriever.rule_store else None,
                         cases=vars(retriever.case_store) if retriever.case_store else None)
    context=fingerprint([strategy_name,{k:file_sha(v) for k,v in paths.items() if v},optical_meta,
                         asdict(config),policy,prompt_override,knowledge,model,[file_sha(p) for p in sources],
                         [plan.to_contract_dict() for plan in window_plans]])
    if eval_only and prior.get("context")!=context:
        raise ValueError("复算拒绝，输入、提示、模型、知识或策略发生变化")
    if not eval_only:
        windows_dir.mkdir(parents=True,exist_ok=True)
        log_path.touch(exist_ok=True)
    cached=load_cached_window_records(log_path)
    records=[]
    # 同策略、问题和输入下，完全相同的扩展窗口只推理、聚合一次。
    # 保留所有原始候选的 ID 及来源，部分相交的窗口仍单独解释。
    groups = {}
    for plan in window_plans:
        for sub in plan.sub_windows_xywh:
            groups.setdefault(tuple(sub), []).append(plan)
    for plan in window_plans:
        for sub in plan.sub_windows_xywh:
            linked = groups.pop(tuple(sub), None)
            if not linked:
                continue
            state=window_observation(optical_path,optical_meta,sub,paths,config.coherence_min)
            key=compute_window_cache_id(strategy_name,plan.roi_id,sub,model["name"],evidence=[context,state.identity()])
            record=cached.get(key)
            if record is not None and all(Path(path).is_file() and file_sha(path)==record.evidence.get(name)
                    for path,name in ((record.prob_map_path,"prob_sha"),(record.mask_path,"mask_sha"))):
                records.append(record)
                continue
            if eval_only or interpreter is None:
                raise FileNotFoundError(f"缺少完整匹配的视窗证据 {key}")
            x,y,w,h=sub
            bbox=extract_wgs84_bbox([x,y,x+w,y+h],optical_meta)
            rgb=state.layers["RGB"]
            enabled=config.use_rule_rag or config.use_case_rag
            prompt=prompt_override or SEGMENT
            extra={}
            if rgb.valid_mask.any():
                if "observation" in inspect.signature(interpreter.predict).parameters:
                    extra=dict(observation=state,task=config.task,retriever=retriever if enabled else None,
                               query=dict(query_id=key,query_footprint=bbox,top_k_rules=config.top_k_rules,top_k_cases=config.top_k_cases))
                else:
                    for name in ("DEM","InSAR"):
                        if name in state.layers:
                            layer=state.layers[name]
                            extra[name.lower()]=np.where(layer.valid_mask,layer.values,np.nan)
                pred=interpreter.predict(rgb.values,prompt=prompt,**extra)
                prob=np.where(rgb.valid_mask,pred.prob_map,0).astype("f")
                mask=pred.mask & rgb.valid_mask
            else:
                pred=None
                prob=np.zeros((h,w),np.float32)
                mask=np.zeros((h,w),bool)
            prob_path=windows_dir/(key+".npy")
            mask_path=windows_dir/(key+".png")
            np.save(prob_path,prob)
            Image.fromarray(mask.astype(np.uint8)*255).save(mask_path)
            evidence=dict(version=2,context=context,prob_sha=file_sha(prob_path),mask_sha=file_sha(mask_path),
                          active_modalities=list(state.layers),rejected=state.rejected,coarse_mode=plan.coarse_mode,
                          roi_ids=[item.roi_id for item in linked],
                          downslope_aspect_deg=plan.downslope_aspect_deg,detail=pred.extra if pred else {})
            record=WindowInterpretationRecord(window_id=key,roi_id=plan.roi_id,window_xywh=sub,
                core_window_xywh=plan.core_window_xywh,expanded_window_xywh=plan.expanded_window_xywh,
                prior_score=max(item.prior_score for item in linked),
                prior_sources=sorted({src for item in linked for src in item.prior_sources}),prior_mode=plan.prior_mode,
                wgs84_bbox=bbox,model_name=model["name"],seconds=float(pred.seconds) if pred else 0.,
                prompt_tokens=pred.prompt_tokens if pred else 0,generated_tokens=pred.generated_tokens if pred else 0,
                mask_count=pred.mask_count if pred else 0,predicted_pixels=int(mask.sum()),
                answer=pred.answer if pred else "窗口无有效光学像元",raw_answer=pred.raw_answer if pred else "",
                physical_summary=state.summary,physical_stats=state.stats,prob_map_path=str(prob_path),
                mask_path=str(mask_path),evidence=evidence)
            row=asdict(record)
            row["checksum"]=fingerprint(row)
            with log_path.open("a") as handle:
                handle.write(json.dumps(row,ensure_ascii=False)+"\n")
            records.append(record)
    receipt_data=dict(context=context,model=model,windows=[r.window_id for r in records])
    if eval_only:
        if prior!=receipt_data:
            raise ValueError("视窗集合与已记录版本不符")
    else:
        receipt.write_text(json.dumps(receipt_data,ensure_ascii=False,indent=2))
    return records
