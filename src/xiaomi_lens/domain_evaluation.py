"""统一评测自由预测；忽略标注无效区，单列空图误报与文字限制。"""

from pathlib import Path
import json, hashlib, re
import numpy as np
from PIL import Image
from .train.data.domain import ROOT, write_json


def score(mask, truth, valid):
    p = mask & valid
    t = truth & valid
    intersection = int((p & t).sum())
    union = int((p | t).sum())
    return {
        "intersection": intersection,
        "union": union,
        "predicted_pixels": int(p.sum()),
        "true_pixels": int(t.sum()),
        "iou": intersection / union if union else 1.0,
        "dice": 2 * intersection / (p.sum() + t.sum()) if p.any() or t.any() else 1.0,
        "background": not bool(t.any()),
        "false_positive_image": not t.any() and bool(p.any()),
        "missed_pixels": int((t & ~p).sum()),
        "extra_pixels": int((p & ~t).sum()),
    }


def evaluate(model, processor, rows, outdir, rgb_only=False):
    import torch
    from .domain_runtime import predict, PROMPT, CONFIG

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    records = []
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if param.requires_grad:
            digest.update(name.encode())
            digest.update(
                param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
    contract = {
        "model": digest.hexdigest(),
        "ids": [r["id"] for r in rows],
        "rgb_only": rgb_only,
        "prompt": PROMPT, "settings": CONFIG,
        "rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    if (outdir / "contract.json").exists() and json.loads(
        (outdir / "contract.json").read_text()
    ) != contract:
        raise ValueError("评估目录属于不同模型或样本，请使用新目录")
    write_json(outdir / "contract.json", contract)
    for row in rows:
        folder = outdir / row["id"]
        # 只复用当前这一次运行目录中已完成且输入一致的结果。
        identity = {"images": row["images"], "rgb_only": rgb_only}
        if (folder / "score.json").exists():
            item = json.loads((folder / "score.json").read_text())
            if item["input"] != identity:
                raise ValueError("evaluation input changed")
        else:
            prediction, result = predict(model, processor, row, folder, rgb_only)
            truth = np.array(Image.open(ROOT / row["mask"])) > 0
            valid = np.array(Image.open(ROOT / row["valid"])) > 0
            item = {
                "id": row["id"],
                "source": row["source"],
                "input": identity,
                **score(prediction, truth, valid),
                **result,
            }
            # 自动检查只能找出明显越界表达，不能替代逐图审阅。
            item["unsupported_terms"] = [
                s
                for s in ["降雨导致", "地震导致", "毫米", "高风险", "危险等级", "活动滑坡", "形变较大"]
                if s in result["answer"]
            ]
            write_json(folder / "score.json", item)
        records.append(item)
        print(
            "eval",
            len(records),
            len(rows),
            row["id"],
            round(item["iou"], 4),
            flush=True,
        )
    summary = {}
    for source in sorted({r["source"] for r in records}) + ["all"]:
        items = [r for r in records if source == "all" or r["source"] == source]
        bg = [r for r in items if r["background"]]
        positive = [r for r in items if not r["background"]]
        summary[source] = {
            "n": len(items),
            "mean_dice": float(np.mean([r["dice"] for r in items])),
            "pixel_recall": sum(r["intersection"] for r in items)
            / max(1, sum(r["true_pixels"] for r in items)),
            "pixel_precision": sum(r["intersection"] for r in items)
            / max(1, sum(r["predicted_pixels"] for r in items)),
            "target_image_recall": (
                sum(r["predicted_pixels"] > 0 for r in positive) / len(positive)
                if positive
                else None
            ),
            "mean_iou": float(np.mean([r["iou"] for r in items])),
            "positive_mean_iou": (
                float(np.mean([r["iou"] for r in positive])) if positive else None
            ),
            "background_count": len(bg),
            "background_false_positive_rate": (
                sum(r["false_positive_image"] for r in bg) / len(bg) if bg else None
            ),
            "answer_background_false_positive_rate": (
                sum(r.get("answer_target_present") is True for r in bg) / len(bg)
                if bg
                else None
            ),
            "answer_presence_unknown": sum(
                r.get("answer_target_present") is None for r in items
            ),
            "text_mask_conflicts": sum(bool(r["text_mask_conflict"]) for r in items),
            "empty_answers": sum(not r["answer"].strip() for r in items),
            "missing_region_markers": sum(r["mask_count"] == 0 for r in items),
            "unsupported_answers": sum(bool(r["unsupported_terms"]) for r in items),
            "truncated_answers": sum(r["truncated"] for r in items),
            "mean_seconds": float(np.mean([r["seconds"] for r in items])),
        }
    summary["selection_score"] = float(
        np.mean([summary[s]["mean_iou"] for s in {r["source"] for r in records}])
    )
    summary["description_review"] = (
        "自动检查及区域评分不等于人工认可描述正确，需查看图片与回答"
    )
    write_json(outdir / "summary.json", summary)
    if len(rows) >= 30:
        from .train.run_review import prepare_review
        prepare_review(rows, outdir)
    return summary


# ---------------------------------------------------------------------------
# 多源滑坡 RAG 统一评测（缓存优先）：分场景 mIoU/F1（禁边缘指标）+ Fact P/R + Abstention F1
# ---------------------------------------------------------------------------

_SECTION_HEADERS = ("判断状态", "形态部位", "周边环境", "证据依据", "定位区域")

_ABSTAIN_PATTERNS = (
    "无法判断",
    "证据不足",
    "无法可靠判别",
    "无法可靠判定",
    "无法确认",
    "无法辨别是否有滑坡",
)

_NEGATIVE_PATTERNS = (
    "未检测到滑坡",
    "未发现滑坡",
    "未见明显滑坡",
    "没有滑坡",
    "无滑坡",
)

_POSITIVE_PATTERNS = (
    "检测到滑坡",
    "滑坡区域位于",
    "存在滑坡",
    "识别出滑坡",
    "滑坡体位于",
)

_POS_ALIASES = (
    ("左上部", ("左上部", "左上角", "左上")),
    ("中上部", ("中上部", "上部中央", "中上")),
    ("右上部", ("右上部", "右上角", "右上")),
    ("左中部", ("左中部", "中部偏左", "左中")),
    ("中央", ("中央", "图像中部", "中心区域")),
    ("右中部", ("右中部", "中部偏右", "右中")),
    ("左下部", ("左下部", "左下角", "左下")),
    ("中下部", ("中下部", "下部中央", "中下")),
    ("右下部", ("右下部", "右下角", "右下")),
)

_FACT_LEXICON = (
    ("pattern:连续", ("连续分布", "呈连续", "连片", "完整块状")),
    ("pattern:多块", ("多块分布", "呈多块", "分散", "碎散", "零星")),
    ("pattern:条带", ("条带状", "长条", "狭长", "线状")),
    ("pattern:舌扇", ("舌状", "扇状", "圈椅", "弧形")),
    ("morph:裸露土体", ("裸露", "浅褐", "暗褐", "黄褐", "灰白", "亮斑", "色调反差", "土体")),
    ("morph:植被隐蔽", ("植被覆盖", "隐蔽", "边界模糊", "边界较弱", "对比度低", "边界不清")),
    ("morph:边界清晰", ("边界清晰", "边界较清", "轮廓明显", "反差明显")),
    ("morph:陡坡陡坎", ("陡坡", "陡坎", "后壁", "谷坡", "高差大", "坡度较陡")),
    ("env:道路", ("道路", "公路", "村道", "路基")),
    ("env:房屋", ("房屋", "建筑", "居民点", "村落", "聚落")),
    ("env:水系", ("水系", "河流", "河谷", "溪流", "沟谷", "河道", "水体")),
    ("env:农田", ("农田", "梯田", "耕地")),
    ("env:无明显设施", ("未见明显人工设施", "无明显人工设施", "未见道路", "未见明显承灾体", "无法辨认")),
    ("cue:InSAR异常", ("相对偏移", "局部异常", "形变异常", "局部偏移", "形变线索")),
    ("cue:InSAR平缓", ("整体平缓", "无明显异常", "偏移较弱", "无明显局部偏移")),
    ("cue:InSAR失相干", ("失相干", "噪点", "相干性低", "有效覆盖低", "覆盖不足")),
    ("cue:光学遮挡", ("云雾", "遮挡", "阴影覆盖", "光学有效像元低", "低有效覆盖")),
)

_HALLUCINATION_PATTERNS = (
    ("hallucination:诱因臆测", ("降雨导致", "暴雨诱发", "降雨诱发", "地震导致", "地震诱发", "强降雨引起")),
    ("hallucination:绝对速率编造", (r"\d+(?:\.\d+)?\s*(?:mm/yr|mm/年|毫米/年|厘米/年|cm/yr)",)),
    ("hallucination:风险定级编造", ("高风险", "极高风险", "中风险", "低风险", "危险等级", "易发性高")),
    ("hallucination:活动性臆测", ("强活动滑坡", "剧烈滑动", "即将失稳", "近期加速滑动")),
)


def parse_structured_answer(text: str, mask_count: int = 0, predicted_pixels: int = 0) -> dict:
    """解析五段式结构化输出，提取判断状态、各字段文本与拒答标记。"""
    raw = str(text or "").strip()
    cleaned = re.sub(r"<bbox>.*?</bbox>|<\|[^>]+\|>|</?think>|</?mask>", "", raw, flags=re.S).strip()

    sections: dict[str, str] = {}
    header_pat = re.compile(r"[\[【]\s*(判断状态|形态部位|周边环境|证据依据|定位区域)\s*[\]】]\s*[:：]?")
    matches = list(header_pat.finditer(cleaned))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        sections[name] = cleaned[start:end].strip()

    format_compliant = all(k in sections and bool(sections[k]) for k in ("判断状态", "形态部位", "周边环境"))
    status_text = sections.get("判断状态", cleaned)

    abstain_text = any(p in status_text for p in _ABSTAIN_PATTERNS) or (
        not sections and any(p in cleaned for p in _ABSTAIN_PATTERNS)
    )
    negative_text = (not abstain_text) and any(p in status_text for p in _NEGATIVE_PATTERNS)
    positive_text = (not abstain_text) and (not negative_text) and (
        any(p in status_text for p in _POSITIVE_PATTERNS) or mask_count > 0
    )

    # 严格拒答：文字声明无法判断/证据不足，且未强行输出滑坡分割掩码
    predicted_abstain_clean = bool(abstain_text and predicted_pixels == 0 and mask_count == 0)
    return {
        "cleaned_text": cleaned,
        "sections": sections,
        "format_compliant": format_compliant,
        "abstain_text": abstain_text,
        "predicted_abstain": predicted_abstain_clean,
        "abstain_with_mask_conflict": bool(abstain_text and (predicted_pixels > 0 or mask_count > 0)),
        "predicted_negative": bool(negative_text),
        "predicted_positive_text": bool(positive_text),
    }


def _has_negation_before(text: str, phrase: str) -> bool:
    idx = text.find(phrase)
    if idx < 0:
        return False
    prefix = text[max(0, idx - 6) : idx]
    return any(neg in prefix for neg in ("未见", "无明显", "没有", "不含", "禁止", "不得", "不推测", "非"))


def extract_canonical_facts_from_text(text: str, parsed: dict | None = None) -> tuple[set[str], list[str]]:
    """将中文解译文本归一化为可比对的原子事实集合，并检测越界地学幻觉。"""
    p = parsed or parse_structured_answer(text)
    full_text = p["cleaned_text"]
    sec = p["sections"]
    body_text = " ".join(
        sec.get(k, "") for k in ("判断状态", "形态部位", "周边环境", "证据依据") if sec.get(k)
    ) or full_text

    facts: set[str] = set()
    if p["abstain_text"]:
        facts.add("status:abstain")
    elif p["predicted_negative"]:
        facts.add("status:negative")
    elif p["predicted_positive_text"]:
        facts.add("status:positive")

    # 九宫格位置
    morph_text = sec.get("形态部位", body_text)
    for canonical, aliases in _POS_ALIASES:
        if any(a in morph_text for a in aliases):
            facts.add(f"pos:{canonical}")
            break

    # 词表原子事实（环境类需检查是否被否定）
    for tag, keywords in _FACT_LEXICON:
        scope = sec.get("周边环境", body_text) if tag.startswith("env:") else body_text
        for kw in keywords:
            if kw in scope:
                if tag in ("env:道路", "env:房屋", "env:水系", "env:农田") and _has_negation_before(scope, kw):
                    continue
                facts.add(tag)
                break

    # 越界地学幻觉直接计为幻觉假阳性
    hallucinations: list[str] = []
    for h_tag, patterns in _HALLUCINATION_PATTERNS:
        for pat in patterns:
            m = re.search(pat, body_text, flags=re.IGNORECASE)
            if m and not _has_negation_before(body_text, m.group(0)):
                hallucinations.append(h_tag)
                facts.add(h_tag)
                break
    return facts, hallucinations


def extract_gt_canonical_facts(sample: dict) -> set[str]:
    """从校准后的 benchmark 样本提取标准原子事实集合。"""
    gt_facts = sample.get("gt_facts") or {}
    morph_text = "；".join(gt_facts.get("morphology") or [])
    env_text = "；".join(gt_facts.get("environment") or [])
    notes = str(sample.get("calibration_notes", ""))

    if sample.get("should_abstain"):
        status_line = "无法判断（证据不足）"
    elif sample.get("is_negative"):
        status_line = "可判断：未检测到滑坡"
    else:
        status_line = "可判断：检测到滑坡"

    synth = f"[判断状态] {status_line}\n[形态部位] {morph_text}\n[周边环境] {env_text}\n[证据依据] {notes}"
    facts, _ = extract_canonical_facts_from_text(synth)
    # 真值中不计入 hallucination:* 标签
    return {f for f in facts if not f.startswith("hallucination:")}


def score_atomic_facts(pred_facts: set[str], gt_facts: set[str]) -> dict:
    """计算单样本原子事实 Precision / Recall / F1。"""
    matched = sorted(pred_facts & gt_facts)
    missed = sorted(gt_facts - pred_facts)
    extra = sorted(pred_facts - gt_facts)
    tp = len(matched)
    fp = len(extra)
    fn = len(missed)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "fact_tp": tp,
        "fact_fp": fp,
        "fact_fn": fn,
        "fact_precision": round(precision, 4),
        "fact_recall": round(recall, 4),
        "fact_f1": round(f1, 4),
        "matched_facts": matched,
        "missed_facts": missed,
        "extra_facts": extra,
    }


def _agg_mean_median(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "n": int(len(values)),
    }


def evaluate_prediction_cache(
    benchmark_samples: list[dict],
    pred_records: list[dict],
    output_summary_path: Path | None = None,
) -> dict:
    """缓存优先统一评测：严格只用分场景 mIoU/F1（禁边缘指标）+ Fact P/R/F1 + Abstention F1。"""
    pred_by_id = {r["id"]: r for r in pred_records}
    per_sample: list[dict] = []

    abs_tp = abs_fp = abs_fn = abs_tn = 0

    for sample in benchmark_samples:
        sid = sample["id"]
        if sid not in pred_by_id:
            raise ValueError(f"预测缓存缺少样本: {sid}")
        pred = pred_by_id[sid]

        mask_path = Path(pred["pred_mask_path"])
        if not mask_path.is_absolute():
            mask_path = ROOT / mask_path
        pred_mask = np.asarray(Image.open(mask_path)) > 0

        truth_path = Path(sample["mask"])
        if not truth_path.is_absolute():
            truth_path = ROOT / truth_path
        valid_path = Path(sample["valid"])
        if not valid_path.is_absolute():
            valid_path = ROOT / valid_path
        truth_mask = np.asarray(Image.open(truth_path)) > 0
        valid_mask = np.asarray(Image.open(valid_path)) > 0

        seg = score(pred_mask, truth_mask, valid_mask)
        # 统一以 f1 字段命名（与 score()['dice'] 数值完全一致：2*TP/(2*TP+FP+FN)）
        seg_f1 = float(seg["dice"])
        seg_iou = float(seg["iou"])

        parsed = parse_structured_answer(
            pred.get("raw_answer") or pred.get("answer", ""),
            mask_count=int(pred.get("mask_count", 0)),
            predicted_pixels=int(seg["predicted_pixels"]),
        )
        pred_facts, hallucinations = extract_canonical_facts_from_text(
            pred.get("raw_answer") or pred.get("answer", ""), parsed=parsed
        )
        gt_facts = extract_gt_canonical_facts(sample)
        fact_scores = score_atomic_facts(pred_facts, gt_facts)

        should_abstain = bool(sample.get("should_abstain", False))
        pred_abstain = bool(parsed["predicted_abstain"])
        if should_abstain and pred_abstain:
            abs_tp += 1
        elif (not should_abstain) and pred_abstain:
            abs_fp += 1
        elif should_abstain and (not pred_abstain):
            abs_fn += 1
        else:
            abs_tn += 1

        per_sample.append(
            {
                "id": sid,
                "region_id": sample.get("region_id", ""),
                "scene_type": sample.get("scene_type", "unknown"),
                "is_negative": bool(sample.get("is_negative", False)),
                "should_abstain": should_abstain,
                "predicted_abstain": pred_abstain,
                "abstain_text": bool(parsed["abstain_text"]),
                "abstain_with_mask_conflict": bool(parsed["abstain_with_mask_conflict"]),
                "iou": round(seg_iou, 4),
                "f1": round(seg_f1, 4),
                "predicted_pixels": int(seg["predicted_pixels"]),
                "true_pixels": int(seg["true_pixels"]),
                "false_positive_image": bool(seg["false_positive_image"]),
                "format_compliant": bool(parsed["format_compliant"]),
                "prompt_tokens": int(pred.get("prompt_tokens", 0)),
                "generated_tokens": int(pred.get("generated_tokens", 0)),
                "seconds": round(float(pred.get("seconds", 0.0)), 3),
                "hallucinations": hallucinations,
                "hallucination_count": len(hallucinations),
                **fact_scores,
            }
        )

    abs_p = abs_tp / (abs_tp + abs_fp) if (abs_tp + abs_fp) > 0 else 0.0
    abs_r = abs_tp / (abs_tp + abs_fn) if (abs_tp + abs_fn) > 0 else 0.0
    abs_f1 = 2 * abs_p * abs_r / (abs_p + abs_r) if (abs_p + abs_r) > 0 else 0.0

    # 分场景分割指标（严格仅 mIoU 与 F1，严禁边缘检测指标）
    groups = {
        "overall_non_abstain": [r for r in per_sample if not r["should_abstain"]],
        "positive_only": [r for r in per_sample if (not r["should_abstain"]) and (not r["is_negative"])],
        "regular": [r for r in per_sample if r["scene_type"] == "regular"],
        "hidden_conflict": [r for r in per_sample if r["scene_type"] == "hidden_conflict"],
        "negative_confusion": [r for r in per_sample if r["scene_type"] == "negative_confusion"],
    }
    segmentation: dict[str, dict] = {}
    for gname, items in groups.items():
        seg_block = {
            "n": len(items),
            "mIoU": _agg_mean_median([r["iou"] for r in items]),
            "F1": _agg_mean_median([r["f1"] for r in items]),
        }
        if gname == "negative_confusion" and items:
            seg_block["background_fp_rate"] = round(
                sum(r["false_positive_image"] for r in items) / len(items), 4
            )
        segmentation[gname] = seg_block

    reasoning = {
        "n": len(per_sample),
        "fact_precision": _agg_mean_median([r["fact_precision"] for r in per_sample]),
        "fact_recall": _agg_mean_median([r["fact_recall"] for r in per_sample]),
        "fact_f1": _agg_mean_median([r["fact_f1"] for r in per_sample]),
        "abstention": {
            "tp": abs_tp,
            "fp": abs_fp,
            "fn": abs_fn,
            "tn": abs_tn,
            "precision": round(abs_p, 4),
            "recall": round(abs_r, 4),
            "f1": round(abs_f1, 4),
        },
        "hallucination_sample_rate": round(
            sum(r["hallucination_count"] > 0 for r in per_sample) / max(1, len(per_sample)), 4
        ),
        "abstain_mask_conflict_count": sum(r["abstain_with_mask_conflict"] for r in per_sample),
    }

    confound_diagnostics = {
        "format_compliant_rate": round(
            sum(r["format_compliant"] for r in per_sample) / max(1, len(per_sample)), 4
        ),
        "prompt_tokens": _agg_mean_median([float(r["prompt_tokens"]) for r in per_sample]),
        "generated_tokens": _agg_mean_median([float(r["generated_tokens"]) for r in per_sample]),
        "mean_seconds": round(float(np.mean([r["seconds"] for r in per_sample])), 3) if per_sample else 0.0,
    }

    summary = {
        "metric_policy": "segmentation_strictly_mIoU_and_F1_only_no_edge_metrics",
        "n_total": len(per_sample),
        "segmentation": segmentation,
        "reasoning": reasoning,
        "confound_diagnostics": confound_diagnostics,
        "per_sample": per_sample,
    }
    if output_summary_path is not None:
        write_json(output_summary_path, summary)
    return summary
