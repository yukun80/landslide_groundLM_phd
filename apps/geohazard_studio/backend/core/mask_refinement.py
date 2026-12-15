"""原图只读。精修缓存与点框编辑候选分开，整图确认时只写入选中的实例。"""

import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend import db
from backend.core import local_runtime, numbering
from backend.core.instance_engine import (
    extract,
    finish_edit,
    source_signature,
    variants,
)
from backend.core.quality_triage import pending_mask
from backend.core.raster_engine import instance_pixels, observed
from backend.core.sam2_service import sam
from backend.schemas import Instance, Prompt, SampleRecord, operator_name
from backend.settings import WORK, digest, profile, write_bytes


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int
    revision: int
    instance_id: int | None = None
    simulate: bool = False


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    version: int
    revision: int
    key: str = Field("", pattern="^([0-9a-f]{64})?$")
    accept: list[int] = Field(default_factory=list)
    reviewer: str = Field(default="", max_length=80)


def identity(simulate: bool) -> str:
    if simulate:
        if not profile:
            raise ValueError("模拟精修仅限隔离测试")
        return "simulation"
    path = Path(os.getenv("SAM2_CHECKPOINT", ""))
    if not path.is_file():
        raise ValueError("请配置 SAM2_CHECKPOINT，仍可手动核对")
    return digest(
        f"points-box-2:{path}:{path.stat().st_mtime_ns}:{os.getenv('SAM2_CONFIG', '')}"
    )


def check(s, request):
    if (s.version, s.revision) != (request.version, request.revision):
        raise ValueError("记录已变化，请刷新后再核对")
    # 显式保留只记录对当前掩膜的确认，未采用的候选必须原样保留。
    if s.candidate and (isinstance(request, Request) or request.accept):
        raise ValueError("请先采用或取消已有交互候选")
    if db.mask_state(s) in ("blocked", "confirmed") or pending_mask(s):
        raise ValueError("当前图像已确认、未完成处置或缺失掩膜")
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件已变化，请核对原图和掩膜")


def eligible_instances(s):
    frozen = {
        v.hazard_type
        for v in variants(s)
        if v.reviewed_hash or v.review.status in ("Approved", "Abstain", "Rejected")
    }
    return [
        o
        for o in s.working_instances
        if o.label != "hard_negative" and o.label not in frozen
    ]


def cached(s: SampleRecord):
    key = s.refinement.get("key")
    if not key:
        return {}
    try:
        data = (WORK / "cache" / f"refine-{key}.json").read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("精修建议文件缺失，请重新生成或保留当前掩膜") from exc
    if digest(data) != key:
        raise ValueError("精修缓存损坏，请重新生成")
    result = json.loads(data)
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("items"), list)
        or not result["items"]
    ):
        raise ValueError("精修缓存缺少实例")
    if not result.get("model") or result["model"] != s.refinement.get("model"):
        raise ValueError("精修模型记录不一致")
    if (result.get("id"), result.get("revision"), result.get("source")) != (
        s.id,
        s.revision,
        s.source_signature,
    ):
        raise ValueError("精修建议已过期")
    objects = {o.instance_id: o for o in s.working_instances}
    seen = set()
    for row in result["items"]:
        if not isinstance(row, dict) or type(row.get("instance_id")) is not int:
            raise ValueError("精修缓存缺少实例编号")
        n = row["instance_id"]
        if n not in objects or n in seen or row.get("label") != objects[n].label:
            raise ValueError("精修缓存实例重复或类别错误")
        seen.add(n)
        if row.get("risk") not in ("high", "medium", "low") or not isinstance(
            row.get("reason"), str
        ):
            raise ValueError("精修缓存缺少风险或判定信息")
        if row.get("proposal") is not None:
            proposal = Instance.model_validate(row["proposal"])
            if (
                proposal.instance_id != n
                or proposal.label != objects[n].label
                or proposal.source != "sam2"
                or not proposal.polygon
                or proposal.area_px <= 0
            ):
                raise ValueError("精修缓存不匹配原实例")
        elif not row["reason"]:
            raise ValueError("精修缓存缺少建议及原因")
    return result


def decision(s, model):
    state = db.mask_state(s)
    if state in ("blocked", "confirmed"):
        return state
    if s.revision or s.candidate or not eligible_instances(s):
        return "manual"
    if s.refinement.get("model") == model and s.refinement.get("complete"):
        try:
            if source_signature(s) == s.source_signature and {
                o.instance_id for o in eligible_instances(s)
            } <= {r["instance_id"] for r in cached(s).get("items", [])}:
                return "reused"
        except (OSError, ValueError):
            pass
    return "refine"


def preview(ids, simulate):
    model = identity(simulate)
    counts = Counter()
    instances = 0
    for sid in ids:
        s = db.get(sid)
        reason = decision(s, model)
        counts[reason] += 1
        if reason == "refine":
            instances += len(eligible_instances(s))
    return {"counts": dict(counts), "targets": instances}


def prompts(s, obj, binary, occupied, valid, method):
    x, y, u, v = obj.bbox
    dx, dy = max(2, round((u - x) * 0.1)), max(2, round((v - y) * 0.1))
    box = max(0, x - dx), max(0, y - dy), min(s.width, u + dx), min(s.height, v + dy)
    prompt = Prompt(id=s.id, box=box)
    if method == "box":
        return prompt, None
    # 边缘补零只用于找内部点，裁切边界不作为负点。
    inner = binary[y:v, x:u].astype("uint8")
    depth = cv2.distanceTransform(np.pad(inner, 1), cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    for i in range(3):
        py, px = np.unravel_index(depth.argmax(), depth.shape)
        radius = depth[py, px]
        if radius <= 0 or (i and radius < 2):
            break
        prompt.points.append((int(x + px), int(y + py), 1))
        cv2.circle(
            depth,
            (int(px), int(py)),
            max(3, int(max(u - x, v - y) * 0.28), int(radius * 2)),
            0,
            -1,
        )
    # 只在框内且位于原外接框之外的可信背景选点。
    left, top, right, bottom = box
    bg = (valid & ~occupied)[top:bottom, left:right].copy()
    bg[y - top : v - top, x - left : u - left] = False
    distance = cv2.distanceTransform(np.pad(bg.astype("uint8"), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ].copy()
    for _ in range(2):
        py, px = np.unravel_index(distance.argmax(), distance.shape)
        if distance[py, px] < 2:
            break
        prompt.points.append((int(left + px), int(top + py), 0))
        cv2.circle(distance, (int(px), int(py)), max(4, max(u - x, v - y) // 2), 0, -1)
    prior = None
    if method == "soft":
        small = cv2.resize(
            binary.astype("float32"), (256, 256), interpolation=cv2.INTER_AREA
        )
        prior = (cv2.GaussianBlur(small, (5, 5), 1) * 6 - 3)[None]
    return prompt, prior


def suggest(s, obj, binary, occupied, valid, method="points", simulate=False):
    row = {
        "instance_id": obj.instance_id,
        "label": obj.label,
        "before": int(binary.sum()),
        "risk": "high",
    }
    if row["before"] <= 16:
        return {**row, "reason": "极小区域，保留并复核"}
    prompt, prior = prompts(s, obj, binary, occupied, valid, method)
    if simulate:
        masks = [
            cv2.dilate(binary.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
        ]
        scores = [0.95]
    else:
        result = sam.predict(s, prompt, for_refinement=True, prior=prior)
        masks, scores = result["masks"], result["scores"]
    others = occupied & ~binary
    reason = "候选为空或丢失内部点"
    for i in np.argsort(scores)[::-1]:
        pixels = masks[i] & valid
        if (
            not pixels.any()
            or not np.isfinite(scores[i])
            or any(bool(pixels[y, x]) != bool(label) for x, y, label in prompt.points)
        ):
            continue
        count, components = cv2.connectedComponents(pixels.astype("uint8"))
        # 去掉与原实例完全无交集的孤立预测，保留所有与原标注相交的部分。
        if count > 2:
            hits = np.bincount(components[binary], minlength=count) > 0
            hits[0] = False
            pixels = hits[components]
        if np.any(pixels & others):
            reason = "与其他标注重叠，保留并复核"
            continue
        area = int(pixels.sum())
        overlap = float(
            np.count_nonzero(binary & pixels) / np.count_nonzero(binary | pixels)
        )
        if overlap == 0:
            continue
        score = float(np.clip(scores[i], 0, 1))
        ratio = area / row["before"]
        main_area = int(np.bincount(components[pixels]).max())
        risk = "low"
        warnings = []
        if main_area < 0.9 * area:
            warnings.append("明显分裂")
        if overlap < 0.5 or not 0.5 <= ratio <= 1.5:
            warnings.append("范围变化大")
        if score < 0.5:
            warnings.append("模型结果不稳定")
        if warnings:
            risk = "high"
        elif overlap < 0.9 or score < 0.8 or main_area < area:
            risk = "medium"
        new = extract(pixels, "sam2", obj.instance_id, merge=True, confidence=score)[0]
        new.label = obj.label
        new.replaced_from_raw = obj.replaced_from_raw
        return {
            **row,
            "after": area,
            "iou": round(overlap, 4),
            "risk": risk,
            "proposal": new.model_dump() if overlap < 1 else None,
            "reason": "未改变" if overlap == 1 else "、".join(warnings),
        }
    return {**row, "reason": reason, "conflict": reason.startswith("与其他标注重叠")}


def generate(s, request: Request, job=""):
    check(s, request)
    model = identity(request.simulate)
    objects = eligible_instances(s)
    if request.instance_id is not None:
        objects = [o for o in objects if o.instance_id == request.instance_id]
    if not objects:
        raise ValueError("没有可精修的实例，请先检查标注和核验状态")
    valid = observed(s)
    occupied = instance_pixels(s, s.working_instances)
    rows = {}
    if s.refinement.get("model") == model:
        try:
            rows = {r["instance_id"]: r for r in cached(s).get("items", [])}
        except (ValueError, OSError):
            pass
    with local_runtime.segmentation_slot():
        for o in objects:
            if o.instance_id not in rows:
                binary = instance_pixels(s, [o]) & valid
                rows[o.instance_id] = suggest(
                    s, o, binary, occupied, valid, simulate=request.simulate
                )
    check(s, request)
    owner = np.zeros(valid.shape, dtype=np.int32)
    for row in rows.values():
        if not row.get("proposal"):
            continue
        pixels = instance_pixels(s, [Instance.model_validate(row["proposal"])])
        other_ids = np.unique(owner[pixels])
        for other_id in other_ids[other_ids > 0]:
            for conflict in [row, rows[int(other_id)]]:
                conflict.update(
                    risk="high", reason="建议间重叠，请分别核对", conflict=True
                )
        owner[pixels] = row["instance_id"]
    levels = ["high", "medium", "low"]
    risk = min((r["risk"] for r in rows.values()), key=levels.index)
    report = {
        "id": s.id,
        "revision": s.revision,
        "model": model,
        "source": s.source_signature,
        "items": list(rows.values()),
    }
    content = json.dumps(report, allow_nan=False, separators=(",", ":")).encode()
    key = digest(content)
    write_bytes(WORK / "cache" / f"refine-{key}.json", content)
    if s.refinement.get("key") != key:
        s.refinement = {
            "key": key,
            "risk": risk,
            "model": model,
            "complete": all(o.instance_id in rows for o in eligible_instances(s)),
        }
        db.save(s, "refinement", {"job": job, **s.refinement})
    return report


def step(s, job, simulate):
    reason = decision(s, identity(simulate))
    if reason != "refine":
        return reason
    try:
        generate(
            s, Request(revision=s.revision, version=s.version, simulate=simulate), job
        )
        return s.refinement["risk"]
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        if db.get(s.id).version == s.version and not s.refinement.get("key"):
            s.refinement = {"risk": "failed"}
            db.save(s, "refinement_failed", {"job": job, "error": str(exc)[:200]})
        raise


def replacements(s, selected, report):
    """预览和逐图落盘共用相同的合并、保留区和实例保护检查。"""
    previous = s.refinement
    if selected:
        if not report or report["model"] != previous["model"]:
            raise ValueError("请重新生成精修建议")
        if report["model"] == "simulation" and not profile:
            raise ValueError("测试建议仅限隔离测试")
        choices = {
            row["instance_id"]: Instance.model_validate(row["proposal"])
            for row in report["items"]
            if row.get("proposal")
        }
        allowed = {o.instance_id for o in eligible_instances(s)}
        if not selected <= choices.keys() or not selected <= allowed:
            raise ValueError("不可采用未生成、未变化或已核验的实例")
        occupied = instance_pixels(
            s, [o for o in s.working_instances if o.instance_id not in selected]
        )
        for obj in s.working_instances:
            if obj.instance_id not in selected:
                continue
            proposed = choices[obj.instance_id]
            if proposed.instance_id != obj.instance_id or proposed.source != "sam2":
                raise ValueError("实例编号或建议来源异常")
            pixels = instance_pixels(s, [proposed])
            if (
                obj.label != proposed.label
                or not pixels.any()
                or (pixels & occupied).any()
            ):
                raise ValueError("候选冲突，请减少勾选或手动调整")
            if proposed.area_px != int(pixels.sum()) or np.array_equal(
                pixels, instance_pixels(s, [obj])
            ):
                raise ValueError("建议面积错误或无实际变化")
            occupied |= pixels
        return choices
    return {}


def confirm(s, change: Decision, *, batch_detail=None, receipt=None):
    check(s, change)
    if s.refinement.get("key", "") != change.key:
        raise ValueError("精修建议已变化，请刷新核对")
    selected = set(change.accept)
    previous = s.refinement.copy()
    labels = numbering.labels(s)
    before = {v.hazard_type: v.mask_revision_hash for v in variants(s)}
    if selected:
        choices = replacements(s, selected, cached(s))
        references = numbering.old_references(s)
        if previous["model"] == "simulation":
            s.simulated = True
        s.working_instances = [
            choices[o.instance_id] if o.instance_id in selected else o
            for o in s.working_instances
        ]
        finish_edit(s, "refine", references)
    s.mask_confirmation = {
        "revision": s.revision,
        "reviewer": operator_name(change.reviewer),
        "confirmed_at": datetime.now(UTC).isoformat(),
        "decision": "refine" if selected else "keep",
        "instances": sorted(selected),
        "model": previous.get("model", ""),
    }
    s.refinement = {}
    if source_signature(s) != s.source_signature:
        raise ValueError("源文件在确认时变化，请重新核对")
    db.save(
        s,
        "mask" if selected else "mask_confirm",
        {
            **s.mask_confirmation,
            "after_version": s.version + 1,
            "prior_suggestion": previous if not selected else {},
            "selected_labels": [labels[i] for i in sorted(selected)],
            **(batch_detail or {}),
            "action": "refine" if selected else "keep",
            "affected_hazards": [
                v.hazard_type
                for v in variants(s)
                if before.get(v.hazard_type) != v.mask_revision_hash
            ],
            "previous": before,
            "key": change.key,
            "editor": operator_name(change.reviewer),
        },
        receipt=receipt,
    )
    return s


def withdraw_keep(s, version):
    if (
        s.version != version
        or s.mask_confirmation.get("decision") != "keep"
        or s.mask_confirmation.get("revision") != s.revision
        or source_signature(s) != s.source_signature
    ):
        raise ValueError("当前掩膜或源文件已变化，不能撤回确认")
    last = db.audit(s.id)[-1]
    detail = last["detail"]
    if (
        last["action"] != "mask_confirm"
        or detail.get("after_version") != version
        or detail.get("confirmed_at") != s.mask_confirmation["confirmed_at"]
    ):
        raise ValueError("有后续操作或缺少历史依据，不能撤回确认")
    s.mask_confirmation = {}
    s.refinement = detail.get("prior_suggestion", {})
    try:
        cached(s)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        s.refinement = {}
    db.save(
        s,
        "mask_unconfirm",
        {
            "job": detail.get("job"),
            "seq": detail.get("seq"),
            "action": "withdraw_keep",
            "reviewer": operator_name(""),
        },
    )
    return s
