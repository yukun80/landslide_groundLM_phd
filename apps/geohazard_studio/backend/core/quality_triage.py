"""图像质量仅用于安排复核，不自动删除或判为负例。"""

from collections import Counter

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend.core.instance_engine import invalidate_all
from backend.core.raster_engine import legacy_mask, observed, optical
from backend.schemas import Disposition, SampleRecord
from backend.settings import digest

BLOCKED = {"quarantined", "excluded_invalid"}


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    min_size: int = Field(16, ge=1)
    min_valid: float = Field(0.5, ge=0, le=1)
    max_dominance: float = Field(0.995, gt=0, le=1)
    min_blur: float = Field(40, ge=0)
    max_noise: float = Field(0.24, ge=0, le=1)
    impulse_delta: int = Field(48, ge=1, le=255)
    max_stripe: float = Field(35, ge=0)
    min_mask: float = Field(0.0005, ge=0, le=1)
    max_mask: float = Field(0.85, ge=0, le=1)
    max_fragments: int = Field(100, gt=0)


class Decision(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    ids: list[str] = Field(min_length=1, max_length=500)
    status: Disposition
    reason: str = Field(min_length=1, max_length=160)
    reviewer: str = Field(min_length=1, max_length=80)
    versions: dict[str, int] = {}


def unreadable(s: SampleRecord, reason: str) -> SampleRecord:
    flag = (
        "high_nodata"
        if "有效区为空" in reason or "无有效像素" in reason
        else "corrupted"
    )
    s.quality_checked = True
    s.quality_metrics = {"readable": False, "valid_ratio": 0}
    s.image_flags = s.quality_flags = [flag]
    s.triage_status = "quarantined"
    s.warnings.append(reason[:200])
    s.mask_revision_hash = digest(s.id + flag)
    s.source_mask_path = s.paths.get("mask")
    s.mask_quality_score = 0
    return s


def inspect(s: SampleRecord) -> None:
    if s.quality_checked:
        return
    t = Thresholds.model_validate(s.thresholds)
    valid = observed(s)
    rgb = optical(s)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    interior = cv2.erode(valid.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
    if not interior.any():
        interior = valid
    blur = float(cv2.Laplacian(gray, cv2.CV_32F)[interior].var()) if valid.any() else 0
    residual = rgb.astype("int16") - cv2.medianBlur(rgb, 3)
    impulse = (residual > t.impulse_delta).all(axis=2) | (
        residual < -t.impulse_delta
    ).all(axis=2)
    noise = float(impulse[interior].mean()) if valid.any() else 0
    # 小窗口的独立纹理容易产生很大的局部差值，另测跨行列的一致性。
    stripe = max(
        float(np.std(np.diff(gray.mean(axis=a)))) if gray.shape[1 - a] > 1 else 0
        for a in (0, 1)
    )
    dominance = max(np.bincount(gray[valid], minlength=256)) / max(1, valid.sum())
    flags = list(s.image_flags)
    if min(gray.shape) < t.min_size:
        flags.append("too_small")
    if valid.mean() < t.min_valid:
        flags.append("high_nodata")
    if dominance >= t.max_dominance:
        flags.append("uniform")
    if blur < t.min_blur:
        flags.append("blurry")
    if noise > t.max_noise:
        flags.append("noisy")
    if stripe > t.max_stripe:
        flags.append("striped")
    raw_fraction = None
    fragments = 0
    if not s.original_missing:
        raw = legacy_mask(s.model_copy(update={"revision": 0}))
        raw_fraction = float(raw.sum() / max(1, valid.sum()))
        fragments = cv2.connectedComponents(raw.astype("uint8"))[0] - 1
        if not raw_fraction:
            flags.append("non_target_suspected")
        if raw_fraction and not t.min_mask <= raw_fraction <= t.max_mask:
            flags.append("mask_area")
        if fragments > t.max_fragments:
            flags.append("fragmented")
    s.quality_metrics = {
        "readable": True,
        "valid_ratio": float(valid.mean()),
        "blur_score": round(blur, 3),
        "noise_score": round(noise, 5),
        "stripe_score": round(stripe, 3),
        "dominance": float(dominance),
        "raw_fraction": raw_fraction,
        "fragments": fragments,
    }
    s.quality_checked = True
    s.image_flags = flags
    s.quality_flags = list(dict.fromkeys(s.quality_flags + flags))
    if flags and not s.quality_reason:
        s.triage_status = "quarantined"


def pending_mask(s: SampleRecord) -> bool:
    return (
        s.original_missing and not s.working_instances and s.triage_status == "active"
    )


def eligible(s: SampleRecord) -> bool:
    return s.triage_status not in BLOCKED and not pending_mask(s)


def decide(s: SampleRecord, decision: Decision) -> None:
    status = decision.status
    if s.version != decision.versions.get(s.id, s.version):
        raise ValueError("样本已变化，请刷新隔离区")
    if status not in BLOCKED and not s.quality_metrics.get("readable", True):
        raise ValueError("无法读取图像，只能留在隔离区或排除")
    if status == "valid_negative" and any(
        o.label != "hard_negative" for o in s.working_instances
    ):
        raise ValueError("仍有灾害实例，请先核对并清空正例")
    if status == s.triage_status:
        s.quality_reason = decision.reason
        return
    s.refinement = {}
    s.mask_confirmation = {}
    invalidate_all(s)
    if status == "excluded_invalid":
        s.derived.pop("rag_case_sync", None)
        for state in s.hazard_states.values():
            state["derived"].pop("rag_case_sync", None)
    s.triage_status = status
    s.quality_reason = decision.reason
    for review in [s.review, *[state["review"] for state in s.hazard_states.values()]]:
        scene = {
            "valid_negative": "negative_confusion",
            "abstain_quality": "evidence_insufficient",
        }.get(status, "regular")
        if isinstance(review, dict):
            review["scene"] = scene
        else:
            review.scene = scene


def report(samples: list[SampleRecord]) -> dict:
    excluded = [s for s in samples if s.triage_status == "excluded_invalid"]
    return {
        "total_images": len(samples),
        "excluded": len(excluded),
        "reasons": dict(Counter(s.quality_reason for s in excluded)),
        "quarantined": sum(s.triage_status == "quarantined" for s in samples),
        "pending_mask": sum(pending_mask(s) for s in samples),
        "valid_negative": sum(s.triage_status == "valid_negative" for s in samples),
        "abstain_quality": sum(s.triage_status == "abstain_quality" for s in samples),
    }
