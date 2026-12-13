import cv2
import numpy as np

from backend.schemas import SampleRecord


def assess(
    sample: SampleRecord,
    binary: np.ndarray,
    valid: np.ndarray,
    prediction: np.ndarray | None = None,
    max_fragments: int = 100,
) -> None:
    active = binary & valid
    sample.fraction = float(active.sum() / max(1, valid.sum()))
    flags = []
    if sample.original_missing and not sample.revision:
        flags.append("缺少掩码")
    elif not active.any():
        flags.append("空掩码")
    elif sample.fraction > 0.85 or sample.fraction < 0.0005:
        flags.append("面积异常")
    if cv2.connectedComponents(active.astype(np.uint8))[0] - 1 > max_fragments:
        flags.append("碎片过多")
    if prediction is not None:
        candidate = prediction & valid
        intersection = np.count_nonzero(candidate & active)
        union = np.count_nonzero(candidate | active)
        if union and intersection / union < 0.5:
            flags.append("模型与原标注不一致")
    sample.quality_flags = flags + sample.image_flags
    sample.mask_quality_score = (
        0 if not active.any() else max(0, round(1 - 0.55 * len(flags), 2))
    )
    prioritize(sample)


def prioritize(sample: SampleRecord) -> None:
    if (
        sample.quality_flags
        or sample.replaced_from_raw
        or sample.candidate
        or any("无对比度" in w for w in sample.warnings)
    ):
        sample.needs_review_priority = 1
    elif sample.review.scene == "hidden_conflict":
        sample.needs_review_priority = 2
    elif (
        sample.text_warning
        or sample.assessment.get("differences")
        or sample.assessment.get("proposal", {}).get("differences")
    ):
        sample.needs_review_priority = 3
    else:
        sample.needs_review_priority = 4
