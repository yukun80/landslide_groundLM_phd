import base64
import io
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from rasterio.features import shapes
from shapely.geometry import Polygon

from backend.core import numbering
from backend.core.hazard_taxonomy import require
from backend.core.mask_quality import assess
from backend.core.raster_engine import (
    instance_pixels,
    legacy_mask,
    mask,
    mask_path,
    observed,
    optical,
    perceptual_hash,
    png,
    read,
)
from backend.schemas import Derived, Edit, Instance, SampleRecord
from backend.settings import WORK, digest, write_json


def extract(
    binary: np.ndarray,
    source: Literal["raw", "manual", "sam2", "auto_model"],
    start: int = 1,
    minimum_area_px: int = 1,
    merge: bool = False,
    confidence: float | None = None,
) -> list[Instance]:
    if not binary.any():
        return []
    if merge:
        labels = binary.astype(np.int32)
    else:
        _, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    sizes = np.bincount(labels.ravel())
    parts = {}
    for geometry, value in shapes(labels, mask=binary, connectivity=4):
        index = int(value)
        if sizes[index] >= minimum_area_px:
            parts.setdefault(index, []).append(geometry["coordinates"])
    instances = []
    for index, polygons in sorted(parts.items()):
        coords = np.array([p for poly in polygons for p in poly[0]])
        instances.append(
            Instance(
                instance_id=start + len(instances),
                source=source,
                polygon=polygons,
                bbox=(*coords.min(axis=0), *coords.max(axis=0)),
                area_px=int(sizes[index]),
                confidence=confidence,
            )
        )
    return instances


# 同一影像共享实例历史。派生数据只跟随本灾种的几何变化。
STATE_FIELDS = {
    "review",
    "numbering_mode",
    "answer_numbers",
    "derived",
    "reviewed_hash",
    "provider",
    "model_recipe",
    "assessment",
    "manual_text",
    "generation_job",
    "text_pipeline_mode",
    "text_warning",
    "atomic_evidence",
    "gate_report",
    "text_schema_version",
    "cited_rules",
    "mask_revision_hash",
    "hazard_revision",
    "fraction",
    "mask_quality_score",
    "quality_flags",
    "prompt_template_id",
    "prompt_template_version",
    "prompt_hash",
    "prompt_components",
}


def targets(s: SampleRecord) -> list[str]:
    return sorted(
        {o.label for o in s.working_instances if o.label != "hard_negative"}
    ) or [s.hazard_type]


def activate(s: SampleRecord, code: str) -> None:
    if code == s.hazard_type:
        return
    require(code)
    s.hazard_states[s.hazard_type] = s.model_dump(include=STATE_FIELDS)
    saved = s.hazard_states.pop(code, {})
    restored = SampleRecord(
        id=s.id, key=s.key, paths=s.paths, source=s.source, split=s.split, **saved
    )
    for field in STATE_FIELDS:
        setattr(s, field, getattr(restored, field))
    s.hazard_type = code
    if not saved:
        s.numbering_mode = "sequential"
        s.hazard_revision = s.revision
        s.mask_revision_hash = geometry_hash(s)
        assess(s, mask(s), observed(s))


def variants(s: SampleRecord):
    for code in targets(s):
        view = s.model_copy(deep=True)
        activate(view, code)
        yield view


def invalidate_all(s: SampleRecord, keep_som: bool = False) -> None:
    current = s.hazard_type
    for code in [current, *s.hazard_states]:
        activate(s, code)
        invalidate(s, keep_som)
    activate(s, current)


def geometry_hash(s: SampleRecord) -> str:
    return digest(
        json.dumps(
            [
                s.unit_id,
                s.replaced_from_raw,
                [
                    obj.model_dump()
                    for obj in s.working_instances
                    if obj.label == s.hazard_type
                ],
            ],
            sort_keys=True,
        )
    )


def source_signature(s: SampleRecord) -> str:
    return digest(
        json.dumps(
            [
                (path, Path(path).stat().st_size, Path(path).stat().st_mtime_ns)
                for path in sorted(s.paths.values())
            ]
        )
    )


def snapshot(s: SampleRecord) -> str:
    return json.dumps(
        {
            "instances": [obj.model_dump() for obj in s.working_instances],
            "replaced": s.replaced_from_raw,
        },
        separators=(",", ":"),
    )


def initial(s: SampleRecord) -> str:
    original = s.model_copy(update={"revision": 0})
    s.source_mask_path = s.paths.get("mask") or (
        None if s.original_missing else str(mask_path(original))
    )
    if not s.footprint:
        s.osm_status = "skipped_no_crs"
    s.source_signature = source_signature(s)
    if not s.phash:
        s.phash = perceptual_hash(optical(s))
    raw = legacy_mask(original)
    if s.class_map:
        data, _ = read(s, "mask")
        if data.ndim != 2:
            raise ValueError("多类别掩码只接受单通道像元编码")
        s.working_instances = []
        if (raw & ~np.isin(data, list(s.class_map))).any():
            s.image_flags.append("unmapped_class")
        for label in sorted(set(s.class_map.values())):
            values = [k for k, v in s.class_map.items() if v == label]
            objects = extract(
                raw & np.isin(data, values), "raw", 1 + len(s.working_instances)
            )
            for obj in objects:
                obj.label = label
            s.working_instances.extend(objects)
    else:
        s.working_instances = extract(raw, "raw")
        for obj in s.working_instances:
            obj.label = s.hazard_type
    s.numbering_mode = "sequential"
    s.highest_instance_id = len(s.working_instances)
    original_state = snapshot(s)
    if s.revision:
        s.working_instances = extract(legacy_mask(s), "manual")
        s.highest_instance_id = max(s.highest_instance_id, len(s.working_instances))
        s.undo = [0]
    elif s.minimum_area_px > 1:
        s.working_instances = [
            o for o in s.working_instances if o.area_px >= s.minimum_area_px
        ]
    s.hazard_types = targets(s)
    if s.hazard_type not in s.hazard_types:
        s.hazard_type = s.hazard_types[0]
    s.hazard_revision = s.revision
    s.mask_revision_hash = geometry_hash(s)
    assess(s, mask(s), observed(s))
    if s.review.answers or s.review.status in ("Approved", "Abstain"):
        s.derived["annotations"] = Derived(
            based_on_mask_hash="", revision=s.revision, stale=True
        )
        s.review.status = "Edit"
    return original_state


def invalidate(s: SampleRecord, keep_som: bool = False) -> None:
    s.assessment = {}
    for name in ("atomic_facts", "som_preview", "annotations"):
        if name != "som_preview" or not keep_som:
            s.derived.setdefault(
                name, Derived(based_on_mask_hash="", revision=s.revision, stale=True)
            )
    for name, ref in s.derived.items():
        if not keep_som or name != "som_preview":
            ref.stale = True
    s.reviewed_hash = ""
    s.review.status = "Edit"
    s.review.abstention_type = None


def from_png(s: SampleRecord, encoded: str) -> np.ndarray:
    data = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "PNG" or im.size != (s.width, s.height):
            raise ValueError("掩码尺寸或格式错误")
        return (np.array(im.convert("L")) > 127) & observed(s)


def store_candidate(
    s: SampleRecord,
    encoded: str,
    source: str,
    confidence: float | None,
    simulated: bool = False,
    *,
    positive_points: list[tuple[int, int]] | None = None,
) -> str:
    binary = from_png(s, encoded)
    obj = {
        "id": s.id,
        "revision": s.revision,
        "mask": base64.b64encode(png(binary.astype(np.uint8) * 255)).decode(),
        "source": source,
        "confidence": confidence,
        "simulated": simulated,
    }
    if positive_points is not None:
        obj.update(
            positive_points=positive_points,
            version=s.version,
            source_signature=s.source_signature,
        )
    key = digest(json.dumps(obj))
    write_json(WORK / "cache" / f"candidate-{key}.json", obj)
    return key


def candidate(s: SampleRecord, key: str) -> dict:
    obj = json.loads((WORK / "cache" / f"candidate-{key}.json").read_text())
    if digest(json.dumps(obj)) != key:
        raise ValueError("候选内容已损坏，请重新生成")
    if (
        obj["id"] != s.id
        or obj["revision"] != s.revision
        or obj.get("version", s.version) != s.version
    ):
        raise ValueError("候选属于其他样本或旧版本")
    return obj


def filter_fragments(
    binary: np.ndarray, obj: dict, minimum_area_px: int, key: str
) -> tuple[np.ndarray, dict]:
    """只处理本次点框候选，预览和保存使用与实例提取相同的八邻域。"""
    if obj["source"] != "sam2" or "positive_points" not in obj:
        raise ValueError("仅交互式 SAM-2 候选可过滤碎片")
    count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    keep = np.bincount(labels.ravel(), minlength=count) >= minimum_area_px
    keep[0] = False
    protected = 0
    for x, y in obj["positive_points"]:
        label = labels[y, x]
        if label and not keep[label]:
            keep[label] = True
            protected += 1
    filtered = keep[labels]
    return filtered, {
        "minimum_area_px": minimum_area_px,
        "before": count - 1,
        "retained": int(keep.sum()),
        "protected": protected,
        "removed_pixels": int(binary.sum() - filtered.sum()),
        "preview_hash": digest(f"{key}:{minimum_area_px}:{digest(filtered.tobytes())}"),
    }


def preview_fragments(s: SampleRecord, key: str, minimum_area_px: int) -> dict:
    obj = candidate(s, key)
    if (
        obj.get("source_signature") != s.source_signature
        or source_signature(s) != s.source_signature
    ):
        raise ValueError("源文件已变化，请重新核对候选")
    binary = from_png(s, obj["mask"])
    filtered, result = filter_fragments(binary, obj, minimum_area_px, key)
    result["mask"] = base64.b64encode(png(filtered.astype(np.uint8) * 255)).decode()
    if result["removed_pixels"]:
        result["removed_mask"] = base64.b64encode(
            png((binary & ~filtered).astype(np.uint8) * 255)
        ).decode()
    return result


def protected_hazards(s: SampleRecord) -> set[str]:
    locked = ("Approved", "Abstain", "Rejected")
    codes = {
        code
        for code, state in s.hazard_states.items()
        if state.get("reviewed_hash") or state.get("review", {}).get("status") in locked
    }
    if s.reviewed_hash or s.review.status in locked:
        codes.add(s.hazard_type)
    return codes


def check_cleanup(s: SampleRecord, labels: set[str]) -> None:
    if s.triage_status != "active" or "corrupted" in s.image_flags:
        raise ValueError("请先完成隔离、负例或质量拒答处置")
    if s.candidate:
        raise ValueError("请先采用或取消已保存的候选")
    if labels & protected_hazards(s):
        raise ValueError("涉及已核验或已拒绝的灾种，请先明确改为修订中并保存")
    if s.source_signature != source_signature(s):
        raise ValueError("源文件已变化，请重新核对")


def apply_edit(s: SampleRecord, edit: Edit, history: dict | None = None) -> dict:
    if edit.revision != s.revision:
        raise ValueError("标注已更新，请刷新")
    if edit.label is not None:
        require(edit.label)
    if "corrupted" in s.image_flags or s.triage_status == "excluded_invalid":
        raise ValueError("不可修改损坏或已排除样本")
    if s.hazard_revision is None:
        s.hazard_revision = s.revision
    action = edit.action
    detail = {}
    references = numbering.old_references(s)
    objects = s.working_instances
    selected = next((o for o in objects if o.instance_id == edit.instance_id), None)
    if action in ("update", "delete", "union", "subtract") and selected is None:
        raise ValueError("请先选择实例")
    if history is not None:
        s.working_instances = [Instance.model_validate(o) for o in history["instances"]]
        s.replaced_from_raw = history["replaced"]
    elif action == "clear":
        s.working_instances = []
        s.replaced_from_raw = False
    elif action == "delete":
        objects.remove(selected)
    elif action == "delete_many":
        ids = set(edit.instance_ids)
        removed = [o for o in objects if o.instance_id in ids]
        if len(removed) != len(ids):
            raise ValueError("勾选的实例已变化，请刷新并重新勾选")
        if len(removed) == len(objects):
            raise ValueError("删除全部实例请使用“清空全部实例”")
        check_cleanup(s, {o.label for o in removed})
        labels = numbering.labels(s)
        detail["instance_ids"] = [o.instance_id for o in removed]
        detail["previous_labels"] = [labels[o.instance_id] for o in removed]
        detail["removed_area_px"] = sum(o.area_px for o in removed)
        s.working_instances = [o for o in objects if o.instance_id not in ids]
    elif action == "update" and edit.label and not edit.polygon:
        selected.label = edit.label
    else:
        source = "manual"
        confidence = None
        if edit.candidate:
            obj = candidate(s, edit.candidate)
            binary = from_png(s, obj["mask"])
            if edit.fragment_min_area_px is not None:
                affected = {edit.label or s.hazard_type}
                if action == "replace":
                    # 整图替换还会更改共享的替换标记，空掩膜也可能已有审核结论。
                    affected.update([s.hazard_type, *s.hazard_states])
                check_cleanup(s, affected)
                binary, info = filter_fragments(
                    binary, obj, edit.fragment_min_area_px, edit.candidate
                )
                if (
                    info["preview_hash"] != edit.preview_hash
                    or obj["source_signature"] != s.source_signature
                ):
                    raise ValueError("候选或过滤条件已变化，请再次预览")
                if not info["retained"]:
                    raise ValueError("过滤后没有可用区域，请降低最小面积或关闭过滤")
                detail["candidate_filter"] = info
            elif action in ("append", "replace") and "positive_points" in obj:
                raise ValueError("请先核对过滤预览")
            source = obj["source"]
            confidence = obj["confidence"]
            if obj["simulated"]:
                s.simulated = True
        elif edit.polygon:
            for part in edit.polygon:
                if (
                    not part
                    or any(len(ring) < 3 for ring in part)
                    or not Polygon(part[0], part[1:]).is_valid
                ):
                    raise ValueError("多边形无效，请检查交叉或重复顶点")
                for ring in part:
                    if ring[-1] != ring[0]:
                        ring.append(ring[0])
            temp = Instance(
                instance_id=0,
                source="manual",
                polygon=edit.polygon,
                bbox=(0, 0, 0, 0),
                area_px=0,
            )
            binary = instance_pixels(s, [temp]) & observed(s)
        else:
            raise ValueError("需要有效的候选或多边形")
        if not binary.any():
            raise ValueError("候选为空，不能替换已有标注")
        if action in ("union", "subtract", "update"):
            previous = instance_pixels(s, [selected])
            if action == "union":
                binary |= previous
            elif action == "subtract":
                binary = previous & ~binary
            new = extract(
                binary, source, selected.instance_id, merge=True, confidence=confidence
            )
            if not new:
                raise ValueError("扣减后为空，请用删除实例")
            new[0].label = edit.label or selected.label
            new[0].replaced_from_raw = selected.replaced_from_raw
            objects[objects.index(selected)] = new[0]
        elif action in ("append", "replace"):
            first = (
                max(
                    s.highest_instance_id or 0,
                    max((o.instance_id for o in objects), default=0),
                )
                + 1
            )
            new = extract(binary, source, first, confidence=confidence)
            s.highest_instance_id = new[-1].instance_id
            for o in new:
                o.label = edit.label or s.hazard_type
                o.replaced_from_raw = action == "replace"
            if action == "replace":
                s.replaced_from_raw = True
                s.working_instances = new
            else:
                objects.extend(new)
        else:
            raise ValueError("操作无效")
    finish_edit(s, action, references)
    return detail


def finish_edit(
    s: SampleRecord, action: str, references: dict[str, dict[int, int]]
) -> None:
    s.refinement = {}
    s.mask_confirmation = {}
    if action == "undo":
        s.undo.pop()
        s.redo.append(s.revision)
    elif action == "redo":
        s.redo.pop()
        s.undo.append(s.revision)
    else:
        s.undo.append(s.revision)
        s.redo = []
    s.revision += 1
    s.candidate = ""
    s.hazard_types = targets(s)
    current = s.hazard_type
    for code in [current, *s.hazard_states]:
        activate(s, code)
        new_hash = geometry_hash(s)
        if new_hash != s.mask_revision_hash:
            if s.answer_numbers is None and code in references:
                s.answer_numbers = references[code]
            s.numbering_mode = "sequential"
            s.mask_revision_hash = new_hash
            s.hazard_revision = s.revision
            invalidate(s)
            assess(s, mask(s), observed(s))
    activate(s, current if current in s.hazard_types else s.hazard_types[0])
    if s.triage_status == "valid_negative" and any(
        o.label != "hard_negative" for o in s.working_instances
    ):
        s.triage_status = "active"
        s.quality_reason = ""
    if not s.fraction:
        s.review.scene = "negative_confusion"
    elif s.review.scene == "negative_confusion":
        s.review.scene = "regular"
