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
    "derived",
    "reviewed_hash",
    "provider",
    "model_recipe",
    "assessment",
    "manual_text",
    "generation_job",
    "text_pipeline_mode",
    "text_warning",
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
    original_state = snapshot(s)
    if s.revision:
        s.working_instances = extract(legacy_mask(s), "manual")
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
    key = digest(json.dumps(obj))
    write_json(WORK / "cache" / f"candidate-{key}.json", obj)
    return key


def candidate(s: SampleRecord, key: str) -> dict:
    obj = json.loads((WORK / "cache" / f"candidate-{key}.json").read_text())
    if obj["id"] != s.id or obj["revision"] != s.revision:
        raise ValueError("候选属于其他样本或旧版本")
    return obj


def apply_edit(s: SampleRecord, edit: Edit, history: dict | None = None) -> None:
    if edit.revision != s.revision:
        raise ValueError("标注已更新，请刷新")
    if edit.label is not None:
        require(edit.label)
    if "corrupted" in s.image_flags or s.triage_status == "excluded_invalid":
        raise ValueError("不可修改损坏或已排除样本")
    if s.hazard_revision is None:
        s.hazard_revision = s.revision
    action = edit.action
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
    elif action == "update" and edit.label and not edit.polygon:
        selected.label = edit.label
    else:
        source = "manual"
        confidence = None
        if edit.candidate:
            obj = candidate(s, edit.candidate)
            binary = from_png(s, obj["mask"])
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
            first = max((o.instance_id for o in objects), default=0) + 1
            new = extract(binary, source, first, confidence=confidence)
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
    finish_edit(s, action)


def finish_edit(s: SampleRecord, action: str) -> None:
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
