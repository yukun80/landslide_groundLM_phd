"""界面和研判按灾种编号。编辑、历史和精修始终使用原实例号。"""

import re
from collections import Counter

from shapely.geometry import Polygon

from backend.core.hazard_taxonomy import catalog
from backend.schemas import Instance, SampleRecord


def legacy(s: SampleRecord, code: str) -> bool:
    if code == s.hazard_type:
        if s.numbering_mode:
            return s.numbering_mode == "legacy"
        state = s.model_dump(
            include={"review", "derived", "mask_revision_hash", "hazard_revision"}
        )
    else:
        state = s.hazard_states.get(code, {})
        if state.get("numbering_mode"):
            return state["numbering_mode"] == "legacy"
    # 旧库仅在原文仍有效时保持旧图文，不能由过期文字锁住新掩膜。
    review = state.get("review", {})
    text = state.get("derived", {}).get("annotations", {})
    if not text:
        return review.get("status") in ("Approved", "Abstain")
    revision = state.get("hazard_revision")
    return bool(
        review.get("answers")
        and not text.get("stale")
        and text.get("based_on_mask_hash") == state.get("mask_revision_hash")
        and text.get("revision") == (s.revision if revision is None else revision)
    )


def numbers(s: SampleRecord) -> dict[int, int]:
    counts = Counter()
    original = {o.label for o in s.working_instances}
    original = {
        code for code in original if code != "hard_negative" and legacy(s, code)
    }
    result = {}
    for obj in s.working_instances:
        counts[obj.label] += 1
        n = obj.instance_id
        if n in result:
            raise ValueError("实例编号重复，请检查原记录")
        result[n] = n if obj.label in original else counts[obj.label]
    return result


def mapping(s: SampleRecord) -> dict[int, int]:
    """当前灾种图上序号 → 此版本内部实例号。"""
    seq = numbers(s)
    return {seq[o.instance_id]: o.instance_id for o in s.target_instances}


def targets(s: SampleRecord) -> list[Instance]:
    seq = numbers(s)
    return [
        o.model_copy(update={"instance_id": seq[o.instance_id]})
        for o in s.target_instances
    ]


def labels(s: SampleRecord) -> dict[int, str]:
    seq = numbers(s)
    mixed = (
        len({o.label for o in s.working_instances if o.label != "hard_negative"}) > 1
    )
    names = catalog() if mixed else {}
    result = {}
    for o in s.working_instances:
        n = seq[o.instance_id]
        if o.label == "hard_negative":
            title = f"负例 {n}"
        elif mixed:
            title = f"{names.get(o.label, {}).get('name', o.label)} #{n}"
        else:
            title = f"#{n}"
        result[o.instance_id] = title
    return result


def anchor(o: Instance) -> tuple[float, float]:
    main = max(
        (Polygon(part[0], part[1:]) for part in o.polygon), key=lambda part: part.area
    )
    p = main.representative_point()
    return p.x, p.y


def has_gaps(s: SampleRecord) -> bool:
    return any(o.instance_id != i for i, o in enumerate(s.target_instances, 1))


def presentation(s: SampleRecord) -> dict:
    """只在详情返回显示信息，不写进几何、历史快照或其摘要。"""
    data = s.model_dump()
    old = legacy(s, s.hazard_type)
    gaps = has_gaps(s)
    data["legacy_numbers"] = old and gaps
    data["instance_labels"] = labels(s)
    data["label_points"] = {o.instance_id: anchor(o) for o in s.working_instances}
    if gaps and not old and not s.numbering_mode:
        # 旧库中只有观测、没有有效文字的记录还未保存连续编号图。
        for name in ("som_preview", "atomic_facts"):
            if name in data["derived"]:
                data["derived"][name]["stale"] = True
    return data


def bind_answers(s: SampleRecord) -> None:
    s.numbering_mode = "legacy" if legacy(s, s.hazard_type) else "sequential"
    s.answer_numbers = mapping(s)


def old_references(s: SampleRecord) -> dict[str, dict[int, int]]:
    """升级前有效旧文的原始对应关系。仅在该灾种变化时留档。"""
    codes = {code for code in [s.hazard_type, *s.hazard_states] if legacy(s, code)}
    return {
        code: {
            o.instance_id: o.instance_id for o in s.working_instances if o.label == code
        }
        for code in codes
    }


def verify_answers(s: SampleRecord) -> None:
    if s.answer_numbers is not None and s.answer_numbers != mapping(s):
        raise ValueError("文字引用的编号与当前实例不一致，请逐项重新校对")


REFERENCE = re.compile(r"(?:编号|实例|#|＃)\s*[#＃]?(\d+)")


def check_references(text: str, valid: set[int]) -> None:
    if any(int(n) not in valid for n in REFERENCE.findall(text)):
        raise ValueError("文字引用了不存在的灾害实例")


def case_matches(s: SampleRecord, card: dict) -> bool:
    current = mapping(s)
    saved = card.get("instance_numbering")
    if saved is None:
        return all(no == internal for no, internal in current.items())
    return isinstance(saved, dict) and {str(k): v for k, v in saved.items()} == {
        str(k): v for k, v in current.items()
    }
