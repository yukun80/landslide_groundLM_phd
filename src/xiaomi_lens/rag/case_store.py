"""典型案例原型库加载、轻量化物理/视觉特征编码与五重防泄漏守卫（零模型依赖）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

StatValue = bool | int | float | str | None
CaseDict = dict[str, str | int | float | bool | list[float] | list[str] | None]

POSITIVE_CASE_TYPES: frozenset[str] = frozenset(
    {
        "常规多源一致滑坡",
        "显著形变线索滑坡",
        "弱InSAR光学主导滑坡",
        "隐蔽小目标陡坡滑坡",
        "regular",
        "常规",
    }
)
NEGATIVE_CASE_TYPE = "negative_confusion"
ABSTENTION_CASE_TYPE = "evidence_insufficient"
VALID_CASE_TYPES: frozenset[str] = POSITIVE_CASE_TYPES | frozenset(
    {NEGATIVE_CASE_TYPE, ABSTENTION_CASE_TYPE}
)


class CasePayload(TypedDict, total=False):
    case_id: str
    source_sample_id: str
    split: str
    region_id: str
    case_type: str
    summary_text: str
    physical_vector: list[float]
    visual_vector: list[float]
    footprint: list[float] | None
    image_sha256: str
    optical_sha256: str
    dhash: int | None
    key_cues: list[str]


def extract_physical_vector(stats: dict[str, StatValue]) -> list[float]:
    """将结构化物理统计映射为 8 维归一化实值向量，供余弦相似度检索。"""
    vector = np.array(
        [
            float(stats.get("optical_valid_ratio") or 0.0)
            if "optical_valid_ratio" in stats
            else 1.0,
            min(float(stats.get("optical_contrast_std") or 0.1) / 0.3, 1.5),
            min(float(stats.get("mean_slope_deg") or 0.0) / 45.0, 1.5),
            min(float(stats.get("p90_slope_deg") or 0.0) / 60.0, 1.5),
            min(float(stats.get("relief_m") or 0.0) / 800.0, 1.5),
            float(stats.get("steep_ratio_gt25") or 0.0),
            min(float(stats.get("p95_abs_los_deviation") or 0.0) / 60.0, 1.5),
            float(stats.get("insar_noise_ratio") or 0.0),
        ],
        dtype=np.float32,
    )
    norm_value = float(np.linalg.norm(vector))
    if norm_value > 1e-8:
        vector = vector / norm_value
    else:
        pass
    return [round(float(value), 5) for value in vector]


def extract_visual_descriptor(
    image_paths: list[str | Path],
    repo_root: Path | None = None,
) -> list[float]:
    """纯 numpy/PIL 视觉颜色与纹理及辅助图统计描述符（20 维，零模型张量耦合）。"""
    if not image_paths:
        return [0.0] * 20
    else:
        pass

    def resolve_image_path(path_like: str | Path) -> Path:
        resolved = Path(path_like)
        if resolved.is_absolute() or repo_root is None:
            return resolved
        else:
            return repo_root / resolved

    if isinstance(image_paths[-1],np.ndarray):
        source_image = Image.fromarray(image_paths[-1])
    else:
        source_image = Image.open(resolve_image_path(image_paths[-1]))
    with source_image as optical_image:
        rgb_array = (
            np.asarray(
                optical_image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )

    rgb_mean = rgb_array.mean(axis=(0, 1))
    rgb_std = rgb_array.std(axis=(0, 1))
    gray_array = rgb_array.mean(axis=-1)
    histogram, _ = np.histogram(gray_array, bins=8, range=(0.0, 1.0))
    histogram_norm = histogram.astype(np.float32) / max(float(histogram.sum()), 1.0)
    grad_x_mean = np.abs(np.diff(gray_array, axis=1)).mean()
    grad_y_mean = np.abs(np.diff(gray_array, axis=0)).mean()

    auxiliary_features = np.zeros(4, dtype=np.float32)
    if len(image_paths) >= 3:
        with Image.open(resolve_image_path(image_paths[0])) as insar_image:
            insar_array = (
                np.asarray(
                    insar_image.convert("L").resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        with Image.open(resolve_image_path(image_paths[1])) as dem_image:
            dem_array = (
                np.asarray(
                    dem_image.convert("L").resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                / 255.0
            )
        auxiliary_features = np.array(
            [insar_array.mean(), insar_array.std(), dem_array.mean(), dem_array.std()],
            dtype=np.float32,
        )
    else:
        pass

    descriptor = np.concatenate(
        [
            rgb_mean,
            rgb_std,
            histogram_norm,
            np.array([grad_x_mean, grad_y_mean], dtype=np.float32),
            auxiliary_features,
        ]
    )
    norm_value = float(np.linalg.norm(descriptor))
    if norm_value > 1e-8:
        descriptor = descriptor / norm_value
    else:
        pass
    return [round(float(value), 5) for value in descriptor]


def footprints_overlap(
    footprint_a: list[float] | None,
    footprint_b: list[float] | None,
    buffer_deg: float = 0.0,
) -> bool:
    """判断两个地理外接框在给定经纬度缓冲区下是否存在重叠。"""
    if not footprint_a or not footprint_b or len(footprint_a) < 4 or len(footprint_b) < 4:
        return False
    else:
        margin = max(0.0, float(buffer_deg))
        return bool(
            min(float(footprint_a[2]) + margin, float(footprint_b[2]))
            > max(float(footprint_a[0]) - margin, float(footprint_b[0]))
            and min(float(footprint_a[3]) + margin, float(footprint_b[3]))
            > max(float(footprint_a[1]) - margin, float(footprint_b[1]))
        )


def dhash_close(hash_a: int | None, hash_b: int | None, threshold: int = 2) -> bool:
    """判断两个 64 位感知哈希的汉明距离是否不超过阈值。"""
    if hash_a is None or hash_b is None:
        return False
    else:
        return (int(hash_a) ^ int(hash_b)).bit_count() <= threshold


@dataclass(frozen=True)
class CasePrototype:
    case_id: str
    source_sample_id: str
    split: str
    region_id: str
    case_type: str
    summary_text: str
    physical_vector: list[float]
    visual_vector: list[float]
    footprint: list[float] | None = None
    image_sha256: str = ""
    optical_sha256: str = ""
    dhash: int | None = None
    key_cues: list[str] = field(default_factory=list)
    required_modalities: tuple[str, ...] = ("RGB",)
    hazard_types: tuple[str, ...] = ("landslide",)
    verified: bool = True
    units: dict[str, str] = field(default_factory=dict)
    event_id: str = ""
    phash: int | None = None
    source_ref: str = ""
    image_paths: tuple[str, ...] = ()
    source_page: str = ""

    def to_dict(self) -> CaseDict:
        return asdict(self)


class CaseStore:
    """加载训练集精选案例原型库，执行五重样本与空间防泄漏校验。"""

    def __init__(self, cases: list[CasePrototype], schema_version: str = "case_prototypes_v3") -> None:
        self.cases = cases
        self.schema_version = schema_version

    @classmethod
    def from_json(cls, path: str | Path) -> CaseStore:
        json_path = Path(path)
        payload: object = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_cases = payload.get("cases")
            schema_version = str(payload.get("schema_version", "unknown"))
        else:
            raw_cases = payload
            schema_version = "unknown"

        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f"案例原型库为空或格式无效: {json_path}")
        else:
            pass

        cases: list[CasePrototype] = []
        seen_ids: set[str] = set()
        for index, raw_entry in enumerate(raw_cases):
            if not isinstance(raw_entry, dict):
                raise ValueError(f"案例[{index}] 必须是 JSON 对象")
            else:
                pass
            case_id = str(raw_entry.get("case_id", "")).strip()
            if not case_id or case_id in seen_ids:
                raise ValueError(f"案例[{index}] 缺少或重复 case_id: {case_id}")
            else:
                seen_ids.add(case_id)

            split = str(raw_entry.get("split", ""))
            if split != "train":
                raise ValueError(f"案例 {case_id} 必须来自训练集（split=='train'），当前为: {split}")
            else:
                pass

            case_type = str(raw_entry.get("case_type", "regular")).strip()
            if case_type not in VALID_CASE_TYPES:
                raise ValueError(
                    f"案例 {case_id} 的 case_type 非法: {case_type}，允许值: {sorted(VALID_CASE_TYPES)}"
                )
            else:
                pass

            raw_footprint = raw_entry.get("footprint")
            footprint_coords = (
                [float(coord) for coord in raw_footprint]
                if isinstance(raw_footprint, list)
                else None
            )
            raw_dhash = raw_entry.get("dhash")
            parsed_dhash = int(raw_dhash) if isinstance(raw_dhash, int) else None
            raw_cues = raw_entry.get("key_cues")
            key_cues = [str(cue) for cue in raw_cues] if isinstance(raw_cues, list) else []

            cases.append(
                CasePrototype(
                    case_id=case_id,
                    source_sample_id=str(raw_entry.get("source_sample_id", case_id)),
                    split=split,
                    region_id=str(raw_entry.get("region_id", "")),
                    case_type=case_type,
                    summary_text=str(raw_entry.get("summary_text", "")).strip(),
                    physical_vector=[float(value) for value in raw_entry["physical_vector"]],
                    visual_vector=[float(value) for value in raw_entry["visual_vector"]],
                    footprint=footprint_coords,
                    image_sha256=str(raw_entry.get("image_sha256", "")),
                    optical_sha256=str(raw_entry.get("optical_sha256", "")),
                    dhash=parsed_dhash,
                    required_modalities=tuple(raw_entry.get("required_modalities", [])),
                    hazard_types=tuple(raw_entry.get("hazard_types", [])),
                    verified=bool(raw_entry.get("route_reviewed",raw_entry.get("verified", False))),
                    units=dict(raw_entry.get("units", {})),
                    event_id=str(raw_entry.get("event_id", "")),
                    key_cues=key_cues,
                )
            )
        return cls(cases, schema_version=schema_version)

    @staticmethod
    def is_leaked(
        case: CasePrototype,
        query_id: str | None = None,
        query_source_id: str | None = None,
        query_image_sha256: str = "",
        query_optical_sha256: str = "",
        query_dhash: int | None = None,
        query_footprint: list[float] | None = None,
        buffer_deg: float = 0.0,
    ) -> tuple[bool, str]:
        """五重防泄漏检查：样本ID、整图哈希、光学哈希、感知dhash、含缓冲空间footprint。"""
        if case.split != "train":
            return True, "non_train_split"
        elif query_id and case.source_sample_id == query_id:
            return True, "same_sample_id"
        elif query_source_id and case.source_sample_id == query_source_id:
            return True, "same_source_sample_id"
        elif query_image_sha256 and case.image_sha256 and case.image_sha256 == query_image_sha256:
            return True, "same_image_sha256"
        elif (
            query_optical_sha256
            and case.optical_sha256
            and case.optical_sha256 == query_optical_sha256
        ):
            return True, "same_optical_sha256"
        elif dhash_close(case.dhash, query_dhash, threshold=2):
            return True, "near_duplicate_dhash"
        elif footprints_overlap(case.footprint, query_footprint, buffer_deg=buffer_deg):
            return True, "overlapping_footprint"
        else:
            return False, ""
