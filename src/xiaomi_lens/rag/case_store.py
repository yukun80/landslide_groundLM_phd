"""典型案例原型库加载、轻量化物理/视觉特征编码与四重防泄漏守卫（零模型依赖）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def extract_physical_vector(stats: dict[str, Any]) -> list[float]:
    """将结构化物理统计映射为 8 维归一化实值向量，供余弦相似度检索。"""
    vec = np.array(
        [
            float(stats.get("optical_valid_ratio", 1.0)),
            min(float(stats.get("optical_contrast_std", 0.1)) / 0.3, 1.5),
            min(float(stats.get("mean_slope_deg", 0.0)) / 45.0, 1.5),
            min(float(stats.get("p90_slope_deg", 0.0)) / 60.0, 1.5),
            min(float(stats.get("relief_m", 0.0)) / 800.0, 1.5),
            float(stats.get("steep_ratio_gt25", 0.0)),
            min(float(stats.get("p95_abs_los_deviation", 0.0)) / 60.0, 1.5),
            float(stats.get("insar_noise_ratio", 0.0)),
        ],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return [round(float(x), 5) for x in vec]


def extract_visual_descriptor(image_paths: list[str | Path], repo_root: Path | None = None) -> list[float]:
    """纯 numpy/PIL 视觉颜色+纹理+辅助图统计描述符（20 维，零模型张量耦合）。"""
    if not image_paths:
        return [0.0] * 20

    def _resolve(p: str | Path) -> Path:
        pp = Path(p)
        if pp.is_absolute() or repo_root is None:
            return pp
        return repo_root / pp

    with Image.open(_resolve(image_paths[-1])) as im:
        rgb = np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    rgb_mean = rgb.mean(axis=(0, 1))
    rgb_std = rgb.std(axis=(0, 1))
    gray = rgb.mean(axis=-1)
    hist, _ = np.histogram(gray, bins=8, range=(0.0, 1.0))
    hist = hist.astype(np.float32) / max(float(hist.sum()), 1.0)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()

    aux_feats = np.zeros(4, dtype=np.float32)
    if len(image_paths) >= 3:
        with Image.open(_resolve(image_paths[0])) as im_ins:
            ins = np.asarray(im_ins.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        with Image.open(_resolve(image_paths[1])) as im_dem:
            dem = np.asarray(im_dem.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        aux_feats = np.array([ins.mean(), ins.std(), dem.mean(), dem.std()], dtype=np.float32)

    vec = np.concatenate([rgb_mean, rgb_std, hist, np.array([gx, gy], dtype=np.float32), aux_feats])
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return [round(float(x), 5) for x in vec]


def footprints_overlap(a: list[float] | None, b: list[float] | None) -> bool:
    if not a or not b or len(a) < 4 or len(b) < 4:
        return False
    return bool(min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]))


def dhash_close(a: int | None, b: int | None, threshold: int = 2) -> bool:
    if a is None or b is None:
        return False
    return (int(a) ^ int(b)).bit_count() <= threshold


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CaseStore:
    """加载训练集精选案例原型库，执行四重样本/空间防泄漏校验。"""

    def __init__(self, cases: list[CasePrototype], schema_version: str = "case_prototypes_v2"):
        self.cases = cases
        self.schema_version = schema_version

    @classmethod
    def from_json(cls, path: str | Path) -> "CaseStore":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_cases = data.get("cases") if isinstance(data, dict) else data
        if not isinstance(raw_cases, list) or not raw_cases:
            raise ValueError(f"案例原型库为空或格式无效: {p}")

        cases: list[CasePrototype] = []
        seen: set[str] = set()
        for idx, item in enumerate(raw_cases):
            cid = str(item.get("case_id", "")).strip()
            if not cid or cid in seen:
                raise ValueError(f"案例[{idx}] 缺少或重复 case_id: {cid}")
            seen.add(cid)
            split = str(item.get("split", ""))
            if split != "train":
                raise ValueError(f"案例 {cid} 必须来自训练集（split=='train'），当前为: {split}")
            cases.append(
                CasePrototype(
                    case_id=cid,
                    source_sample_id=str(item.get("source_sample_id", cid)),
                    split=split,
                    region_id=str(item.get("region_id", "")),
                    case_type=str(item.get("case_type", "regular")),
                    summary_text=str(item.get("summary_text", "")).strip(),
                    physical_vector=[float(v) for v in item["physical_vector"]],
                    visual_vector=[float(v) for v in item["visual_vector"]],
                    footprint=item.get("footprint"),
                    image_sha256=str(item.get("image_sha256", "")),
                    optical_sha256=str(item.get("optical_sha256", "")),
                    dhash=item.get("dhash"),
                    key_cues=[str(k) for k in (item.get("key_cues") or [])],
                )
            )
        return cls(cases, schema_version=str(data.get("schema_version", "unknown")) if isinstance(data, dict) else "unknown")

    @staticmethod
    def is_leaked(
        case: CasePrototype,
        query_id: str | None = None,
        query_source_id: str | None = None,
        query_image_sha256: str = "",
        query_optical_sha256: str = "",
        query_dhash: int | None = None,
        query_footprint: list[float] | None = None,
    ) -> tuple[bool, str]:
        """四重防泄漏检查：样本ID、精确哈希、近似dhash、空间footprint重叠。"""
        if case.split != "train":
            return True, "non_train_split"
        if query_id and case.source_sample_id == query_id:
            return True, "same_sample_id"
        if query_source_id and case.source_sample_id == query_source_id:
            return True, "same_source_sample_id"
        if query_image_sha256 and case.image_sha256 and case.image_sha256 == query_image_sha256:
            return True, "same_image_sha256"
        if query_optical_sha256 and case.optical_sha256 and case.optical_sha256 == query_optical_sha256:
            return True, "same_optical_sha256"
        if dhash_close(case.dhash, query_dhash, threshold=2):
            return True, "near_duplicate_dhash"
        if footprints_overlap(case.footprint, query_footprint):
            return True, "overlapping_footprint"
        return False, ""
