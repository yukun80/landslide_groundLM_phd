"""通用目录以相对文件名配对。登记和预检不会向源目录写文件。"""

import json
import uuid
from collections import Counter
from decimal import Decimal
from glob import escape
from pathlib import Path
from typing import Literal

import rasterio
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rasterio.errors import RasterioError

from backend import db
from backend.core import source_plan
from backend.core.adapters import create
from backend.core.hazard_taxonomy import require
from backend.core.quality_triage import Thresholds
from backend.schemas import SampleRecord, SourceDeclaration, operator_name
from backend.settings import within

SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jp2"}


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)
    root: str = Field(min_length=1)
    rgb_glob: str = "rgb/**/*"
    mask_pattern: str = ""
    no_mask: bool = False
    modalities: dict[
        Literal["DEM", "InSAR", "IR", "Before", "valid", "MS", "SAR"], str
    ] = {}
    hazard_type: str = "landslide"
    class_map: dict[int, str] = {}
    split: Literal["train", "val", "test"] = "train"
    split_mode: Literal["uniform", "manifest", "ratio"] = "uniform"
    split_manifest: str = ""
    review_manifest: str = ""
    ratios: tuple[float, float, float] = (80, 10, 10)
    seed: int = 42
    preserve_train: bool = True
    declaration: SourceDeclaration | None = None
    thresholds: Thresholds = Thresholds()

    @model_validator(mode="after")
    def validate_source(self):
        if bool(self.mask_pattern) == self.no_mask or (self.no_mask and self.class_map):
            raise ValueError("请填写掩码配对规则，或明确勾选无原始掩码")
        if any(k <= 0 for k in self.class_map):
            raise ValueError("类别像元值须为正整数，0 保留为背景")
        for label in {self.hazard_type, *self.class_map.values()}:
            require(label)
        if self.split_mode == "manifest" and not self.split_manifest:
            raise ValueError("请提供划分清单或目录")
        if self.split_mode == "ratio" and (
            not all(0 <= v <= 100 for v in self.ratios)
            or sum(Decimal(str(v)) for v in self.ratios) != 100
        ):
            raise ValueError("训练、验证、测试比例须为非负数且合计 100%")
        if self.declaration and (
            self.declaration.source != self.name or self.declaration.split != self.split
        ):
            raise ValueError("区域声明与数据源不一致")
        for pattern in [
            self.rgb_glob,
            *self.modalities.values(),
            *([self.mask_pattern] if self.mask_pattern else []),
        ]:
            if (
                not pattern
                or Path(pattern).is_absolute()
                or ".." in Path(pattern).parts
            ):
                raise ValueError("请输入根目录下的相对规则")
        if self.thresholds.min_mask > self.thresholds.max_mask:
            raise ValueError("面积阈值顺序错误")
        return self

    def declaration_scope(self):
        return (
            self.name,
            self.root,
            self.rgb_glob,
            self.split,
            self.split_mode,
            self.split_manifest,
            self.preserve_train,
            self.ratios,
            self.seed,
            self.review_manifest,
        )

    def base(self) -> Path:
        p = Path(self.root).expanduser().resolve()
        if not p.is_dir():
            raise ValueError("数据源根目录不可用")
        return p


def registered() -> list[dict]:
    with db.connect() as con:
        return [
            dict(id=row[0], **json.loads(row[1]))
            for row in con.execute("select id,record from sources order by name")
        ]


def lookup(identifier: str) -> Source:
    with db.connect() as con:
        row = con.execute(
            "select record from sources where id=?", (identifier,)
        ).fetchone()
    if not row:
        raise ValueError("未找到已登记目录")
    return Source.model_validate_json(row[0])


def register(source: Source, identifier: str = "") -> dict:
    source.root = str(source.base())
    with db.connect() as con:
        con.execute("begin immediate")
        if con.execute(
            "select 1 from sources where name=? and id!=?", (source.name, identifier)
        ).fetchone():
            raise ValueError("数据源名称重复")
        if source.declaration:
            previous = lookup(identifier) if identifier else None
            if (
                previous
                and source.declaration.same_basis(previous.declaration)
                and source.declaration_scope() == previous.declaration_scope()
            ):
                source.declaration = previous.declaration
            else:
                source.declaration.reviewer = operator_name(source.declaration.reviewer)
        if identifier:
            if not con.execute(
                "update sources set name=?,record=? where id=?",
                (source.name, source.model_dump_json(), identifier),
            ).rowcount:
                raise ValueError("未找到数据源")
        else:
            identifier = uuid.uuid4().hex[:16]
            con.execute(
                "insert into sources values(?,?,?)",
                (identifier, source.name, source.model_dump_json()),
            )
    return dict(id=identifier, **source.model_dump())


def scan(source: Source):
    base = source.base()
    patterns = dict(source.modalities)
    if not source.no_mask:
        patterns["mask"] = source.mask_pattern
    by_stem = {}
    for key, pattern in patterns.items():
        if "{" not in pattern and any(c in pattern for c in "*?["):
            groups = {}
            for candidate in base.glob(pattern):
                if candidate.is_file() and candidate.suffix.lower() in SUFFIXES:
                    groups.setdefault(candidate.stem, []).append(candidate)
            by_stem[key] = groups
    for path in sorted(base.glob(source.rgb_glob)):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        rel = path.relative_to(base)
        within(base, str(rel))
        paths = {"RGB": str(rel)}
        for key, pattern in patterns.items():
            for field, value in {
                "name": rel.name,
                "stem": rel.stem,
                "parent": str(rel.parent),
                "rel": str(rel),
            }.items():
                pattern = pattern.replace("{" + field + "}", escape(value))
            if "{" in pattern or "}" in pattern:
                raise ValueError("可用变量为 {name} {stem} {parent} {rel}")
            candidates = (
                by_stem[key].get(rel.stem, [])
                if key in by_stem
                else [
                    p
                    for p in base.glob(pattern)
                    if p.is_file() and p.suffix.lower() in SUFFIXES
                ]
            )
            if len(candidates) > 1:
                raise ValueError(f"{rel} 的 {key} 配对不唯一，请细化规则")
            if candidates:
                other = within(base, str(candidates[0]))
                if other == path.resolve():
                    raise ValueError("辅助或掩码规则匹配到了原图")
                paths[key] = str(other.relative_to(base))
        yield {"paths": paths}


def preview(source: Source) -> dict:
    rows = list(scan(source))
    summary = source_plan.prepare(source, rows)
    counts = Counter()
    examples = []
    base = source.base()
    for item in rows:
        paths = item["paths"]
        counts.update(paths.keys())
        try:
            with rasterio.open(within(base, paths["RGB"])) as ds:
                counts["crs"] += int(bool(ds.crs and not ds.transform.is_identity))
                ds.read(1, out_shape=(16, 16))
        except (RasterioError, OSError):
            counts["corrupted"] += 1
        if len(examples) < 6:
            examples.append(paths)
    return {
        **summary,
        "images": counts["RGB"],
        "masks": counts["mask"],
        "crs": counts["crs"],
        "corrupted": counts["corrupted"],
        "modalities": {k: counts[k] for k in source.modalities},
        "examples": examples,
    }


def sample(
    source: Source,
    paths: dict,
    identifier: str = "",
    split: str = "",
    history: dict | None = None,
) -> SampleRecord:
    s = create(source.name, paths["RGB"], split or source.split, source.base(), paths)
    if history:
        s.historical_review = history
        s.image_flags.append("historical_review")
        s.triage_status = "quarantined"
    s.source_id = identifier
    s.hazard_type = source.hazard_type
    s.hazard_types = [source.hazard_type]
    s.thresholds = source.thresholds.model_dump()
    if not source.no_mask and s.original_missing:
        s.image_flags.append("mask_unmatched")
    if not s.original_missing:
        s.class_map = source.class_map
    if (
        not s.footprint
        and source.declaration
        and source.declaration.split == s.split
        and s.key.startswith(source.declaration.prefix)
    ):
        s.declaration = source.declaration
    return s
