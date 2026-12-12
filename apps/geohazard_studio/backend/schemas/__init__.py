from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["Pending", "Approved", "Edit", "Rejected", "Abstain"]
Scene = Literal[
    "regular", "hidden_conflict", "negative_confusion", "evidence_insufficient"
]
Reason = Literal["quality_occlusion", "modality_overreach"]
Modal = Literal["RGB", "Before", "DEM", "InSAR", "IR", "MS", "SAR"]


class Review(BaseModel):
    status: Status = "Pending"
    scene: Scene = "regular"
    abstention_type: Reason | None = None
    hard: bool = False
    reviewer: str = Field(default="", max_length=80)
    notes: str = ""
    answers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_review(self):
        if self.status in ("Approved", "Abstain") and not self.reviewer.strip():
            raise ValueError("请填写审核人")
        if self.status == "Abstain" and not self.abstention_type:
            raise ValueError("请选择拒答原因")
        if self.status != "Abstain":
            self.abstention_type = None
        return self


class SampleRecord(BaseModel):
    id: str
    key: str
    source: str
    split: str
    paths: dict[str, str]
    window: tuple[int, int, int, int] | None = None
    width: int = 0
    height: int = 0
    crs: str | None = None
    affine: list[float] = []
    footprint: list[float] | None = None
    flip_y: bool = False
    available_modalities: list[Modal] = []
    layers: dict[str, dict] = {}
    fraction: float = 0
    revision: int = 0
    review: Review = Review()
    image_sha256: str = ""
    optical_sha256: str = ""
    dhash: int = 0
    warnings: list[str] = []


class ImportRequest(BaseModel):
    source: Literal[
        "demo", "GDCLD", "mm-dataset", "GVLM", "GeoTIFF", "COCO", "LabelMe"
    ] = "demo"
    index: str = ""
    offset: int = Field(default=0, ge=0)
    count: int = Field(default=4, ge=1, le=20)
    split: Literal["train", "val", "test"] = "train"


class AtomicFacts(BaseModel):
    sample_id: str
    revision: int
    available_modalities: list[str]
    quality_flags: list[str] = []
    mask_pixels: int
    physical: dict[str, dict] = {}
    geo: dict
    instances: list[dict] = []


class Prompt(BaseModel):
    id: str
    points: list[tuple[float, float, int]] = []
    box: tuple[float, float, float, float] | None = None


class Card(BaseModel):
    model_config = ConfigDict(extra="allow")
    required_modalities: list[Modal] = Field(min_length=1)

    @model_validator(mode="after")
    def valid(self):
        if "RGB" not in self.required_modalities:
            raise ValueError("必须包括 RGB")
        return self


class BenchmarkExport(BaseModel):
    id: str
    source_sample_id: str
    split: str
    available_modalities: list[Modal]
    raw: dict[str, str]
    valid_mask: str
    mask: str
    atomic_facts: AtomicFacts
    tasks: dict[str, dict]
    human_reviewed: bool
    audit_trail: list[dict]

    @model_validator(mode="after")
    def check(self):
        if set(self.tasks) != {f"T{i}" for i in range(1, 7)}:
            raise ValueError("任务不完整")
        if set(self.available_modalities) != set(self.raw) or set(
            self.atomic_facts.available_modalities
        ) != set(self.raw):
            raise ValueError("视图模态不一致")
        return self
