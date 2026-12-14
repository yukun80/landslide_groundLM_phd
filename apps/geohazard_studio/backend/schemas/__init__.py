from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VisionProvider = Literal["qwen", "xiaomi", "deepseek_vision"]
DraftProvider = Literal["local", "dual_local", VisionProvider]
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


Label = str
Disposition = Literal[
    "active", "quarantined", "excluded_invalid", "valid_negative", "abstain_quality"
]
PixelPolygon = list[list[list[tuple[float, float]]]]


class Instance(BaseModel):
    instance_id: int
    label: Label = "landslide"
    source: Literal["raw", "manual", "sam2", "auto_model"]
    polygon: PixelPolygon
    bbox: tuple[int, int, int, int]
    area_px: int
    confidence: float | None = Field(default=None, ge=0, le=1)
    replaced_from_raw: bool = False


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int
    action: Literal[
        "append",
        "replace",
        "subtract",
        "union",
        "update",
        "delete",
        "clear",
        "restore",
        "undo",
        "redo",
    ]
    instance_id: int | None = None
    label: Label | None = None
    polygon: PixelPolygon | None = None
    candidate: str = Field(default="", pattern="^([a-f0-9]{64})?$")
    editor: str = Field(default="", max_length=80)


class SourceDeclaration(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    source: str = Field(min_length=1)
    split: Literal["train", "test", "val"]
    prefix: str = Field(default="", max_length=200)
    region: str = Field(min_length=1, max_length=200)
    evidence: str = Field(min_length=1, max_length=2000)
    reviewer: str = Field(min_length=1, max_length=80)
    confirmed: Literal[True]


class Derived(BaseModel):
    based_on_mask_hash: str
    revision: int
    stale: bool = False
    key: str = ""


class SampleRecord(BaseModel):
    source_id: str = ""
    hazard_type: str = "landslide"
    hazard_types: list[str] = []
    hazard_states: dict[str, dict] = {}
    hazard_revision: int | None = None
    class_map: dict[int, str] = {}
    triage_status: Disposition = "active"
    quality_checked: bool = False
    quality_metrics: dict = {}
    quality_reason: str = ""
    thresholds: dict = {}
    historical_review: dict = {}
    image_flags: list[str] = []
    prompt_template_id: str = ""
    prompt_template_version: int = 0
    prompt_hash: str = ""
    prompt_components: dict[str, int] = {}

    @property
    def unit_id(self) -> str:
        return (
            self.id
            if self.hazard_type == "landslide"
            else f"{self.id}--{self.hazard_type}"
        )

    @property
    def basis_revision(self) -> int:
        return self.revision if self.hazard_revision is None else self.hazard_revision

    @property
    def target_instances(self) -> list[Instance]:
        return [
            o
            for o in self.working_instances
            if o.label == self.hazard_type and o.label != "hard_negative"
        ]

    version: int = 0
    source_mask_path: str | None = None
    working_instances: list[Instance] = []
    mask_revision_hash: str = ""
    replaced_from_raw: bool = False
    undo: list[int] = []
    redo: list[int] = []
    derived: dict[str, Derived] = {}
    candidate: str = ""
    refinement: dict = {}
    mask_confirmation: dict = {}
    phash: str = ""
    mask_quality_score: float = 1
    quality_flags: list[str] = []
    minimum_area_px: int = 1
    needs_review_priority: int = 4
    osm_status: str = "disabled_by_config"
    assessment: dict = {}
    manual_text: bool | None = None
    text_pipeline_mode: str = "template"
    provider: str = "local"
    model_recipe: dict = {}
    generation_job: str = ""
    simulated: bool = False
    cited_rules: dict[str, str] = {}
    text_warning: str = ""
    declaration: SourceDeclaration | None = None
    reviewed_hash: str = ""
    source_signature: str = ""
    original_missing: bool = False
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
    source: Literal["demo", "GDCLD", "mm-dataset", "GVLM", "GeoTIFF", "COCO", "LabelMe"]
    minimum_area_px: int = Field(default=1, ge=1)
    index: str = ""
    offset: int = Field(default=0, ge=0)
    count: int = Field(default=4, ge=1, le=20)
    split: Literal["train", "val", "test"] = "train"


class AtomicFacts(BaseModel):
    based_on_mask_hash: str = ""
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


class FigureExample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    figure_id: str = Field(min_length=1)
    asset_rel_path: str
    caption: str = ""
    visual_cues: str = ""
    modality: Literal["RGB", "InSAR", "DEM", "schematic"] = "RGB"
    hazard_type: str = "landslide"
    source_ref: str = ""
    source_page: str = ""
    verified: bool = False


class StructuredTable(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    table_id: str = Field(min_length=1)
    title: str = ""
    markdown_table: str
    headers: list[str] = []
    rows_json: list[dict[str, str]] = []
    linearized_text: str = ""
    table_image_rel_path: str = ""
    source_ref: str = ""
    source_page: str = ""
    verified: bool = False


class RuleCard(Card):
    figure_examples: list[FigureExample] = []
    structured_tables: list[StructuredTable] = []
    hazard_types: list[str] = []


class KnowledgeChunk(Card):
    chunk_id: str = Field(min_length=1)
    chunk_type: Literal["rule_text", "rule_figure", "rule_table", "case_prototype"]
    text_payload: str = Field(min_length=1)
    image_paths: list[str]
    hazard_types: list[str]
    source_ref: str = Field(min_length=1)
    source_page: str = ""
    verified: bool
