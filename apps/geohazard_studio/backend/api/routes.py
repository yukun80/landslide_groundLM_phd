import os
import re
import threading
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import db
from backend.core import annotations, assessment, local_runtime
from backend.core import batch_runner as batch
from backend.core import osm_gis_engine as gis
from backend.core import rag_workshop as rag
from backend.core.adapters import ingest
from backend.core.benchmark_exporter import export_package
from backend.core.instance_engine import (
    activate,
    candidate,
    from_png,
    invalidate_all,
    store_candidate,
)
from backend.core.leakage_audit import audit_scope, declare
from backend.core.llm_providers import deepseek_model
from backend.core.model_requests import segment
from backend.core.quality_triage import BLOCKED
from backend.core.raster_engine import render
from backend.core.sam2_service import sam
from backend.core.som_renderer import panel
from backend.schemas import (
    Edit,
    ImportRequest,
    Prompt,
    Review,
    SampleRecord,
    SourceDeclaration,
)
from backend.settings import WORK, offline, profile

router = APIRouter(prefix="/api")
edit_lock = threading.RLock()


class MaskChange(BaseModel):
    revision: int
    png_base64: str
    editor: str = ""


class ReviewChange(BaseModel):
    revision: int
    version: int | None = None
    review: Review


class RecipeBody(BaseModel):
    recipe: str


@router.get("/settings")
def settings() -> dict:
    return {
        "cohort_api_version": 2,
        "offline": offline(),
        "adapters": ImportRequest.model_json_schema()["properties"]["source"]["enum"],
        "adapter_roots": {
            "GDCLD": "GDCLD_ROOT",
            "mm-dataset": "MULTI_ROOT",
            "GVLM": "GVLM_ROOT",
        },
        "test_profile": bool(profile),
        "sam": Path(os.getenv("SAM2_CHECKPOINT", "")).is_file(),
        "roots": {
            k: os.getenv(k, "")
            for k in ["GDCLD_ROOT", "MULTI_ROOT", "GVLM_ROOT", "IMPORT_ROOT"]
        },
        "deepseek": deepseek_model(),
        "assessment_version": 1,
        "managed_models": local_runtime.managed(),
        "interactive_limit": int(os.getenv("STUDIO_INTERACTIVE_LIMIT") or 0),
        "providers": {
            "local": True,
            "gemini": bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODEL"))
            and not offline(),
            "openai": bool(os.getenv("OPENAI_BASE_URL") and os.getenv("OPENAI_MODEL"))
            and not offline(),
            "xiaomi": local_runtime.available("XIAOMI"),
            "qwen": local_runtime.available("QWEN"),
            "dual_local": all(
                local_runtime.available(kind) for kind in ("QWEN", "XIAOMI")
            ),
            "deepseek_vision": bool(os.getenv("DEEPSEEK_API_KEY"))
            and not offline()
            and deepseek_model()[0] == "deepseek-flash",
            "qwen_deepseek": bool(
                os.getenv("QWEN_BASE_URL") and os.getenv("DEEPSEEK_API_KEY")
            )
            and not offline(),
            "xiaomi_deepseek": bool(
                os.getenv("XIAOMI_LENS_URL") and os.getenv("DEEPSEEK_API_KEY")
            )
            and not offline(),
        },
    }


@router.post("/datasets/import")
def add(request: ImportRequest) -> dict:
    records = ingest(request)
    if not records:
        raise ValueError("清单范围内没有可用样本")
    for s in records:
        s.minimum_area_px = request.minimum_area_px
    added = sum(
        db.save(s, "import", {"source": s.source, "key": s.key}) for s in records
    )
    return {"added": added, "total": len(records), "ids": [s.id for s in records]}


@router.post("/declarations")
def declarations(data: SourceDeclaration) -> dict:
    return {"count": declare(data)}


@router.get("/samples")
def samples(
    page: int = Query(1, ge=1),
    page_size: int = Query(40, ge=1, le=100),
    source: str = "",
    status: str = "",
    layer: str = "",
    area: Literal["", "0", "1", "2"] = "",
    quality: Literal[
        "", "hard", "warning", "stale", "risk", "pending", "historical"
    ] = "",
    q: str = "",
    sort: Literal["risk", "created"] = "risk",
    job: str = "",
    split: str = "",
    triage: str = "",
    hazard: str = "",
    old_template: bool = False,
    cohort_id: str = "",
    drafting: str = "",
) -> dict:
    return db.page(
        page,
        page_size,
        source,
        status,
        layer,
        area,
        quality,
        q,
        sort,
        job,
        split,
        triage,
        hazard,
        old_template,
        cohort_id,
        drafting,
    )


@router.get("/samples/{sid}")
def detail(sid: str) -> dict:
    return db.get(sid).model_dump()


@router.get("/samples/{sid}/audit")
def history(sid: str) -> list[dict]:
    return db.audit(sid)


@router.get("/samples/{sid}/view/{layer}")
def view(sid: str, layer: str, scale: int = 0) -> FileResponse:
    return FileResponse(
        render(db.get(sid), layer, scale), headers={"Cache-Control": "no-cache"}
    )


@router.get("/samples/{sid}/som")
def som(sid: str) -> Response:
    return Response(panel(db.get(sid)), media_type="image/png")


@router.get("/samples/{sid}/candidate")
def proposed(sid: str) -> dict:
    s = db.get(sid)
    return candidate(s, s.candidate) if s.candidate else {}


@router.post("/samples/{sid}/instances")
def edit_instances(sid: str, edit: Edit) -> dict:
    return db.edit(db.get(sid), edit).model_dump()


@router.put("/samples/{sid}/mask")
def save_mask(sid: str, change: MaskChange) -> dict:
    s = db.get(sid)
    action = "replace" if from_png(s, change.png_base64).any() else "clear"
    key = store_candidate(s, change.png_base64, "manual", None)
    return edit_instances(
        sid,
        Edit(
            action=action, candidate=key, editor=change.editor, revision=change.revision
        ),
    )


@router.put("/samples/{sid}/review")
def review(sid: str, change: ReviewChange) -> dict:
    s = db.get(sid)
    if change.revision != s.revision or (
        change.version is not None and change.version != s.version
    ):
        raise ValueError("记录已变化，请刷新后再核验")
    annotations.review(s, change.review)
    return s.model_dump()


def model_sample(sid: str) -> SampleRecord:
    s = db.get(sid)
    db.check_quality(s)
    if s.triage_status in BLOCKED:
        raise ValueError("请先在隔离区完成处置")
    return s


@router.post("/sam2/encode")
def encode(prompt: Prompt) -> dict:
    with local_runtime.segmentation_slot():
        return sam.encode(model_sample(prompt.id))


@router.post("/sam2/predict")
def predict(prompt: Prompt, simulate: bool = False) -> dict:
    s = model_sample(prompt.id)
    if simulate:
        result = segment(s, True, prompt.points, prompt.box)
        result.update(device="simulation", predict_ms=0, cache="offline")
    else:
        with local_runtime.segmentation_slot():
            result = sam.predict(s, prompt)
    result["candidate"] = store_candidate(
        s, result["mask"], "sam2", result["score"], simulate
    )
    return result


@router.get("/samples/{sid}/gis")
def relations(sid: str) -> dict:
    s = db.get(sid)
    return {"facts": gis.facts(s).model_dump(), "vectors": gis.pixel_vectors(s)}


@router.post("/samples/{sid}/osm")
def osm(sid: str, enabled: bool = True) -> dict:
    s = db.get(sid)
    result = annotations.set_osm(s, enabled)
    db.save(s, "osm", result)
    return result


@router.post("/samples/{sid}/vectors")
def upload(sid: str, file: UploadFile) -> dict:
    s = db.get(sid)
    count = gis.upload(s, file.filename or "", file.file.read(20_000_001))
    invalidate_all(s, True)
    db.save(s, "vectors", {"count": count})
    return {"count": count}


@router.delete("/samples/{sid}/vectors")
def default_vectors(sid: str) -> dict:
    s = db.get(sid)
    path = gis.vector_path(s)
    if path.exists():
        path.rename(path.with_suffix(f".previous-{s.version}"))
        invalidate_all(s, True)
        db.save(s, "restore_osm", {})
    return {"restored": True}


@router.post("/samples/{sid}/draft")
@router.post("/samples/{sid}/refresh")
def generate(
    sid: str,
    provider: Literal[
        "local",
        "dual_local",
        "deepseek_vision",
        "qwen",
        "xiaomi",
        "qwen_deepseek",
        "xiaomi_deepseek",
        "gemini",
        "openai",
    ] = "local",
    simulate: bool = False,
    confirm_upload: bool = False,
    revision: int | None = None,
    version: int | None = None,
) -> dict:
    s = db.get(sid)
    if (revision is not None and revision != s.revision) or (
        version is not None and version != s.version
    ):
        raise ValueError("标注已更新")
    if provider == "deepseek_vision" and not simulate and not confirm_upload:
        raise ValueError("请先确认发送图片和提示词")
    if provider in assessment.PROVIDERS:
        if s.review.status in ("Approved", "Abstain"):
            raise ValueError("已核验，请先显式改为修订中")
        return assessment.single(s, provider, simulate)
    return annotations.refresh(s, provider, simulate)


@router.post("/samples/{sid}/adopt")
def adopt(sid: str, version: int):
    return assessment.adopt(db.get(sid), version)


@router.post("/jobs/preview")
def preview_job(body: RecipeBody):
    recipe = batch.parse(body.recipe, preview=True)
    return batch.preview_assessment(recipe)


@router.get("/knowledge")
def knowledge() -> dict:
    cases = rag.load("cases")
    for card in cases:
        if card.get("sample_id"):
            s = db.get(card["sample_id"])
            activate(s, card.get("hazard_type", "landslide"))
            card["stale"] = not annotations.current(s, "rag_case_sync")
    return {
        "rules": rag.load("rules"),
        "cases": cases,
        "audit": audit_scope(cases=cases),
    }


@router.put("/knowledge/{kind}/{identifier}")
def put(kind: str, identifier: str, card: dict) -> dict:
    return rag.edit(kind, identifier, card)


@router.delete("/knowledge/{kind}/{identifier}")
def remove(kind: str, identifier: str) -> dict:
    return rag.edit(kind, identifier, None)


@router.post("/jobs")
def start_job(body: RecipeBody) -> dict:
    job = batch.run(batch.parse(body.recipe), background=True)
    return batch.status(job)


@router.get("/jobs")
def jobs(annotations_only: bool = False) -> list[dict]:
    with db.connect() as con:
        return [
            dict(row)
            for row in con.execute(
                """select id,state,created from batch_jobs where (?=0 or coalesce(json_extract(recipe,'$.catalog_only'),0)=0)
                order by created desc limit 100""",
                (annotations_only,),
            )
        ]


@router.get("/jobs/{job}")
def job_status(job: str) -> dict:
    return batch.status(job)


@router.post("/jobs/{job}/{action}")
def update_job(
    job: str,
    action: Literal["pause", "resume", "retry"],
    seq: int | None = None,
    max_paid_calls: int | None = None,
) -> dict:
    if action == "pause":
        batch.change_state(job, "paused")
    else:
        retry = None
        if action == "retry":
            retry = [seq] if seq is not None else batch.failures(job)
        batch.run(job, retry, True, max_paid_calls)
    return batch.status(job)


@router.get("/releases")
def releases(job: str = "") -> list[str]:
    with db.connect() as con:
        return [
            r[0]
            for r in con.execute(
                "select id from releases where job=? order by rowid desc", (job,)
            )
        ]


@router.post("/export")
def export(
    mode: Literal["preview", "reviewed", "benchmark_v1", "benchmark_v2"] = "preview",
    job: str = "",
    parent: str = "",
) -> dict:
    if job and batch.status(job)["state"] != "completed":
        raise ValueError("请先完成该批次")
    if mode == "reviewed":
        mode = "benchmark_v2"
    with edit_lock, rag.LOCK:
        return export_package(db.records(job), mode, job, parent)


@router.get("/export/{stamp}")
def download(stamp: str) -> FileResponse:
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", stamp):
        raise ValueError("无效导出编号")
    path = WORK / "exports" / f"{stamp}.zip"
    if not path.is_file():
        raise ValueError("文件未生成")
    return FileResponse(path, filename=path.name)
