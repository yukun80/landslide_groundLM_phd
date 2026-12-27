import os
import re
import threading
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend import db
from backend.core import (
    annotations,
    assessment,
    evidence_schema,
    mask_refinement,
    numbering,
    provider_profiles as profiles,
)
from backend.core import batch_runner as batch
from backend.core import osm_gis_engine as gis
from backend.core import rag_workshop as rag
from backend.core import refinement_review as review_queue
from backend.core.adapters import ingest
from backend.core.benchmark_exporter import export_package
from backend.core.instance_engine import (
    activate,
    candidate,
    from_png,
    invalidate_all,
    preview_fragments,
    store_candidate,
)
from backend.core.leakage_audit import audit_scope, declare
from backend.core.model_requests import segment
from backend.core.quality_triage import BLOCKED
from backend.core.raster_engine import render
from backend.core.sam2_service import sam
from backend.core.som_renderer import panel
from backend.schemas import (
    CandidatePreview,
    DraftProvider,
    Edit,
    ImportRequest,
    InteractivePrompt,
    Prompt,
    Review,
    SampleRecord,
    SourceDeclaration,
    operator_name,
)
from backend.settings import WORK, digest, offline, profile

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
        "adapters": [
            name
            for name in ImportRequest.model_json_schema()["properties"]["source"][
                "enum"
            ]
            if name != "demo" or profile
        ],
        "test_profile_id": profile,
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
        "assessment_version": 2,
        "refinement_version": 4,
        "interactive_limit": int(os.getenv("STUDIO_INTERACTIVE_LIMIT") or 0),
        "default_profile": profiles.default_profile_name(),
        "profiles": profiles.public_profile_summaries(),
        "provider_labels": profiles.provider_labels(),
        "providers": profiles.provider_availability(),
        "slot_enums": evidence_schema.slot_enum_catalog(),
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
def declarations(data: SourceDeclaration, source_id: str | None = None) -> dict:
    return {"count": declare(data, source_id)}


@router.get("/samples")
def samples(
    page: int = Query(1, ge=1),
    page_size: int = Query(40, ge=1, le=500),
    source: str = "",
    status: str = "",
    layer: str = "",
    area: Literal["", "0", "1", "2"] = "",
    quality: Literal[
        "", "hard", "warning", "stale", "risk", "pending", "historical"
    ] = "",
    q: str = "",
    sort: Literal["risk", "created", "mask"] = "risk",
    job: str = "",
    split: str = "",
    triage: str = "",
    hazard: str = "",
    old_template: bool = False,
    cohort_id: str = "",
    drafting: str = "",
    mask_filter: str = "",
    source_key: str = "",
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
        mask_filter,
        source_key=source_key,
    )


@router.get("/samples/{sid}")
def detail(sid: str) -> dict:
    return annotations.presentation(db.get(sid))


class Observation(BaseModel):
    version: int
    revision: int
    hazard_type: str
    mask_revision_hash: str
    renumber: bool = False


@router.post("/samples/{sid}/observations")
def update_observations(sid: str, request: Observation):
    return annotations.update_observations(db.get(sid), **request.model_dump())


@router.delete("/samples/{sid}/candidate")
def discard_candidate(sid: str, version: int, key: str):
    s = db.get(sid)
    if not key or s.version != version or s.candidate != key:
        raise ValueError("候选已变化，请刷新")
    s.candidate = ""
    db.save(s, "discard_candidate", {"key": key, "editor": operator_name()})
    return detail(sid)


@router.get("/samples/{sid}/refinement")
def refinement(sid: str):
    s = db.get(sid)
    return {**mask_refinement.cached(s), "key": s.refinement.get("key", "")}


@router.post("/samples/{sid}/refinement")
def refine(sid: str, request: mask_refinement.Request):
    s = model_sample(sid)
    mask_refinement.generate(s, request)
    return annotations.presentation(s)


class MaskDecision(mask_refinement.Decision):
    scope: batch.Recipe | None = None
    proof: str = Field("", pattern="^([0-9a-f]{64})?$")
    operation_id: str = Field("", max_length=64)


@router.post("/samples/{sid}/confirm-mask")
def confirm_mask(sid: str, request: MaskDecision, preview_key: str = ""):
    if (request.scope or request.proof) and not (
        preview_key and request.scope and request.proof
    ):
        raise ValueError("当前图像未通过来源核对，请检查工作集和来源")
    with edit_lock:
        s = db.get(sid)
        details = {}
        if request.operation_id:
            operation = digest(f"{sid}/{preview_key}/{request.model_dump_json()}")
            details["confirmation_request"] = operation
            # 上次提交已落库但响应丢失，只能重放原决定的成功结果。
            if s.version == request.version + 1 and s.mask_confirmation:
                with db.connect() as con:
                    row = con.execute(
                        "select json_extract(detail,'$.confirmation_request') from audit "
                        "where id=? order by rowid desc limit 1",
                        (sid,),
                    ).fetchone()
                if row and row[0] == operation:
                    return annotations.presentation(s)
        validate = None
        if preview_key:
            recipe, validate = review_queue.single_scope(
                preview_key, s, request.scope, request.proof
            )
            report, _ = batch.check_masks(recipe, [sid])
            if sid in report["leaks"]:
                raise ValueError("当前图片存在重复、来源或划分冲突，未确认")
        mask_refinement.confirm(s, request, receipt=validate, batch_detail=details)
        return annotations.presentation(s)


@router.post("/samples/{sid}/withdraw-keep")
def withdraw_keep(sid: str, version: int):
    return annotations.presentation(mask_refinement.withdraw_keep(db.get(sid), version))


@router.get("/samples/{sid}/audit")
def history(sid: str) -> list[dict]:
    return db.audit(sid)


@router.get("/samples/{sid}/view/{layer}")
def view(sid: str, layer: str, scale: int = 0) -> FileResponse:
    return FileResponse(
        render(db.get(sid), layer, scale), headers={"Cache-Control": "no-cache"}
    )


def observation_sample(sid: str, version: int | None, hazard: str) -> SampleRecord:
    s = db.get(sid)
    if (version is not None and version != s.version) or (
        hazard and hazard != s.hazard_type
    ):
        raise ValueError("标注或灾种已变化，请刷新后查看统计和编号图")
    return s


@router.get("/samples/{sid}/som")
def som(sid: str, v: int | None = None, hazard: str = "") -> Response:
    s = observation_sample(sid, v, hazard)
    return Response(
        panel(s), media_type="image/png", headers={"Cache-Control": "no-store"}
    )


@router.get("/samples/{sid}/candidate")
def proposed(sid: str) -> dict:
    s = db.get(sid)
    return candidate(s, s.candidate) if s.candidate else {}


@router.post("/samples/{sid}/candidate/preview")
def preview_candidate(sid: str, request: CandidatePreview) -> dict:
    s = db.get(sid)
    if (s.version, s.revision) != (request.version, request.revision):
        raise ValueError("标注已更新，请刷新后重新生成候选")
    return preview_fragments(s, request.candidate, request.fragment_min_area_px)


@router.post("/samples/{sid}/instances")
def edit_instances(sid: str, edit: Edit) -> dict:
    return annotations.presentation(db.edit(db.get(sid), edit))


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


class EvidenceChange(BaseModel):
    revision: int
    version: int
    visual: evidence_schema.VisualEvidence
    scene: Literal[
        "regular", "hidden_conflict", "negative_confusion", "evidence_insufficient"
    ] | None = None


@router.put("/samples/{sid}/evidence")
def update_evidence(sid: str, change: EvidenceChange) -> dict:
    s = db.get(sid)
    updated = annotations.update_visual_evidence(
        s,
        version=change.version,
        revision=change.revision,
        visual=change.visual,
        scene=change.scene,
    )
    return annotations.presentation(updated)


@router.put("/samples/{sid}/review")
def review(sid: str, change: ReviewChange) -> dict:
    s = db.get(sid)
    if change.revision != s.revision or (
        change.version is not None and change.version != s.version
    ):
        raise ValueError("记录已变化，请刷新后再核验")
    annotations.review(s, change.review)
    return annotations.presentation(s)


def model_sample(sid: str) -> SampleRecord:
    s = db.get(sid)
    db.check_quality(s)
    if s.triage_status in BLOCKED:
        raise ValueError("请先在隔离区完成处置")
    return s


@router.post("/sam2/encode")
def encode(prompt: Prompt) -> dict:
    return sam.encode(model_sample(prompt.id))


@router.post("/sam2/predict")
def predict(prompt: InteractivePrompt, simulate: bool = False) -> dict:
    s = model_sample(prompt.id)
    positive = None
    if prompt.fragment_min_area_px is not None:
        if (s.version, s.revision) != (prompt.version, prompt.revision):
            raise ValueError("记录已变化，请刷新后重新点选")
        if any(
            not (0 <= x < s.width and 0 <= y < s.height and label in (0, 1))
            for x, y, label in prompt.points
        ):
            raise ValueError("点超出影像或类型错误")
        positive = [(int(x), int(y)) for x, y, label in prompt.points if label == 1]
    if simulate:
        result = segment(s, True, prompt.points, prompt.box)
        result.update(device="simulation", predict_ms=0, cache="offline")
    else:
        result = sam.predict(s, prompt)
    result["candidate"] = store_candidate(
        s, result["mask"], "sam2", result["score"], simulate, positive_points=positive
    )
    if prompt.fragment_min_area_px is not None:
        result["cleanup"] = preview_fragments(
            s, result["candidate"], prompt.fragment_min_area_px
        )
    return result


@router.get("/samples/{sid}/gis")
def relations(sid: str, v: int | None = None, hazard: str = "") -> dict:
    s = observation_sample(sid, v, hazard)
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
    provider: DraftProvider = "local",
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
    return annotations.refresh(s, provider, simulate, confirm_upload=confirm_upload)


@router.post("/samples/{sid}/recheck")
def recheck(sid: str, version: int, confirmed_numbers: bool = False):
    return annotations.presentation(
        annotations.recheck(db.get(sid), version, confirmed_numbers=confirmed_numbers)
    )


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
            card["stale"] = not annotations.current(
                s, "rag_case_sync"
            ) or not numbering.case_matches(s, card)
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
                """select id,state,created from batch_jobs where (?=0 or (coalesce(json_extract(recipe,'$.catalog_only'),0)=0 and coalesce(json_extract(recipe,'$.refinement_only'),0)=0))
                order by created desc limit 100""",
                (annotations_only,),
            )
        ]


@router.get("/jobs/{job}")
def job_status(job: str, compact: bool = False) -> dict:
    return batch.status(job, compact=compact)


@router.get("/jobs/{job}/items")
def job_items(
    job: str,
    state: Literal["all", "failed", "accepted", "skipped", "pending"] = "failed",
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=500),
):
    return batch.items_page(job, state, page, page_size)


@router.post("/jobs/{job}/items/{seq}/undo")
def undo_confirmation(job: str, seq: int):
    return annotations.presentation(review_queue.undo(job, seq))


@router.post("/mask-queue")
def mask_queue(filters: review_queue.Navigation):
    return review_queue.navigation(filters)


@router.post("/refinements/{token}/page")
def review_page(token: str, query: review_queue.ReviewPage):
    return review_queue.queue_page(token, query)


class ResumePreview(BaseModel, extra="forbid"):
    recovery: str
    page: review_queue.ReviewPage | None = None


@router.post("/refinements/{token}/resume")
def resume_preview(token: str, request: ResumePreview):
    review_queue.restore(token, request.recovery, batch.Recipe, request.page)
    return {"preview_key": token}


@router.get("/refinements/{token}")
def differences(
    token: str, page: int = Query(1, ge=1), page_size: int = Query(100, ge=1, le=500)
):
    return review_queue.view_page(token, page, page_size)


@router.get("/refinements/{token}/{sid}/image")
def difference_image(
    token: str, sid: str, mode: Literal["rgb", "thumb", "whole", "crop"] = "thumb"
):
    return Response(review_queue.difference(token, sid, mode), media_type="image/png")


@router.post("/refinements/{token}/summary")
def selection_summary(token: str, selection: review_queue.Selection):
    return review_queue.summarize(token, selection)


class Commit(BaseModel, extra="forbid"):
    ticket: str
    recovery: str = ""


@router.post("/refinements/confirm")
def confirm_selected(request: Commit):
    # 只接受预览凭据，客户端不能额外追加图片、实例或更换工作集。
    with edit_lock:
        with db.connect() as con:
            row = con.execute(
                "select 1 from batch_jobs where id=? and json_extract(recipe,'$.confirmation')=1",
                (request.ticket,),
            ).fetchone()
        if not row:
            if request.recovery:
                frozen = review_queue.unpack(
                    request.ticket, "decision", request.recovery, batch.Recipe
                )
            else:
                frozen = review_queue.choice(request.ticket)
            batch.run(
                frozen.recipe, background=True, ticket=request.ticket, decision=frozen
            )
        return batch.status(request.ticket, compact=True)


@router.post("/jobs/{job}/{action}")
def update_job(
    job: str,
    action: Literal["pause", "resume", "retry"],
    seq: int | None = None,
    max_paid_calls: int | None = None,
) -> dict:
    if action == "pause":
        batch.pause(job)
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
