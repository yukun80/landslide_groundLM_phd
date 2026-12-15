from io import BytesIO

from fastapi import APIRouter, Query, Response
from PIL import Image
from pydantic import BaseModel

from backend import db
from backend.core import annotations, intake
from backend.core import batch_runner as batch
from backend.core import hazard_taxonomy as hazards
from backend.core import prompt_templates as prompts
from backend.core import quality_triage as qc
from backend.core import rag_workshop as rag
from backend.core.adapters import generic
from backend.core.benchmark_merger import Merge, merge
from backend.core.instance_engine import activate, targets
from backend.core.raster_engine import optical
from backend.settings import WORK, write_bytes

router = APIRouter(prefix="/api")


@router.get("/sources")
def sources():
    return generic.registered()


@router.post("/sources/preview")
def preview(source: generic.Source):
    return generic.preview(source)


@router.post("/sources")
def create(source: generic.Source):
    return generic.register(source)


@router.get("/sources/{identifier}")
def registered_source(identifier: str):
    return {"id": identifier, **generic.lookup(identifier).model_dump()}


@router.put("/sources/{identifier}")
def update(identifier: str, source: generic.Source):
    return generic.register(source, identifier)


@router.delete("/sources/{identifier}")
def remove(identifier: str):
    with db.connect() as con:
        return {
            "removed": con.execute(
                "delete from sources where id=?", (identifier,)
            ).rowcount
        }


@router.post("/sources/{identifier}/preview")
def preview_registered(identifier: str):
    source = generic.lookup(identifier)
    return {
        **generic.preview(source),
        "directory": {"id": identifier, **source.model_dump()},
    }


class IntakeRequest(BaseModel):
    counts: dict[str, int]
    seed: int = 42
    spatial: bool = False
    balance_prefix: bool = False


@router.post("/sources/{identifier}/intake-preview")
def intake_preview(identifier: str, request: IntakeRequest):
    return intake.preview(identifier, **request.model_dump())


@router.post("/sources/{identifier}/import")
def add(
    identifier: str,
    offset: int = Query(0, ge=0),
    count: int = Query(20, ge=1, le=1000000),
    all_items: bool = False,
    minimum_area_px: int = 1,
    preview_key: str = "",
):
    dataset = batch.Dataset(
        source="generic_dir",
        source_id=identifier,
        offset=offset,
        count=count,
        all_items=all_items,
        mask_policy="keep",
        minimum_area_px=minimum_area_px,
        preview_key=preview_key,
    )
    recipe = batch.Recipe(
        datasets=[dataset],
        catalog_only=True,
        max_samples=1000000 if all_items else count,
    )
    background = all_items or count > 500
    job = batch.run(recipe, background=background)
    if background:
        return {"job": job, "background": True}
    info = batch.status(job)
    with db.connect() as con:
        ids = [
            r[0]
            for r in con.execute(
                "select sid from batch_job_items where job=? and stage=4 order by seq",
                (job,),
            )
        ]
    return {
        **info["catalog"],
        "ids": ids,
        "job": job,
        "background": False,
        "failed": info["failure_count"],
        "errors": info["failed"],
    }


@router.post("/merge")
def combine(request: Merge):
    return merge(request)


@router.post("/triage")
def triage(decision: qc.Decision):
    with rag.LOCK:
        result = db.decide_many(decision)
        if decision.status == "excluded_invalid":
            rag.archive_excluded(set(decision.ids))
        return result


@router.get("/samples/{sid}/thumbnail")
def thumbnail(sid: str):
    s = db.get(sid)
    path = WORK / "cache" / f"{s.id}-thumb.jpg"
    if not path.exists():
        if not s.quality_metrics.get("readable", True):
            raise ValueError("无法读取缩略图")
        im = Image.fromarray(optical(s))
        im.thumbnail((360, 240))
        buffer = BytesIO()
        im.save(buffer, format="JPEG", quality=84)
        write_bytes(path, buffer.getvalue())
    return Response(path.read_bytes(), media_type="image/jpeg")


@router.put("/samples/{sid}/hazard")
def switch(sid: str, code: str, version: int):
    s = db.get(sid)
    if s.version != version or code not in targets(s):
        raise ValueError("样本已变化或没有该灾种的实例")
    activate(s, code)
    db.save(s, "target", {"code": code})
    return annotations.presentation(s)


@router.get("/hazards")
def dictionary():
    return hazards.catalog()


@router.post("/hazards")
def new_hazard(item: hazards.Hazard):
    return hazards.save(item, True)


@router.put("/hazards/{code}")
def edit_hazard(code: str, item: hazards.Hazard):
    if code != item.code:
        raise ValueError("编号不可修改")
    return hazards.save(item, False)


@router.get("/templates")
def templates():
    return {
        "items": prompts.library(),
        "variables": prompts.VARIABLES,
        "guard": prompts.GUARD,
        "format": prompts.FORMAT,
        "observation": prompts.OBS,
    }


@router.get("/templates/export")
def download():
    return {
        code: {phase: entry["body"] for phase, entry in stages.items()}
        for code, stages in prompts.library().items()
    }


@router.post("/templates/import")
def upload(changes: dict[str, dict[str, str]]):
    return prompts.update(changes)


class Body(BaseModel):
    body: str


@router.put("/templates/{code}/{phase}")
def save(code: str, phase: str, text: Body):
    return prompts.update({code: {phase: text.body}})


@router.delete("/templates/{code}/{phase}")
def restore(code: str, phase: str):
    return prompts.update({code: {phase: None}})
