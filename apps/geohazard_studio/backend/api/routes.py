import base64
import io
import os
import re
import threading
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from backend import db
from backend.core import osm_gis_engine as gis
from backend.core import rag_workshop as rag
from backend.core.adapters import ingest
from backend.core.benchmark_exporter import export_package
from backend.core.llm_providers import TASKS, draft, validate_answers
from backend.core.raster_engine import mask_path, observed, png, render
from backend.core.sam2_service import sam
from backend.core.som_renderer import panel
from backend.schemas import ImportRequest, Prompt, Review
from backend.settings import WORK, write_bytes

router = APIRouter(prefix="/api")
edit_lock = threading.RLock()


class MaskChange(BaseModel):
    revision: int
    png_base64: str
    editor: str = ""


class ReviewChange(BaseModel):
    revision: int
    review: Review


@router.get("/settings")
def settings() -> dict:
    return {
        "sam": Path(os.getenv("SAM2_CHECKPOINT", "")).is_file(),
        "roots": {
            k: os.getenv(k, "")
            for k in ["GDCLD_ROOT", "MULTI_ROOT", "GVLM_ROOT", "IMPORT_ROOT"]
        },
        "providers": {
            "local": True,
            "gemini": bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_MODEL")),
            "openai": bool(os.getenv("OPENAI_BASE_URL") and os.getenv("OPENAI_MODEL")),
            "xiaomi": bool(os.getenv("XIAOMI_LENS_URL")),
        },
    }


@router.post("/datasets/import")
def add(request: ImportRequest) -> dict:
    records = ingest(request)
    if not records:
        raise ValueError("清单范围内没有可用样本")
    added = sum(
        db.save(s, "import", {"source": s.source, "key": s.key}) for s in records
    )
    return {"added": added, "total": len(records), "ids": [s.id for s in records]}


@router.get("/samples")
def samples() -> list[dict]:
    return [s.model_dump() for s in db.records()]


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


@router.put("/samples/{sid}/mask")
def save_mask(sid: str, change: MaskChange) -> dict:
    with edit_lock:
        s = db.get(sid)
        if s.revision != change.revision:
            raise ValueError("请刷新后再保存，已有新版本")
        data = base64.b64decode(change.png_base64, validate=True)
        with Image.open(io.BytesIO(data)) as im:
            if im.format != "PNG" or im.size != (s.width, s.height):
                raise ValueError("掩码必须为原尺寸 PNG")
            binary = np.array(im.convert("L")) > 127
        valid = observed(s)
        binary &= valid
        s.revision += 1
        s.fraction = float(binary.sum() / max(1, valid.sum()))
        s.review = Review(status="Edit", scene=s.review.scene, hard=s.review.hard)
        write_bytes(mask_path(s), png(binary.astype(np.uint8) * 255))
        db.save(
            s,
            "mask",
            {
                "revision": s.revision,
                "editor": change.editor,
                "pixels": int(binary.sum()),
            },
        )
        return s.model_dump()


@router.put("/samples/{sid}/review")
def review(sid: str, change: ReviewChange) -> dict:
    with edit_lock:
        s = db.get(sid)
        if change.revision != s.revision:
            raise ValueError("掩码已变化，请重新核验")
        r = change.review
        if r.status in ("Approved", "Abstain") and not all(
            r.answers.get(k, "").strip() for k in TASKS
        ):
            raise ValueError("请逐项核验 T1～T5")
        validate_answers(r.answers, s.available_modalities, gis.facts(s).physical)
        s.review = r
        db.save(
            s,
            "review",
            dict(
                r.model_dump(),
                revision=s.revision,
                human_reviewed=r.status in ("Approved", "Abstain"),
            ),
        )
        return s.model_dump()


@router.post("/sam2/encode")
def encode(prompt: Prompt) -> dict:
    return sam.encode(db.get(prompt.id))


@router.post("/sam2/predict")
def predict(prompt: Prompt) -> dict:
    return sam.predict(db.get(prompt.id), prompt)


@router.get("/samples/{sid}/gis")
def relations(sid: str) -> dict:
    s = db.get(sid)
    return {"facts": gis.facts(s).model_dump(), "vectors": gis.pixel_vectors(s)}


def changed(sid: str, action: str, detail: dict) -> None:
    with edit_lock:
        s = db.get(sid)
        if s.review.status in ("Approved", "Abstain"):
            s.review = Review(status="Edit", scene=s.review.scene, hard=s.review.hard)
        db.save(s, action, detail)


@router.post("/samples/{sid}/osm")
def osm(sid: str) -> dict:
    s = db.get(sid)
    response = gis.fetch(s)
    if (
        response["status"] in ("downloaded", "empty")
        and not gis.vector_path(s).exists()
    ):
        changed(sid, "osm", response)
    return response


@router.post("/samples/{sid}/vectors")
def upload(sid: str, file: UploadFile) -> dict:
    count = gis.upload(db.get(sid), file.filename or "", file.file.read(20_000_001))
    changed(sid, "vectors", {"count": count})
    return {"count": count}


@router.delete("/samples/{sid}/vectors")
def default_vectors(sid: str) -> dict:
    s = db.get(sid)
    path = gis.vector_path(s)
    if path.exists():
        path.rename(path.with_suffix(".previous"))
        changed(sid, "restore_osm", {})
    return {"restored": True}


@router.post("/samples/{sid}/draft")
def generate(
    sid: str, provider: Literal["local", "gemini", "openai", "xiaomi"] = "local"
) -> dict:
    s = db.get(sid)
    response = draft(s, gis.facts(s), provider)
    with edit_lock:
        current = db.get(sid)
        if current.revision != s.revision:
            raise ValueError("掩码已更新，请重新生成")
        db.save(current, "draft", {"revision": s.revision, **response})
    return response


@router.get("/knowledge")
def knowledge() -> dict:
    cases = rag.load("cases")
    return {
        "rules": rag.load("rules"),
        "cases": cases,
        "audit": rag.audit(db.records(), cases),
    }


@router.put("/knowledge/{kind}/{identifier}")
def put(kind: str, identifier: str, card: dict) -> dict:
    return rag.edit(kind, identifier, card)


@router.delete("/knowledge/{kind}/{identifier}")
def remove(kind: str, identifier: str) -> dict:
    return rag.edit(kind, identifier, None)


@router.post("/export")
def export(mode: Literal["preview", "reviewed"] = "preview") -> dict:
    with edit_lock, rag.LOCK:
        return export_package(db.records(), mode)


@router.get("/export/{stamp}")
def download(stamp: str) -> FileResponse:
    if not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{6}", stamp):
        raise ValueError("无效导出编号")
    path = WORK / "exports" / f"{stamp}.zip"
    if not path.is_file():
        raise ValueError("文件未生成")
    return FileResponse(path, filename=path.name)
