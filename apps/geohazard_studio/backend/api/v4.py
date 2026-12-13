"""多模态知识工坊和工作集入口。"""

import base64
import os
import re
from typing import Literal

from fastapi import APIRouter, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import db
from backend.core import cohort_planner as cohorts
from backend.core import knowledge_importer as importer
from backend.core import knowledge_pack, local_runtime, rag_workshop
from backend.core.adapters import generic
from backend.core.benchmark_exporter import ScopedExport, scoped
from backend.core.llm_providers import call_model
from backend.settings import offline

router = APIRouter(prefix="/api")


@router.post("/knowledge/assets/{kind}")
def upload(kind: Literal["figures", "tables"], file: UploadFile):
    return {"path": importer.archive(file.file.read(importer.LIMIT + 1), kind)}


@router.get("/knowledge/assets/{kind}/{name}")
def image(kind: Literal["figures", "tables"], name: str):
    return FileResponse(
        importer.asset(f"knowledge_assets/{kind}/{name}", kind), media_type="image/png"
    )


class TableInput(BaseModel):
    text: str
    format: Literal["auto", "csv", "markdown"] = "auto"


@router.post("/knowledge/tables/parse")
def parse_table(body: TableInput):
    return importer.parse_table(body.text, body.format)


class Screenshot(BaseModel):
    path: str
    provider: Literal["qwen", "xiaomi", "openai", "gemini", "deepseek_vision"]
    confirm_upload: bool = False
    simulate: bool = False


@router.post("/knowledge/tables/draft")
def table_draft(body: Screenshot):
    if (
        body.provider == "deepseek_vision"
        and not body.simulate
        and not body.confirm_upload
    ):
        raise ValueError("请先确认上传截图")
    if body.provider not in ("qwen", "xiaomi") and offline() and not body.simulate:
        raise ValueError("离线工作区请直接粘贴 Markdown 或 CSV")
    path = importer.asset(body.path, "tables")
    with local_runtime.session():
        result, _, cached = call_model(
            body.provider,
            '转录这张表格，仅返回 JSON 对象 {"markdown_table":"..."}。保留数值、单位和空单元格。不确定处用待核对标识。',
            base64.b64encode(path.read_bytes()).decode(),
            body.simulate,
            "",
            int(os.getenv("STUDIO_INTERACTIVE_LIMIT") or 0),
            path.stem,
        )
    if not isinstance(result.get("markdown_table"), str):
        raise TypeError("模型未返回表格，请手动录入")
    return dict(
        **importer.parse_table(result["markdown_table"], "markdown"),
        cached=cached,
        verified=False,
    )


class Directory(BaseModel):
    directory: str
    source_pdf: str = ""
    hazard_type: str = "landslide"


@router.post("/knowledge/import/preview")
def preview(body: Directory):
    return importer.preview(**body.model_dump())


@router.post("/knowledge/import/confirm")
def save(cards: list[dict]):
    return rag_workshop.import_drafts(cards)


@router.post("/knowledge/packs")
def publish(pack_tier: Literal["official", "preview"]):
    return knowledge_pack.publish(pack_tier)


@router.get("/knowledge/packs/{name}")
def download(name: str):
    if not re.fullmatch(
        r"knowledge_(official|preview)_v4_\d{8}-\d{6}-[a-f0-9]{8}", name
    ):
        raise ValueError("无效的知识包名称")
    path = knowledge_pack.ROOT / (name + ".zip")
    if not path.is_file():
        raise ValueError("知识包不存在")
    return FileResponse(path, filename=path.name)


@router.get("/cohorts")
def all_plans():
    return cohorts.plans()


@router.get("/cohorts/sources")
def sources():
    result = {}
    names = {s["id"]: s["name"] for s in generic.registered()}
    for row in cohorts.candidates():
        key = cohorts.source_key(row)
        r = result.setdefault(
            key,
            {
                "key": key,
                "name": names.get(key, row["source"]),
                "total": 0,
                "unchecked": 0,
            },
        )
        r["total"] += 1
        r["unchecked"] += int(not row["quality_checked"])
    return list(result.values())


@router.post("/cohorts/preview")
def simulate(plan: cohorts.Plan):
    return cohorts.select(plan)[0]


@router.post("/cohorts")
def create(plan: cohorts.Plan, fingerprint: str):
    return cohorts.create(plan, fingerprint)


@router.get("/cohorts/trash")
def trash():
    return cohorts.trash()


@router.get("/cohorts/{cohort_id}")
def members(cohort_id: str):
    return cohorts.plans(cohort_id, include_members=True)[0]


@router.get("/cohorts/{cohort_id}/delete-preview")
def deletion_impact(cohort_id: str):
    with db.connect() as con:
        con.execute("BEGIN")
        return cohorts.deletion_impact(con, cohort_id)


@router.delete("/cohorts/{cohort_id}")
def remove_cohort(cohort_id: str, fingerprint: str):
    return cohorts.move_to_trash(cohort_id, fingerprint)


@router.post("/cohorts/{cohort_id}/restore")
def restore_cohort(cohort_id: str, request: cohorts.Restore):
    return cohorts.restore(cohort_id, request)


@router.post("/exports")
def export_scope(request: ScopedExport):
    with rag_workshop.LOCK:
        return scoped(request)
