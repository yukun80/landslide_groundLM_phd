import fcntl
import json
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend import db
from backend.core.adapters import SCENES, from_line, generic, ingest, scene
from backend.core.annotations import observe, refresh, set_osm
from backend.core.hazard_taxonomy import require
from backend.core.instance_engine import activate, from_png, store_candidate, targets
from backend.core.leakage_audit import audit_scope
from backend.core.mask_quality import assess
from backend.core.model_requests import BudgetStop, segment
from backend.core.quality_triage import BLOCKED, Thresholds, pending_mask
from backend.core.raster_engine import mask, observed
from backend.core.sam2_service import sam
from backend.schemas import Edit, ImportRequest, Prompt, SampleRecord
from backend.settings import WORK, profile, root, within, write_json


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Literal[
        "GDCLD", "mm-dataset", "GVLM", "GeoTIFF", "LabelMe", "COCO", "generic_dir"
    ]
    source_id: str = ""
    directory: generic.Source | None = None
    thresholds: Thresholds | None = None
    hazard_type: str = ""
    root: str = ""
    split: Literal["train", "val", "test"] = "train"
    offset: int = Field(default=0, ge=0)
    count: int = Field(default=4, ge=1, le=1000000)
    index: str = ""
    windows: dict[str, tuple[int, int, int, int]] = {}
    enable_osm: bool = False
    mask_policy: Literal["keep", "candidate", "required"] = "candidate"
    auto_replace_low_quality: bool = False
    minimum_area_px: int = Field(default=1, ge=1)
    threshold: float = Field(default=0.6, ge=0, le=1)
    max_fragments: int = Field(default=100, ge=1)
    consistency: bool = False
    provider: (
        Literal[
            "qwen",
            "xiaomi",
            "qwen_deepseek",
            "xiaomi_deepseek",
            "gemini",
            "openai",
            "local",
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_split(self):
        if self.hazard_type:
            require(self.hazard_type)
        if self.source == "generic_dir":
            if not self.directory:
                self.directory = generic.lookup(self.source_id)
            self.root = self.directory.root
            self.split = self.directory.split
        if self.source == "GVLM" and self.split != "test":
            raise ValueError("GVLM 只能用于独立测试")
        return self

    def base(self) -> Path:
        key = {
            "GDCLD": "GDCLD_ROOT",
            "mm-dataset": "MULTI_ROOT",
            "GVLM": "GVLM_ROOT",
        }.get(self.source, "IMPORT_ROOT")
        path = Path(self.root).expanduser().resolve() if self.root else root(key)
        if not path.is_dir():
            raise ValueError(f"数据目录不存在 {path}")
        return path


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    datasets: list[Dataset] = Field(min_length=1, max_length=500)
    max_samples: int = Field(default=24, ge=1, le=1000000)
    max_paid_calls: int = Field(default=0, ge=0, le=1000000)
    provider: Literal[
        "qwen",
        "xiaomi",
        "qwen_deepseek",
        "xiaomi_deepseek",
        "gemini",
        "openai",
        "local",
    ] = "qwen_deepseek"
    simulate: bool = False
    pause_before_text: bool = False
    refine_sam2: bool = True
    rule_ids: list[str] | None = None


def parse(text: str) -> Recipe:
    if len(text) > 2000000:
        raise ValueError("配方过大")
    try:
        return Recipe.model_validate(yaml.safe_load(text))
    except yaml.YAMLError as exc:
        raise ValueError(f"配方格式有误 {exc}") from exc


def inputs(d: Dataset, limit: int) -> list[dict]:
    base = d.base()
    count = min(d.count, limit)
    if d.source == "generic_dir":
        return list(islice(generic.scan(d.directory), d.offset, d.offset + count))
    if d.source in ("mm-dataset", "GDCLD"):
        name = (
            f"list_06/{d.split}.txt"
            if d.source == "mm-dataset"
            else f"jsonl/sample_index_{d.split}.jsonl"
        )
        with within(base, d.index or name).open() as lines:
            return [
                {"line": line.strip()}
                for line in islice(lines, d.offset, d.offset + count)
            ]
    if d.source == "GVLM":
        windows = d.windows or {k: (*xy, 1024, 1024) for k, xy in SCENES.items()}
        return [
            {"name": k, "window": w}
            for k, w in list(windows.items())[d.offset : d.offset + count]
        ]
    path = within(base, d.index)
    data = json.loads(path.read_text())
    size = (
        1
        if d.source == "LabelMe"
        else len(data["images" if d.source == "COCO" else "samples"])
    )
    return [{"offset": i} for i in range(d.offset, min(size, d.offset + count))]


def create_job(recipe: Recipe) -> str:
    if recipe.simulate and not profile:
        raise ValueError("请使用独立测试工作区运行模拟配方，避免影响正式审核")
    job = uuid.uuid4().hex[:16]
    items = []
    for i, d in enumerate(recipe.datasets):
        if len(items) == recipe.max_samples:
            break
        d.root = str(d.base())
        for row in inputs(d, recipe.max_samples - len(items)):
            items.append((job, len(items), json.dumps({"dataset": i, **row})))
    if not items:
        raise ValueError("没有可用样本")
    with db.connect() as con:
        con.execute(
            "insert into batch_jobs (id,recipe,state,created) values(?,?,?,?)",
            (job, recipe.model_dump_json(), "queued", datetime.now(UTC).isoformat()),
        )
        con.executemany(
            "insert into batch_job_items(job,seq,input) values(?,?,?)", items
        )
    return job


def import_item(d: Dataset, row: dict) -> SampleRecord:
    if d.source == "generic_dir":
        s = generic.sample(d.directory, row["paths"], d.source_id)
    elif "line" in row:
        s = from_line(
            d.source, d.split, row["line"], d.base(), d.mask_policy != "required"
        )
    elif d.source == "GVLM":
        s = scene(row["name"], tuple(row["window"]), d.base())
    else:
        s = ingest(
            ImportRequest(
                source=d.source,
                index=d.index,
                split=d.split,
                offset=row["offset"],
                count=1,
            ),
            d.base(),
        )[0]
    if d.thresholds:
        s.thresholds = d.thresholds.model_dump()
    if d.hazard_type:
        s.hazard_type = d.hazard_type
    s.minimum_area_px = d.minimum_area_px
    if s.original_missing and d.mask_policy == "required":
        raise ValueError("要求原始掩码")
    return s


def propose(s: SampleRecord, d: Dataset, recipe: Recipe) -> None:
    if (
        s.triage_status != "active"
        or len(targets(s)) > 1
        or s.revision
        or s.reviewed_hash
        or d.mask_policy != "candidate"
        or (s.mask_quality_score >= d.threshold and not s.original_missing)
    ):
        return
    result = segment(s, recipe.simulate)
    pixels = from_png(s, result["mask"])
    if recipe.refine_sam2 and pixels.any():
        y, x = np.where(pixels)
        box = [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
        result = (
            segment(s, True, box=box)
            if recipe.simulate
            else sam.predict(s, Prompt(id=s.id, box=box))
        )
    s.candidate = store_candidate(
        s, result["mask"], "auto_model", result.get("score"), recipe.simulate
    )
    db.save(s, "candidate", {"key": s.candidate, "refine_sam2": recipe.refine_sam2})
    binary = from_png(s, result["mask"])
    coverage = binary.sum() / max(1, observed(s).sum())
    if (
        d.auto_replace_low_quality
        and 0.0005 <= coverage <= 0.85
        and float(result.get("score") or 0) >= 0.7
    ):
        db.edit(
            s,
            Edit(
                action="replace",
                revision=s.revision,
                candidate=s.candidate,
                editor="batch",
            ),
        )


def step(job: str, recipe: Recipe, item: sqlite3.Row) -> str:
    row = json.loads(item["input"])
    d = recipe.datasets[row["dataset"]]
    stage = item["stage"]
    if stage == 0:
        s = import_item(d, row)
        if not db.save(s, "import", {"source": s.source, "job": job}):
            s = db.get(s.id)
            if s.split != d.split:
                raise ValueError("同一原图被分配至不同划分，已拦截")
        db.check_quality(s)
        if s.triage_status in BLOCKED or s.reviewed_hash:
            return s.id
        key = f"{s.mask_revision_hash}-{d.max_fragments}-{d.consistency}-{recipe.simulate}"
        cache = WORK / "cache" / f"quality-{key}.json"
        if cache.exists():
            quality = json.loads(cache.read_text())
            s.mask_quality_score = quality["score"]
            s.quality_flags = quality["flags"]
        else:
            pred = (
                from_png(s, segment(s, recipe.simulate)["mask"])
                if d.consistency
                else None
            )
            assess(s, mask(s), observed(s), pred, d.max_fragments)
            write_json(cache, {"score": s.mask_quality_score, "flags": s.quality_flags})
        db.save(s, "quality", {"score": s.mask_quality_score, "flags": s.quality_flags})
    else:
        s = db.get(item["sid"])
        if s.triage_status in BLOCKED or (stage > 1 and pending_mask(s)):
            return s.id
        if s.reviewed_hash and len(targets(s)) == 1:
            return s.id
        if stage == 1:
            propose(s, d, recipe)
        elif stage == 2:
            status = (
                set_osm(s, d.enable_osm)
                if not (
                    s.reviewed_hash
                    or any(h["reviewed_hash"] for h in s.hazard_states.values())
                )
                else {"status": s.osm_status}
            )
            current = s.hazard_type
            for code in targets(s):
                activate(s, code)
                if not s.reviewed_hash:
                    observe(s)
            activate(s, current)
            db.save(
                s,
                "facts",
                {
                    "osm_status": status["status"],
                    "based_on_mask_hash": s.mask_revision_hash,
                },
            )
        elif stage == 3:
            if (
                "疑似重复" in s.quality_flags
                and not recipe.simulate
                and (d.provider or recipe.provider)
                in ("qwen_deepseek", "xiaomi_deepseek", "gemini", "openai")
            ):
                return s.id
            current = s.hazard_type
            for code in targets(s):
                activate(s, code)
                if not s.reviewed_hash and (
                    not s.review.answers
                    or s.derived.get("annotations")
                    and s.derived["annotations"].stale
                ):
                    refresh(
                        s,
                        d.provider or recipe.provider,
                        recipe.simulate,
                        job,
                        recipe.max_paid_calls,
                        recipe.rule_ids,
                    )
            if current != s.hazard_type:
                activate(s, current)
                db.save(s, "target", {"code": current})
    return s.id


def status(job: str) -> dict:
    with db.connect() as con:
        row = con.execute("select * from batch_jobs where id=?", (job,)).fetchone()
        if not row:
            raise ValueError("批次不存在")
        info = dict(row)
        info["recipe"] = json.loads(info["recipe"])
        info["progress"] = dict(
            con.execute(
                "select stage,count(*) from batch_job_items where job=? group by stage",
                (job,),
            )
        )
        info["stage_seconds"] = dict(
            con.execute("select stage,elapsed from stage_times where job=?", (job,))
        )
        info["total"] = sum(info["progress"].values())
        info["done"] = info["progress"].get(4, 0)
        info["failed"] = [
            dict(r)
            for r in con.execute(
                "select seq,sid,stage,error from batch_job_items where job=? and error!='' limit 100",
                (job,),
            )
        ]
        return info


def change_state(job: str, state: str, note: str = "") -> None:
    with db.connect() as con:
        if not con.execute(
            "update batch_jobs set state=?,note=? where id=?", (state, note, job)
        ).rowcount:
            raise ValueError("批次不存在")


def process(job: str, recipe: Recipe) -> None:
    last_stage = -1
    while True:
        with db.connect() as con:
            if (
                con.execute(
                    "select state from batch_jobs where id=?", (job,)
                ).fetchone()[0]
                != "running"
            ):
                return
            item = con.execute(
                "select * from batch_job_items where job=? and stage<4 and error='' order by stage,seq limit 1",
                (job,),
            ).fetchone()
        if not item:
            change_state(job, "partial" if status(job)["failed"] else "completed")
            return
        stage = item["stage"]
        if stage != last_stage and stage == 1:
            with db.connect() as con:
                ids = {
                    r[0]
                    for r in con.execute(
                        "select sid from batch_job_items where job=? and sid is not null",
                        (job,),
                    )
                }
            report = audit_scope(ids)
            write_json(WORK / "jobs" / f"{job}-audit.json", report)
            for sid in report["leaks"]:
                s = db.get(sid)
                if "疑似重复" not in s.quality_flags:
                    s.quality_flags.append("疑似重复")
                    db.save(s, "duplicate", {"matches": report["leaks"][sid]})
        if stage == 3 and last_stage == 2 and recipe.pause_before_text:
            change_state(
                job, "paused", "分割与统计已结束。请切换到所选文字服务后继续。"
            )
            return
        if stage != last_stage and stage == 2:
            sam.release()
        last_stage = stage
        started = time.monotonic()
        try:
            sid = step(job, recipe, item)
            error = ""
        except BudgetStop as exc:
            change_state(job, "budget_stop", str(exc))
            return
        except (
            ValueError,
            RuntimeError,
            OSError,
            KeyError,
            IndexError,
            TypeError,
            ImportError,
        ) as exc:
            error = f"{type(exc).__name__} {exc}"[:500]
            sid = item["sid"]
        with db.connect() as con:
            elapsed = time.monotonic() - started
            con.execute(
                "insert into stage_times values(?,?,?) on conflict(job,stage) do update set elapsed=elapsed+excluded.elapsed",
                (job, stage, elapsed),
            )
            con.execute(
                "update batch_job_items set sid=?,stage=?,error=?,seconds=seconds+? where job=? and seq=?",
                (sid, stage if error else stage + 1, error, elapsed, job, item["seq"]),
            )


def run(
    job: str,
    retry: list[int] | None = None,
    background: bool = False,
    max_paid_calls: int | None = None,
) -> None:
    info = status(job)
    if max_paid_calls is not None and not info["spent"] <= max_paid_calls <= 1000000:
        raise ValueError("新上限不能低于已占用次数或超过 100 万")
    lock = (WORK / "jobs" / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise ValueError("单卡已有运行任务，请先暂停") from exc
    if max_paid_calls is not None:
        info["recipe"]["max_paid_calls"] = max_paid_calls
        with db.connect() as con:
            con.execute(
                "update batch_jobs set recipe=? where id=?",
                (json.dumps(info["recipe"]), job),
            )
    if retry is not None:
        with db.connect() as con:
            con.executemany(
                "update batch_job_items set error='' where job=? and seq=?",
                [(job, i) for i in retry],
            )
    change_state(job, "running")

    def worker() -> None:
        try:
            process(job, Recipe.model_validate(info["recipe"]))
        except Exception as exc:
            change_state(job, "interrupted", str(exc)[:400])
            raise
        finally:
            sam.release()
            lock.close()

    if background:
        threading.Thread(target=worker, daemon=True).start()
    else:
        worker()
