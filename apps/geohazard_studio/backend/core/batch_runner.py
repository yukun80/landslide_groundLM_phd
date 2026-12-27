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
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from backend import db
from backend.core import (
    assessment,
    mask_refinement,
    provider_profiles as profiles,
    source_plan,
)
from backend.core import cohort_planner as cohorts
from backend.core import refinement_review as review
from backend.core.adapters import SCENES, from_line, generic, ingest, scene
from backend.core.annotations import access, blocked, observe, refresh, set_osm
from backend.core.hazard_taxonomy import require
from backend.core.instance_engine import (
    activate,
    from_png,
    source_signature,
    store_candidate,
    targets,
    variants,
)
from backend.core.leakage_audit import audit_scope
from backend.core.mask_quality import assess
from backend.core.model_requests import BudgetStop, segment
from backend.core.quality_triage import BLOCKED, Thresholds, pending_mask
from backend.core.raster_engine import mask, observed
from backend.core.sam2_service import sam
from backend.schemas import DraftProvider, Edit, ImportRequest, Prompt, SampleRecord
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
    all_items: bool = False
    selected_rgb: list[str] = Field(default_factory=list, max_length=10000)
    preview_key: str = ""
    index: str = ""
    windows: dict[str, tuple[int, int, int, int]] = {}
    enable_osm: bool = False
    mask_policy: Literal["keep", "candidate", "required"] = "candidate"
    auto_replace_low_quality: bool = False
    minimum_area_px: int = Field(default=1, ge=1)
    threshold: float = Field(default=0.6, ge=0, le=1)
    max_fragments: int = Field(default=100, ge=1)
    consistency: bool = False
    provider: str | None = None

    @model_validator(mode="after")
    def validate_split(self):
        if self.provider is not None and not profiles.is_valid_draft_provider(
            self.provider
        ):
            raise ValueError(f"模型通道 {self.provider} 已停用或未配置")
        else:
            pass
        if self.hazard_type:
            require(self.hazard_type)
        if self.selected_rgb and (
            self.source != "generic_dir"
            or not self.source_id
            or self.offset
            or self.all_items
            or len(self.selected_rgb) != len(set(self.selected_rgb))
        ):
            raise ValueError("抽样清单必须对应一个已登记目录，不能重复或混用导入范围")
        if self.all_items and (self.source != "generic_dir" or self.offset):
            raise ValueError("全部导入只适用于从头扫描的登记目录")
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


def retired_provider(recipe):
    retired = profiles.RETIRED_PROVIDERS
    sources = recipe.get("source_options")
    datasets = recipe.get("datasets")
    groups = [recipe, recipe.get("options")]
    if isinstance(sources, dict):
        groups.extend(sources.values())
    if isinstance(datasets, list):
        groups.extend(datasets)
    return any(
        isinstance(item, dict) and str(item.get("provider")) in retired
        for item in groups
    )


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    datasets: list[Dataset] = Field(default_factory=list, max_length=500)
    scope_mode: Literal["datasets", "cohort", "all_active"] = "datasets"
    cohort_id: str = ""
    catalog_only: bool = False
    assessment_only: bool = False
    refinement_only: bool = False
    review_scope: review.Scope | None = None
    preview_key: str = ""
    page_key: str = ""
    scope_stamp: str = ""
    confirmation: bool = False
    reviewer: str = Field("", max_length=80)
    regenerate: bool = False
    confirm_upload: bool = False
    options: dict = {}
    source_options: dict[str, dict] = {}

    @model_validator(mode="before")
    @classmethod
    def available_models(cls, data):
        if isinstance(data, dict) and retired_provider(data):
            raise ValueError(
                "配方包含已停用模型，请重新选择模型后新建任务。原任务与结果已保留。"
            )
        return data

    @model_validator(mode="after")
    def scope(self, info: ValidationInfo):
        if self.review_scope and not self.refinement_only:
            raise ValueError("来源筛选仅限精修，文字任务须核对整组")
        if not self.review_scope and (
            self.preview_key or self.page_key or self.scope_stamp or self.confirmation
        ):
            raise ValueError("缺少按来源精修的范围")
        if (
            self.scope_mode == "datasets"
            and not self.datasets
            and not self.catalog_only
        ):
            raise ValueError("请指定目录或工作集")
        if self.scope_mode != "datasets" and self.datasets:
            raise ValueError("按已入库范围运行时不能同时扫描目录")
        if (self.scope_mode == "cohort") != bool(self.cohort_id):
            raise ValueError("工作集与执行范围不一致")
        if (
            self.scope_mode != "datasets"
            or not self.datasets
            or (
                self.catalog_only
                and any(d.source == "generic_dir" for d in self.datasets)
            )
        ) and "max_samples" not in self.model_fields_set:
            self.max_samples = 1000000
        if not profiles.is_valid_draft_provider(self.provider):
            raise ValueError(f"模型通道 {self.provider} 已停用或未配置")
        else:
            pass
        is_paid_provider = (
            self.provider != "local" and profiles.get_profile(self.provider).is_paid
        )
        if (
            is_paid_provider
            and not self.refinement_only
            and self.scope_mode != "datasets"
        ):
            self.assessment_only = True
        else:
            pass
        if self.refinement_only and (
            self.scope_mode == "datasets"
            or self.catalog_only
            or self.assessment_only
            or self.options
            or self.source_options
            or self.max_paid_calls
            or self.confirm_upload
            or self.provider != "local"
            or self.regenerate
            or self.rule_ids
            or self.pause_before_text
        ):
            raise ValueError(
                "精修仅限已入库的工作集或全量活跃图像，不接受文字、付费和自动替换选项"
            )
        if self.assessment_only:
            if (
                self.scope_mode == "datasets"
                or self.catalog_only
                or self.options
                or self.source_options
            ):
                raise ValueError(
                    "批量研判仅处理已有工作集或活跃样本，请移除目录和分割选项"
                )
            if (
                is_paid_provider
                and not self.simulate
                and not self.confirm_upload
                and not (info.context or {}).get("preview")
            ):
                raise ValueError("请明确确认上传图片和提示词")
        for opts in [self.options, *self.source_options.values()]:
            self.policy(opts)
        return self

    @staticmethod
    def policy(opts):
        if set(opts) - {
            "enable_osm",
            "mask_policy",
            "auto_replace_low_quality",
            "threshold",
            "max_fragments",
            "consistency",
            "provider",
        }:
            raise ValueError("已有工作集仅接受处理选项")
        return Dataset(source="GeoTIFF", **opts)

    max_samples: int = Field(default=24, ge=1, le=1000000)
    max_paid_calls: int = Field(default=0, ge=0, le=1000000)
    provider: DraftProvider = "local"
    simulate: bool = False
    pause_before_text: bool = False
    refine_sam2: bool = True
    rule_ids: list[str] | None = None


def parse(text: str, *, preview: bool = False) -> Recipe:
    if len(text) > 2000000:
        raise ValueError("配方过大")
    try:
        return Recipe.model_validate(yaml.safe_load(text), context={"preview": preview})
    except yaml.YAMLError as exc:
        raise ValueError(f"配方格式有误 {exc}") from exc


def inputs(d: Dataset, limit: int) -> list[dict]:
    base = d.base()
    count = min(d.count, limit)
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


def existing_ids(recipe: Recipe) -> list[str]:
    if recipe.review_scope:
        with db.connect() as con:
            con.execute("begin")
            return list(review.resolve(con, recipe)[0])
    if recipe.scope_mode == "cohort":
        ids = cohorts.member_ids(recipe.cohort_id)
    elif recipe.catalog_only:
        ids = [r["id"] for r in cohorts.candidates() if not r["quality_checked"]]
    else:
        rows = cohorts.candidates()
        if any(not r.get("quality_checked") for r in rows):
            raise ValueError("请先运行只入库质检，补查旧样本")
        ids = [
            r["id"]
            for r in rows
            if r["triage_status"] not in BLOCKED and r["review"]["status"] != "Rejected"
        ]
    if len(ids) > recipe.max_samples:
        raise ValueError("范围超过样本上限，请提高上限或另建小集，未截断成员")
    return ids


def check_masks(recipe, ids):
    audit = audit_scope(set(ids), strict_training=cohorts.guarded(recipe.cohort_id))
    if recipe.review_scope:
        for sid in review.membership_conflicts(recipe, ids):
            audit["leaks"].setdefault(sid, []).append(
                {"target": sid, "checks": ["source_or_split"]}
            )
        audit["leaks_found"] = sum(map(len, audit["leaks"].values()))
    conflicts = set(audit["leaks"])
    with db.connect() as con:
        states = dict(
            con.execute(
                """select id,json_extract(summary,'$.mask_state') from catalog
            where id in (select value from json_each(?))""",
                (json.dumps(ids),),
            )
        )
    missing = [
        i
        for i in ids
        if (recipe.scope_mode != "datasets" or i not in conflicts)
        and states.get(i) not in ("confirmed", "blocked")
    ]
    return audit, missing


def preview_assessment(recipe: Recipe) -> dict:
    if recipe.catalog_only or recipe.scope_mode == "datasets":
        raise ValueError("预检仅适用于已入库的图像")
    ids = existing_ids(recipe)
    audit, missing = check_masks(recipe, ids)
    conflicts = set(audit["leaks"])
    if recipe.review_scope:
        return review.preview(recipe, ids, conflicts)
    usable = [i for i in ids if i not in conflicts]
    if recipe.refinement_only:
        return {
            **mask_refinement.preview(usable, recipe.simulate),
            "total": len(ids),
            "conflicts": len(conflicts),
        }
    result = assessment.preview(
        usable,
        recipe.provider,
        recipe.regenerate,
        recipe.rule_ids,
    )
    return {
        **result,
        "total": len(ids),
        "conflicts": len(conflicts),
        "pending_masks": len(missing),
    }


def create_job(
    recipe: Recipe, *, ticket: str = "", decision: review.Preview | None = None
) -> str:
    recipe = Recipe.model_validate(recipe)
    if recipe.confirmation and not ticket:
        raise ValueError("确认任务只能来自已预览的决定")
    if recipe.refinement_only and not ticket:
        mask_refinement.identity(recipe.simulate)
    if recipe.simulate and not profile:
        raise ValueError("请使用独立测试工作区运行模拟配方，避免影响正式审核")
    job = ticket or uuid.uuid4().hex[:16]
    items = []
    plans = []
    for i, d in enumerate(recipe.datasets):
        remaining = recipe.max_samples - len(items)
        if d.source_id and d.source == "generic_dir":
            current = generic.lookup(d.source_id)
            if current != d.directory:
                raise ValueError("登记内容已变化，请重新选择")
        d.root = str(d.base())
        if d.source == "generic_dir":
            rows = list(generic.scan(d.directory))
            plan = source_plan.prepare(d.directory, rows)
            if plan["issues"]:
                raise ValueError(f"无法确定划分，请预检并修正清单 {plan['issues']}")
            if d.preview_key and plan["preview_key"] != d.preview_key:
                raise ValueError("目录、登记信息或划分已变化，请重新预检")
            if d.selected_rgb:
                by_name = {row["paths"]["RGB"]: row for row in rows}
                if not set(d.selected_rgb) <= by_name.keys():
                    raise ValueError("抽样清单中的图像已不在登记范围，请重新预演")
                selected = [by_name[path] for path in d.selected_rgb]
            else:
                selected = rows if d.all_items else rows[d.offset : d.offset + d.count]
            if not selected:
                raise ValueError(f"{d.directory.name} 所选范围内没有图像")
            if len(selected) > remaining:
                raise ValueError("登记目录的张数超过任务上限，请调整总样本上限")
            plans.append((d, rows))
        else:
            if not remaining:
                break
            selected = inputs(d, remaining)
        for row in selected:
            items.append((job, len(items), json.dumps({"dataset": i, **row})))
    if recipe.review_scope:
        if ticket:
            choice = decision or review.choice(ticket)
            if choice.recipe != recipe:
                raise ValueError("确认范围与预览不一致")
            recipe = recipe.model_copy(update={"confirmation": True})
            items = [
                (job, i, json.dumps(r, ensure_ascii=False))
                for i, r in enumerate(choice.rows.values())
            ]
        elif not recipe.preview_key:
            raise ValueError("请先预检按来源精修的范围")
    elif recipe.scope_mode != "datasets" or not recipe.datasets:
        ids = existing_ids(recipe)
        if not recipe.refinement_only and not recipe.catalog_only:
            _, missing = check_masks(recipe, ids)
            if missing:
                raise ValueError(
                    f"还有 {len(missing)} 张掩膜未确认，请先在样本库核对整组掩膜"
                )
        items = [(job, i, json.dumps({"sid": sid})) for i, sid in enumerate(ids)]
    if not items and not recipe.review_scope:
        raise ValueError("没有可用样本")
    with db.connect() as con:
        con.execute("begin immediate")
        if recipe.cohort_id:
            db.active_cohort(con, recipe.cohort_id)
        if recipe.review_scope:
            if ticket:
                if review.guard(con, recipe) != recipe.scope_stamp or not items:
                    raise ValueError("工作集或来源已变化，请重新预检")
            else:
                items = [
                    (job, i, json.dumps(r))
                    for i, r in enumerate(review.generation(con, recipe))
                ]
        for d, rows in plans:
            if d.source_id:
                record = con.execute(
                    "select record from sources where id=?", (d.source_id,)
                ).fetchone()
                if (
                    not record
                    or generic.Source.model_validate_json(record[0]) != d.directory
                ):
                    raise ValueError("登记已移除或更新，请刷新")
            source_plan.freeze(con, d.source_id, rows)
        con.execute(
            "insert into batch_jobs (id,recipe,state,created) values(?,?,?,?)",
            (job, recipe.model_dump_json(), "queued", datetime.now(UTC).isoformat()),
        )
        con.executemany(
            "insert into batch_job_items(job,seq,input,sid) values(?,?,?,?)",
            [(*v, json.loads(v[2]).get("sid")) for v in items],
        )
    return job


def import_item(d: Dataset, row: dict) -> SampleRecord:
    if d.source == "generic_dir":
        s = generic.sample(
            d.directory,
            row["paths"],
            d.source_id,
            row.get("split", ""),
            row.get("history"),
        )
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
        or s.refinement
        or db.mask_state(s) == "confirmed"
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


def existing_sample(d: Dataset, row: dict) -> SampleRecord | None:
    if d.source != "generic_dir":
        return None
    base = d.base()
    paths = {k: str(within(base, v)) for k, v in row["paths"].items()}
    if row.get("path", paths["RGB"]) != paths["RGB"]:
        raise ValueError("原图位置发生变化，请核对登记目录")
    with db.connect() as con:
        found = con.execute(
            """select id from catalog where json_extract(signature,'$.path')=?
            and json_extract(signature,'$.window') is null""",
            (paths["RGB"],),
        ).fetchone()
    if not found:
        return None
    s = db.get(found[0])
    if d.mask_policy == "required" and s.original_missing:
        raise ValueError("要求原始掩码")
    if s.split != row.get("split", d.split):
        raise ValueError("原图已归属其他划分")
    if paths != s.paths or (
        s.source_signature and source_signature(s) != s.source_signature
    ):
        raise ValueError(f"{s.key} 源文件或配对已变化，已保留原记录，请核对")
    return s


def step(job: str, recipe: Recipe, item: sqlite3.Row) -> str:
    row = json.loads(item["input"])
    stage = item["stage"]
    if "sid" in row:
        s = db.get(row["sid"])
        d = recipe.policy(
            {**recipe.options, **recipe.source_options.get(s.source_id or s.source, {})}
        )
    else:
        d = recipe.datasets[row["dataset"]]
        if stage == 0:
            s = existing_sample(d, row)
            if s is None:
                s = import_item(d, row)
                if not db.save(
                    s,
                    "import",
                    {
                        "source": s.source,
                        "source_id": s.source_id,
                        "key": s.key,
                        "job": job,
                        "seq": item["seq"],
                    },
                ):
                    s = db.get(s.id)
                    if s.split != row.get("split", d.split):
                        raise ValueError("同一原图被分配至不同划分，已拦截")
        else:
            s = db.get(item["sid"])
    if stage == 0:
        db.check_quality(s)
        if (
            recipe.catalog_only
            or s.triage_status in BLOCKED
            or s.review.status == "Rejected"
        ):
            return s.id
        if source_signature(s) != s.source_signature:
            raise ValueError("源文件发生改变，请重新核对")
        if (
            any(db.is_complete(s, c) for c in targets(s))
            or s.reviewed_hash
            or "sid" in row
        ):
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
        if (
            s.triage_status in BLOCKED
            or s.review.status == "Rejected"
            or (stage > 1 and pending_mask(s))
        ):
            return s.id
        done = {code for code in targets(s) if db.is_complete(s, code)}
        if len(done) == len(targets(s)):
            return s.id
        if s.reviewed_hash and len(targets(s)) == 1:
            return s.id
        if stage == 1:
            if not done and not s.candidate:
                if (
                    "sid" in row
                    and d.consistency
                    and not s.reviewed_hash
                    and s.triage_status == "active"
                    and len(targets(s)) == 1
                ):
                    assess(
                        s,
                        mask(s),
                        observed(s),
                        from_png(s, segment(s, recipe.simulate)["mask"]),
                        d.max_fragments,
                    )
                    db.save(s, "quality", {"flags": s.quality_flags})
                propose(s, d, recipe)
        elif stage == 2:
            status = (
                set_osm(s, d.enable_osm)
                if not (
                    done
                    or s.reviewed_hash
                    or any(h["reviewed_hash"] for h in s.hazard_states.values())
                )
                else {"status": s.osm_status}
            )
            current = s.hazard_type
            for code in targets(s):
                if code in done:
                    continue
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
            current = s.hazard_type
            for code in targets(s):
                if code in done:
                    continue
                activate(s, code)
                if access(s) not in ("verified", "blocked"):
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


def items_page(job, state, page, size):
    condition = {
        "all": "1",
        "accepted": "outcome='accepted'",
        "failed": "error!=''",
        "skipped": "stage=4 and outcome!='accepted' and error=''",
        "pending": "stage<4 and error=''",
    }[state]
    with db.connect() as con:
        con.execute("begin")
        if not con.execute("select 1 from batch_jobs where id=?", (job,)).fetchone():
            raise ValueError("批次不存在")
        source = " from batch_job_items where job=? and " + condition
        total = con.execute("select count(*)" + source, (job,)).fetchone()[0]
        rows = con.execute(
            """select seq,sid,stage,error,outcome,json_extract(input,'$.name') name,
            json_extract(input,'$.risk') risk,json_extract(input,'$.after_version') after_version,
            json_extract(input,'$.after_revision') after_revision,
            json_extract(input,'$.decision') decision,json_extract(input,'$.accept') selected_instances,
            json_extract(input,'$.selected_labels') selected_labels,
            json_extract(input,'$.total') instance_count"""
            + source
            + " order by seq limit ? offset ?",
            (job, size, (page - 1) * size),
        )
        return {
            "items": [dict(r) for r in rows],
            "total": total,
            "page": page,
            "page_size": size,
        }


def failures(job: str) -> list[int]:
    with db.connect() as con:
        return [
            r[0]
            for r in con.execute(
                "select seq from batch_job_items where job=? and error!='' order by seq",
                (job,),
            )
        ]


def status(job: str, *, compact=False) -> dict:
    with db.connect() as con:
        row = con.execute("select * from batch_jobs where id=?", (job,)).fetchone()
        if not row:
            raise ValueError("批次不存在")
        info = dict(row)
        info["recipe"] = json.loads(info["recipe"])
        info["retired_provider"] = retired_provider(info["recipe"])
        cid = info["recipe"].get("cohort_id")
        info["cohort_unavailable"] = bool(
            cid
            and not con.execute(
                "select 1 from cohort_plans where id=? and deleted_at is null", (cid,)
            ).fetchone()
        )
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
        info["outcomes"] = dict(
            con.execute(
                "select outcome,count(*) from batch_job_items where job=? and outcome!='' group by outcome",
                (job,),
            )
        )
        if info["recipe"].get("confirmation"):
            info["retained"] = con.execute(
                "select count(*) from batch_job_items where job=? and outcome='accepted' and json_extract(input,'$.decision')='keep'",
                (job,),
            ).fetchone()[0]
        info["skipped_already_completed"] = info["outcomes"].get(
            "skipped_already_completed", 0
        )
        info["processed"] = sum(
            info["outcomes"].get(k, 0) for k in ("processed", "suggested", "disputed")
        )
        info["failure_count"] = con.execute(
            "select count(*) from batch_job_items where job=? and error!=''", (job,)
        ).fetchone()[0]
        if info["recipe"].get("catalog_only"):
            info["catalog"] = dict(
                con.execute(
                    """
                select count(*) total,
                count(*) filter(where json_extract(a.detail,'$.job')=b.job and json_extract(a.detail,'$.seq')=b.seq) added,
                count(*) filter(where json_extract(c.summary,'$.triage_status')='quarantined') quarantined
                from batch_job_items b join catalog c on c.id=b.sid
                left join audit a on a.id=b.sid and a.action='import'
                where b.job=? and b.stage=4""",
                    (job,),
                ).fetchone()
            )
            info["catalog"]["duplicates"] = (
                info["catalog"]["total"] - info["catalog"]["added"]
            )
        if compact:
            if info["recipe"].get("review_scope"):
                info["recipe"]["review_scope"].pop("selected_ids", None)
            return info
        info["failed"] = [
            dict(r)
            for r in con.execute(
                "select seq,sid,stage,error from batch_job_items where job=? and error!='' order by seq limit 100",
                (job,),
            )
        ]
        return info


def pause(job: str) -> None:
    """旧页面发来的暂停指令不能把已完成的发布来源改为暂停。"""
    with db.connect() as con:
        if not con.execute(
            "update batch_jobs set state='paused',note='' where id=? and state='running'",
            (job,),
        ).rowcount:
            raise ValueError("仅能暂停正在运行的任务，请刷新进度")


def change_state(job: str, state: str, note: str = "") -> None:
    with db.connect() as con:
        if not con.execute(
            "update batch_jobs set state=?,note=? where id=?", (state, note, job)
        ).rowcount:
            raise ValueError("批次不存在")


def process(job: str, recipe: Recipe, retry=None) -> None:
    last_stage = -1
    if recipe.review_scope:
        with db.connect() as con:
            current, _ = review.resolve(con, recipe, allow_empty=True)
            con.executemany(
                """update batch_job_items set stage=4,outcome='changed'
              where job=? and seq=? and stage<4 and error=''""",
                [
                    (job, seq)
                    for seq, sid in con.execute(
                        "select seq,sid from batch_job_items where job=?", (job,)
                    )
                    if sid not in current and (retry is None or seq in retry)
                ],
            )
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
                "select * from batch_job_items where job=? and stage<4 and error=''"
                + (
                    " and seq in (select value from json_each(?))"
                    if retry is not None
                    else ""
                )
                + " order by stage,seq limit 1",
                (job, json.dumps(retry)) if retry is not None else (job,),
            ).fetchone()
        if not item:
            info = status(job, compact=True)
            change_state(
                job,
                "partial"
                if info["failure_count"]
                else "paused"
                if info["done"] < info["total"]
                else "completed",
            )
            return
        stage = item["stage"]
        if stage != last_stage and (
            stage == (0 if recipe.assessment_only or recipe.refinement_only else 1)
            or (stage == 3 and not recipe.assessment_only)
            or (last_stage == -1 and recipe.assessment_only)
        ):
            with db.connect() as con:
                ids = {
                    r[0]
                    for r in con.execute(
                        "select sid from batch_job_items where job=? and sid is not null",
                        (job,),
                    )
                }
            report, missing = check_masks(recipe, list(ids))
            if stage == 3 and recipe.scope_mode == "datasets":
                with db.connect() as con:
                    waiting = {
                        r[0]
                        for r in con.execute(
                            "select sid from batch_job_items where job=? and outcome='pending_review'",
                            (job,),
                        )
                    }
                missing = [sid for sid in missing if sid not in waiting]
            if missing and (recipe.assessment_only or stage == 3):
                change_state(
                    job, "paused", f"还有 {len(missing)} 张掩膜未确认，请逐张核对后继续"
                )
                return
            write_json(WORK / "jobs" / f"{job}-audit.json", report)
            for sid in report["leaks"]:
                if recipe.scope_mode != "datasets":
                    with db.connect() as con:
                        con.execute(
                            "update batch_job_items set outcome='conflict',stage=4 where job=? and sid=? and stage<4 and error=''"
                            + (
                                " and seq in (select value from json_each(?))"
                                if retry is not None
                                else ""
                            ),
                            (job, sid, json.dumps(retry))
                            if retry is not None
                            else (job, sid),
                        )
                    continue
                s = db.get(sid)
                if "疑似重复" not in s.quality_flags:
                    s.quality_flags.append("疑似重复")
                    db.save(s, "duplicate", {"matches": report["leaks"][sid]})
            if recipe.scope_mode != "datasets" and report["leaks"]:
                last_stage = stage
                continue
        if (
            stage == 3
            and last_stage == 2
            and recipe.pause_before_text
            and not recipe.assessment_only
        ):
            change_state(
                job, "paused", "分割与统计已结束。请切换到所选文字服务后继续。"
            )
            return
        if stage != last_stage and stage == 2:
            sam.release()
        last_stage = stage
        started = time.monotonic()
        outcome = ""
        try:
            if recipe.refinement_only:
                sid = item["sid"]
                if recipe.confirmation:
                    outcome = review.apply_decision(job, recipe, item)
                elif recipe.review_scope:
                    s = db.get(sid)
                    live = review.inspect_sample(s)
                    plan = json.loads(item["input"])
                    if live["state"] not in review.GENERATE:
                        outcome = (
                            "reused"
                            if live["state"] in ("ready", "unchanged")
                            else live["state"]
                        )
                    elif plan["state"] not in review.GENERATE or (
                        s.version != plan["version"] and live["state"] != "failed"
                    ):
                        outcome = "changed"
                    else:
                        outcome = mask_refinement.step(s, job, recipe.simulate)
                else:
                    outcome = mask_refinement.step(db.get(sid), job, recipe.simulate)
            elif recipe.assessment_only:
                sid = item["sid"]
                outcome = assessment.step(job, recipe, item)
            else:
                sid = step(job, recipe, item)
                if stage == 0:
                    entry = db.get(sid)
                    if recipe.catalog_only:
                        outcome = "cataloged"
                    elif (
                        entry.triage_status in BLOCKED
                        or entry.review.status == "Rejected"
                    ):
                        outcome = "blocked"
                    elif all(db.is_complete(entry, code) for code in targets(entry)):
                        outcome = "skipped_already_completed"
                elif stage == 1 and pending_mask(db.get(sid)):
                    outcome = "pending_review"
                elif stage == 3:
                    entry = db.get(sid)
                    outcome = (
                        "blocked"
                        if blocked(entry)
                        else "suggested"
                        if any(v.assessment.get("proposal") for v in variants(entry))
                        else "processed"
                        if all(db.is_complete(entry, c) for c in targets(entry))
                        else "pending_review"
                    )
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
                "update batch_job_items set sid=?,stage=?,outcome=?,error=?,seconds=seconds+? where job=? and seq=?",
                (
                    sid,
                    stage if error else 4 if outcome else stage + 1,
                    outcome,
                    error,
                    elapsed,
                    job,
                    item["seq"],
                ),
            )


def recover_interrupted() -> None:
    """服务重启时保留队列进度。命令行仍在运行的任务由同一把锁保护。"""
    with (WORK / "jobs" / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with db.connect() as con:
            con.execute(
                "update batch_jobs set state='interrupted',note='上次运行已中断，点击继续从未完成项恢复。' where state='running'"
            )


def run(
    job: str | Recipe,
    retry: list[int] | None = None,
    background: bool = False,
    max_paid_calls: int | None = None,
    *,
    ticket: str = "",
    decision: review.Preview | None = None,
) -> str:
    lock = (WORK / "jobs" / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise ValueError("单卡已有运行任务，请先暂停") from exc
    try:
        new = isinstance(job, Recipe)
        if new:
            job = create_job(job, ticket=ticket, decision=decision)
        info = status(job)
        # 在修改失败记录、预算或运行状态之前验证旧任务。
        recipe = Recipe.model_validate(info["recipe"])
        if recipe.review_scope:
            with db.connect() as con:
                if review.guard(con, recipe) != recipe.scope_stamp:
                    raise ValueError("原工作集或来源变化，请重新预检")
        if info["cohort_unavailable"]:
            raise ValueError("工作集已移入回收站，请先恢复")
        if (
            not new
            and recipe.scope_mode != "datasets"
            and not (recipe.refinement_only or recipe.catalog_only)
        ):
            with db.connect() as con:
                ids = [
                    r[0]
                    for r in con.execute(
                        "select sid from batch_job_items where job=?", (job,)
                    )
                ]
            _, missing = check_masks(recipe, ids)
            if missing:
                raise ValueError(f"还有 {len(missing)} 张掩膜未确认，请先核对后再继续")
        if recipe.refinement_only and max_paid_calls:
            raise ValueError("精修不使用付费额度")
        if (
            max_paid_calls is not None
            and not info["spent"] <= max_paid_calls <= 1000000
        ):
            raise ValueError("新上限不能低于已占用次数或超过 100 万")
        with db.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if cid := info["recipe"].get("cohort_id"):
                db.active_cohort(con, cid)
            if max_paid_calls is not None:
                recipe.max_paid_calls = max_paid_calls
                info["recipe"]["max_paid_calls"] = max_paid_calls
                con.execute(
                    "update batch_jobs set recipe=? where id=?",
                    (json.dumps(info["recipe"]), job),
                )
            if retry is not None:
                failed = {
                    r[0]
                    for r in con.execute(
                        "select seq from batch_job_items where job=? and error!=''",
                        (job,),
                    )
                }
                if not retry or not set(retry) <= failed:
                    raise ValueError("失败项已变化，请刷新")
                con.executemany(
                    "update batch_job_items set error='' where job=? and seq=?",
                    [(job, i) for i in retry],
                )
            con.execute(
                "update batch_jobs set state='running',note='' where id=?", (job,)
            )

    except Exception:
        lock.close()
        raise

    def worker() -> None:
        try:
            # 保持一个空闲连接，避免每次提交后关闭 WAL 并重复写回整个文件。
            with db.connect() as anchor:
                anchor.execute("select 1 from batch_jobs limit 1").fetchall()
                process(job, recipe, retry)
        except Exception as exc:
            change_state(job, "interrupted", str(exc)[:400])
            raise
        finally:
            if not info["recipe"].get("catalog_only"):
                sam.release()
            lock.close()

    if background:
        threading.Thread(target=worker, daemon=True).start()
    else:
        worker()
    return job
