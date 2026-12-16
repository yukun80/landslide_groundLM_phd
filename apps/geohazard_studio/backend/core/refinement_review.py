"""以已入库原图为单位预览和核对。预览仅保留轻量摘要，采纳后由原任务表恢复。"""

import base64
import hmac
import io
import json
import os
import secrets
import threading
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from backend import db
from backend.core import mask_refinement as refine
from backend.core import numbering
from backend.core.cohort_planner import source_key
from backend.core.instance_engine import source_signature
from backend.core.quality_triage import pending_mask
from backend.core.raster_engine import instance_pixels, optical
from backend.schemas import SampleRecord, operator_name
from backend.settings import WORK, digest

if TYPE_CHECKING:
    from backend.core.batch_runner import Recipe


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_key: str = ""
    selected_ids: list[str] | None = Field(None, min_length=1, max_length=500)
    job: str = ""
    status: str = ""
    split: str = ""
    layer: str = ""
    q: str = ""
    hazard: str = ""
    quality: Literal[
        "", "hard", "warning", "stale", "risk", "pending", "historical"
    ] = ""
    area: Literal["", "0", "1", "2"] = ""
    old_template: bool = False
    triage: str = ""
    drafting: str = ""
    mask_filter: str = ""
    sort: Literal["risk", "mask", "created"] = "risk"


class Scope(Filters):
    source_key: str = Field(pattern=r"^(id|name):.+$")


class Navigation(Filters):
    cohort_id: str = ""
    all_active: bool = False


def navigation(filters):
    with db.connect() as con:
        return db.mask_order(con, **filters.model_dump())


def guard(con, recipe):
    scope = recipe.review_scope
    rev = (
        db.active_cohort(con, recipe.cohort_id)["revision"]
        if recipe.cohort_id
        else None
    )
    if (
        scope.job
        and not con.execute(
            "select 1 from batch_jobs where id=?", (scope.job,)
        ).fetchone()
    ):
        raise ValueError("限定任务不存在，请重新选择")
    name = None
    if scope.source_key.startswith("id:"):
        row = con.execute(
            "select name from sources where id=?", (scope.source_key[3:],)
        ).fetchone()
        name = row[0] if row else None
    return digest(
        json.dumps(
            [
                rev,
                recipe.cohort_id,
                recipe.scope_mode,
                scope.model_dump(),
                recipe.simulate,
                name,
            ],
            sort_keys=True,
        )
    )


def resolve(con, recipe, *, allow_empty=False):
    scope = recipe.review_scope
    marker = guard(con, recipe)
    if recipe.scope_stamp and recipe.scope_stamp != marker:
        raise ValueError("工作集或来源已变化，请重新预检")
    rows = db.selected_rows(
        con,
        **scope.model_dump(),
        cohort_id=recipe.cohort_id,
        all_active=recipe.scope_mode == "all_active",
    )
    ids = {r[0]: json.loads(r[1])["version"] for r in rows}
    if not ids and not allow_empty:
        raise ValueError("所选来源与筛选范围内没有图片，请重新选择")
    if len(ids) > recipe.max_samples:
        raise ValueError("范围超过样本上限，不会截断名单")
    return ids, marker


def membership_conflicts(recipe, ids, con=None):
    """工作集的原始来源、划分和已冻结的导入划分必须一致。"""
    if con is None:
        with db.connect() as connection:
            return membership_conflicts(recipe, ids, connection)
    rows = con.execute(
        """
            select c.id from catalog c
            left join cohort_members m on m.sid=c.id and m.cohort_id=?
            left join source_assignments a on a.path=json_extract(c.signature,'$.path')
            where c.id in (select value from json_each(?)) and (
               (?!='' and (m.sid is null or m.split!=c.split or
                 m.source!=coalesce(nullif(json_extract(c.summary,'$.source_id'),''),c.source)))
               or (a.path is not null and (a.split!=c.split or
                 a.source_id!=coalesce(json_extract(c.summary,'$.source_id'),'')))
            )""",
        (recipe.cohort_id, json.dumps(ids), recipe.cohort_id),
    )
    return {row[0] for row in rows}


def stamp(s):
    return {
        "sid": s.id,
        "version": s.version,
        "revision": s.revision,
        "key": s.refinement.get("key", ""),
        "signature": s.source_signature,
        "source": source_key({"source_id": s.source_id, "source": s.source}),
        "split": s.split,
        "mask_hash": s.mask_revision_hash,
    }


def inspect_sample(s, conflict=False, running=False):
    result = {
        **stamp(s),
        "name": s.key,
        "can_keep": False,
        "data_conflict": conflict,
        "pending": db.mask_state(s) not in ("confirmed", "blocked"),
        "labels": numbering.labels(s),
        "total": len(s.working_instances),
        "risk": s.refinement.get("risk", ""),
        "accept": [],
        "kept": {},
        "missing": [],
        "reasons": [],
    }

    def outcome(state, reason):
        return {**result, "state": state, "reason": reason}

    if conflict:
        return outcome("conflict", "重复、来源或划分冲突，需单图核对")
    state = db.mask_state(s)
    if state == "blocked":
        return outcome("blocked", "隔离、排除或已拒绝")
    if state == "confirmed":
        return outcome("confirmed", "已确认或已完成负例、拒答处置")
    if running:
        return outcome("running", "该图正在处理")
    if not s.quality_checked:
        return outcome("blocked", "请先完成入库质检")
    if s.candidate:
        return outcome("manual", "有未处理的交互候选，请先单图核对")
    if pending_mask(s) or not s.working_instances:
        return outcome("manual", "缺少有效实例，请先补标或完成处置")
    try:
        if source_signature(s) != s.source_signature:
            return outcome("blocked", "源文件发生改变")
    except OSError:
        return outcome("blocked", "源文件不可读取")
    if not s.quality_metrics.get("readable", True):
        return outcome("blocked", "光学图不可读取")
    result["can_keep"] = True
    if s.revision or any(o.source == "manual" for o in s.working_instances):
        return outcome("manual", "已有编辑，可核对后保留")
    if state == "failed":
        return outcome("failed", "精修失败，可重试")
    allowed = {o.instance_id for o in refine.eligible_instances(s)}
    if not allowed:
        return outcome("manual", "没有可精修的实例")
    if not result["key"]:
        return outcome("new", "待生成建议")
    try:
        report = refine.cached(s)
        rows = {r["instance_id"]: r for r in report["items"]}
        missing = sorted(allowed - rows.keys())
        result["missing"] = missing
        blocked = False
        for o in s.working_instances:
            n = o.instance_id
            row = rows.get(n)
            if n not in allowed:
                result["kept"][n] = "已核验或受保护"
            elif row is None:
                result["kept"][n] = "尚未处理"
            else:
                reason = row.get("reason", "")
                if row["risk"] == "high":
                    result["risk"] = "high"
                if row.get("conflict", "重叠" in reason):
                    blocked = True
                if row.get("proposal"):
                    result["accept"].append(n)
                else:
                    result["kept"][n] = reason or "无可用结果"
                if reason:
                    result["reasons"].append(f"{result['labels'][n]} {reason}")
        if blocked:
            return outcome("conflict", "存在重叠，需单图核对")
        if missing:
            return outcome("partial", "未运行的实例须先补跑或转单图")
        if not result["accept"]:
            unchanged = all(rows[i].get("reason") == "未改变" for i in allowed)
            return outcome(
                "unchanged" if unchanged else "manual",
                "建议均未改变" if unchanged else "无可采用结果",
            )
        try:
            refine.replacements(s, set(result["accept"]), report)
        except ValueError as error:
            return outcome("conflict", str(error))
        return outcome("ready", "可采用并确认整图")
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        IndexError,
        AttributeError,
    ) as error:
        return outcome("broken", f"缓存不可用，请重新生成 · {error}")


GENERATE = {"new", "partial", "broken", "failed"}


@dataclass
class Preview:
    recipe: "Recipe"
    rows: dict
    marker: str
    page: tuple | None = None


# 只缓存最近访问的摘要。页面持有可核验的副本，关页即丢弃。
_previews = OrderedDict()
_choices = OrderedDict()
_lock = threading.Lock()


class PreviewMissing(ValueError):
    pass


@lru_cache(maxsize=1)
def workspace_key():
    path = WORK / "database" / ".review-key"
    if not path.exists():
        # 同时启动时只有一份完整密钥能成为本工作区的凭据。
        with NamedTemporaryFile(dir=path.parent) as temp:
            temp.write(secrets.token_bytes(32))
            temp.flush()
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
    key = path.read_bytes()
    if len(key) != 32:
        raise ValueError("无法核实当前工作区，请检查工作区文件")
    return key


def seal(purpose, token, payload):
    message = f"studio-review-v1/{purpose}/{token}/".encode() + payload
    return hmac.digest(workspace_key(), message, "sha256")


def pack(view, token, purpose):
    # 保留原顺序和当时的决定。摘要没有像素、轮廓或原图，不能用新名单代替。
    raw = json.dumps(
        [view.recipe.model_dump(mode="json"), view.rows],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    payload = zlib.compress(raw, level=1)
    return base64.b64encode(seal(purpose, token, payload) + payload).decode()


def unpack(token, purpose, recovery, recipe_type):
    raw = base64.b64decode(recovery, validate=True)
    payload = raw[32:]
    if not hmac.compare_digest(raw[:32], seal(purpose, token, payload)):
        raise ValueError("核对记录与工作区或原名单不符，请重新预检")
    data, rows = json.loads(zlib.decompress(payload))
    recipe = recipe_type.model_validate(data)
    with db.connect() as con:
        if recipe.scope_stamp != guard(con, recipe):
            raise ValueError("工作集或来源已变化，请重新预检")
    return Preview(recipe, rows, recipe.scope_stamp)


def remember(cache, value, key=None):
    key = key or secrets.token_hex(16)
    with _lock:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > 12:
            cache.popitem(last=False)
    return key


def recall(cache, key):
    with _lock:
        if key not in cache:
            raise PreviewMissing("后台已清理临时预览，请恢复当前核对范围")
        cache.move_to_end(key)
        return cache[key]


def preview(recipe, ids, conflicts):
    with db.connect() as con:
        con.execute("begin")
        current, marker = resolve(con, recipe)
        if list(current) != ids:
            raise ValueError("预检范围发生变化，请重试")
        busy = {
            r[0]
            for r in con.execute("""select distinct sid from batch_job_items i join batch_jobs j
          on i.job=j.id where j.state='running' and i.stage<4 and i.error=''""")
        }
        rows = {}
        for (raw,) in con.execute(
            "select record from samples where id in (select value from json_each(?))",
            (json.dumps(ids),),
        ):
            s = SampleRecord.model_validate_json(raw)
            rows[s.id] = inspect_sample(s, s.id in conflicts, s.id in busy)
        source_total, source_done = con.execute(
            "select count(*),count(*) filter(where json_extract(summary,'$.mask_state')='confirmed') from catalog where "
            + db.SOURCE_KEY
            + "=? and json_extract(summary,'$.mask_state')!='blocked'"
            + (
                " and id in (select sid from cohort_members where cohort_id=?)"
                if recipe.cohort_id
                else ""
            ),
            (recipe.review_scope.source_key, recipe.cohort_id)
            if recipe.cohort_id
            else (recipe.review_scope.source_key,),
        ).fetchone()
    rows = {sid: rows[sid] for sid in ids}
    counts = Counter(r["state"] for r in rows.values())
    targets = [r for r in rows.values() if r["state"] in GENERATE]
    issue = ""
    if targets:
        try:
            refine.identity(recipe.simulate)
        except ValueError as exc:
            issue = str(exc)
    frozen = recipe.model_copy(update={"scope_stamp": marker})
    view = Preview(frozen, rows, marker)
    token = remember(_previews, view)
    return {
        "preview_key": token,
        "recovery": pack(view, token, "preview"),
        "counts": dict(counts),
        "source_total": source_total,
        "source_done": source_done,
        "available": sum(
            bool(r["accept"]) and r["state"] in ("ready", "partial")
            for r in rows.values()
        ),
        "total": len(rows),
        "targets": len(targets),
        "instances": sum(r["total"] for r in rows.values()),
        "high": sum(r["risk"] == "high" for r in rows.values()),
        "ready_high": sum(
            r["risk"] == "high" and r["state"] == "ready" for r in rows.values()
        ),
        "issue": issue,
    }


def generation(con, recipe):
    view = recall(_previews, recipe.preview_key)
    members, marker = resolve(con, recipe)
    if (
        marker != view.marker
        or list(members) != list(view.rows)
        or any(r["version"] != members[sid] for sid, r in view.rows.items())
    ):
        raise ValueError("范围或图片版本变化，请重新预检")
    rows = view.rows
    if recipe.page_key:
        page = view.page
        if not page or page[0] != recipe.page_key:
            raise ValueError("筛选已变化，请重新预检")
        rows = {i: view.rows[i] for i in page[2] if view.rows[i]["state"] in GENERATE}
        if not rows:
            raise ValueError("当前筛选没有待生成图片")
    recipe.scope_stamp = marker
    return [
        {"sid": sid, "version": r["version"], "state": r["state"], "name": r["name"]}
        for sid, r in rows.items()
    ]


def view_page(token, page, size):
    rows = list(recall(_previews, token).rows.values())
    return {"total": len(rows), "items": rows[(page - 1) * size : page * size]}


class ReviewPage(BaseModel, extra="forbid"):
    page: int = Field(ge=1)
    size: Literal[25, 50, 100, 200, 500]
    group: Literal[
        "pending",
        "ready",
        "overlap",
        "unusable",
        "manual",
        "blocked",
        "skipped",
        "confirmed",
        "all",
    ] = "pending"
    risk: Literal["", "high", "medium", "low", "unknown"] = ""
    skipped: list[str] = Field(default_factory=list)


def group_of(row):
    state = row["state"]
    if row["data_conflict"] or state in ("running", "blocked"):
        return "blocked"
    if state == "conflict":
        return "overlap"
    if state in ("ready", "confirmed"):
        return state
    if state == "manual" and (not row["can_keep"] or not row["key"]):
        return "manual"
    return "unusable"


def queue_page(token, query: ReviewPage):
    view = recall(_previews, token)
    skipped = set(query.skipped)
    counts = Counter()
    selected = []
    for sid, row in view.rows.items():
        if query.risk and query.risk != (row["risk"] or "unknown"):
            continue
        groups = {"all", group_of(row)}
        if row["pending"]:
            groups.add("pending")
            if sid in skipped:
                groups.add("skipped")
        counts.update(groups)
        if query.group in groups:
            selected.append(row)
    total = len(selected)
    page = min(query.page, max(1, (total + query.size - 1) // query.size))
    items = selected[(page - 1) * query.size : page * query.size]
    key = digest(token + query.model_dump_json())
    view.page = (key, {r["sid"] for r in items}, [r["sid"] for r in selected])
    ready = [r for r in selected if r["state"] == "ready"]
    return {
        "page_key": key,
        "page": page,
        "total": total,
        "items": items,
        "counts": dict(counts),
        "order": [r["sid"] for r in selected],
        "proofs": {
            r["sid"]: single_proof(token, view.marker, r)
            for r in selected
            if r["state"] not in ("blocked", "running") and not r["data_conflict"]
        },
        "ready": len(ready),
        "high": sum(r["risk"] == "high" for r in ready),
        "targets": sum(r["state"] in GENERATE for r in selected),
    }


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    all_eligible: bool = False
    page_key: str = ""
    keep_ids: list[str] = Field(default_factory=list, max_length=500)
    seen: list[str] = Field(default_factory=list)
    ids: list[str] = Field(default_factory=list, max_length=500)
    exclude: list[str] = Field(default_factory=list)
    reviewer: str = Field(default="", max_length=80)


def summarize(token, selection):
    view = recall(_previews, token)
    rows = view.rows
    keep = set(selection.keep_ids)
    if selection.page_key:
        page = view.page
        if not page or page[0] != selection.page_key:
            raise ValueError("页面已变化，请重新选择")
        rows = {i: rows[i] for i in page[2]}
        if not (keep | set(selection.ids)) <= page[1]:
            raise ValueError("仅能提交当前页的明确选择")
    elif keep:
        raise ValueError("保留当前掩膜须从当前页选择")
    if selection.all_eligible:
        if keep or selection.ids or not set(selection.exclude) <= rows.keys():
            raise ValueError("跨页选择与预检范围不符")
        adopt = {i for i, r in rows.items() if r["state"] == "ready"} - set(
            selection.exclude
        )
    else:
        adopt = set(selection.ids)
        if not adopt <= rows.keys() or selection.exclude or adopt & keep:
            raise ValueError("图片超出预检范围或同时选择了两种决定")
    if any(not rows[i]["can_keep"] for i in keep):
        raise ValueError("有图片不能保留当前掩膜，请单图处理")
    ids = adopt | keep
    if not ids or any(rows[i]["state"] != "ready" for i in adopt):
        raise ValueError("请选择有实际变化且无冲突的建议")
    with db.connect() as con:
        con.execute("begin")
        current, _ = resolve(con, view.recipe, allow_empty=True)
    if any(current.get(i) != rows[i]["version"] for i in ids):
        raise ValueError("所选图片已变化，请重新预检")
    picked = {
        i: {
            **r,
            "decision": "keep" if i in keep else "refine",
            "accept": [] if i in keep else r["accept"],
        }
        for i, r in rows.items()
        if i in ids
    }
    seen = set(selection.seen)
    changed = sum(len(r["accept"]) for r in picked.values())
    decision = Preview(
        view.recipe.model_copy(update={"reviewer": operator_name(selection.reviewer)}),
        picked,
        view.marker,
    )
    ticket = remember(_choices, decision)
    return {
        "ticket": ticket,
        "recovery": pack(decision, ticket, "decision"),
        "selected": len(ids),
        "adopted": len(adopt),
        "retained": len(keep),
        "changed": changed,
        "kept": sum(r["total"] for r in picked.values()) - changed,
        "high": sum(r["risk"] == "high" for r in picked.values()),
        "unseen": [r["name"] for i, r in picked.items() if i not in seen],
        "high_names": [r["name"] for r in picked.values() if r["risk"] == "high"],
        "skipped": dict(
            Counter(
                r["reason"]
                for r in rows.values()
                if not r["can_keep"] and r["state"] != "ready"
            )
        ),
        "unselected": sum(r["can_keep"] or r["state"] == "ready" for r in rows.values())
        - len(ids),
    }


def choice(ticket):
    return recall(_choices, ticket)


def restore(token, recovery, recipe_type, page):
    view = unpack(token, "preview", recovery, recipe_type)
    remember(_previews, view, token)
    if page:
        queue_page(token, page)


def difference(token, sid, mode):
    row = recall(_previews, token).rows.get(sid)
    if not row:
        raise ValueError("不在预检名单中")
    s = db.get(sid)
    if (
        any(row[k] != v for k, v in stamp(s).items())
        or source_signature(s) != s.source_signature
    ):
        raise ValueError("样本已变化，请重新预检")
    rgb = optical(s)
    if mode != "rgb":
        changed = {}
        if row["key"] and row["accept"] and row["state"] != "broken":
            changed = {
                r["instance_id"]: refine.Instance.model_validate(r["proposal"])
                for r in refine.cached(s)["items"]
                if r["instance_id"] in row["accept"]
            }
        before = instance_pixels(s, s.working_instances)
        after = instance_pixels(
            s, [changed.get(o.instance_id, o) for o in s.working_instances]
        )
        for region, color in (
            (before & after, (255, 112, 79)),
            (after & ~before, (255, 220, 57)),
            (before & ~after, (255, 48, 147)),
        ):
            rgb[region] = rgb[region] * 0.48 + np.array(color) * 0.52
        if mode == "crop" and (before ^ after).any():
            y, x = np.where(before ^ after)
            pad = max(10, int(max(np.ptp(x), np.ptp(y)) * 0.15))
            rgb = rgb[
                max(0, y.min() - pad) : y.max() + pad + 1,
                max(0, x.min() - pad) : x.max() + pad + 1,
            ]
    image = Image.fromarray(rgb)
    size = 420 if mode in ("thumb", "rgb") else 1400
    image.thumbnail((size, size))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def single_proof(token, marker, row):
    # 可先编辑、撤销再确认。版本和拟采用实例由 confirm 单独核对。
    identity = [marker, row["sid"], row["signature"], row["source"], row["split"]]
    return seal("single", token, json.dumps(identity).encode()).hex()


def single_scope(token, s, recipe=None, proof=""):
    if recipe is None:
        view = recall(_previews, token)
        recipe = view.recipe
        row = view.rows.get(s.id)
        if (
            row
            and row["state"] not in ("blocked", "running")
            and not row["data_conflict"]
        ):
            proof = single_proof(token, view.marker, row)
    if not recipe.review_scope or not proof:
        raise ValueError("当前图片不在可确认范围，或存在来源与划分冲突")

    def validate(con, saved):
        marker = guard(con, recipe)
        if not hmac.compare_digest(proof, single_proof(token, marker, stamp(saved))):
            raise ValueError("工作集、来源或原图已变化，请重新核对")
        if membership_conflicts(recipe, [saved.id], con) or (
            recipe.review_scope.job
            and not con.execute(
                "select 1 from batch_job_items where job=? and sid=?",
                (recipe.review_scope.job, saved.id),
            ).fetchone()
        ):
            raise ValueError("任务、工作集成员或划分已变化，请重新核对")

    with db.connect() as con:
        validate(con, s)
    return recipe, validate


def apply_decision(job, recipe, item):
    planned = json.loads(item["input"])
    sample = db.get(item["sid"])
    live = inspect_sample(sample)
    if any(live[k] != planned[k] for k in stamp(sample)):
        return "changed"
    keeping = planned.get("decision") == "keep"
    if keeping:
        if (
            not live["can_keep"]
            or planned["accept"]
            or live["state"] != planned["state"]
        ):
            return "skip_" + live["state"]
    elif (
        live["state"] != "ready"
        or live["accept"] != planned["accept"]
        or live["risk"] != planned["risk"]
    ):
        return "skip_" + live["state"]
    change = refine.Decision(
        **{k: planned[k] for k in ("version", "revision", "key", "accept")},
        reviewer=recipe.reviewer,
    )

    def receipt(con, saved):
        if guard(con, recipe) != recipe.scope_stamp:
            raise ValueError("工作集或来源已变化")
        if source_signature(saved) != planned["signature"]:
            raise ValueError("源文件已改变，未确认")
        if membership_conflicts(recipe, [saved.id], con):
            raise ValueError("工作集成员或划分已变化，未确认")
        record = {
            **planned,
            "selected_labels": "、".join(live["labels"][i] for i in planned["accept"]),
            "after_version": saved.version,
            "after_revision": saved.revision,
            "time": saved.mask_confirmation["confirmed_at"],
        }
        if not con.execute(
            """update batch_job_items set stage=4,outcome='accepted',input=?
            where job=? and seq=? and sid=? and stage<4 and error=''""",
            (json.dumps(record, ensure_ascii=False), job, item["seq"], saved.id),
        ).rowcount:
            raise ValueError("决定已提交，请刷新")

    try:
        refine.confirm(
            sample,
            change,
            receipt=receipt,
            batch_detail={
                "job": job,
                "seq": item["seq"],
                "method": "source_review",
                "risk": planned["risk"],
                "before_version": planned["version"],
                "before_revision": planned["revision"],
                "after_version": planned["version"] + 1,
            },
        )
    except ValueError:
        if db.get(sample.id).version != planned["version"]:
            return "changed"
        raise
    return "accepted"


def undo(job, seq):
    with db.connect() as con:
        row = con.execute(
            """select sid,input from batch_job_items
            where job=? and seq=? and outcome='accepted'""",
            (job, seq),
        ).fetchone()
    if not row:
        raise ValueError("没有可撤销的成功记录")
    s = db.get(row["sid"])
    planned = json.loads(row["input"])
    if (
        s.version != planned["after_version"]
        or s.revision != planned["after_revision"]
        or s.mask_confirmation.get("confirmed_at") != planned["time"]
        or db.running(s.id)
    ):
        raise ValueError("有后续操作，不能从此批次撤销")
    if planned.get("decision") == "keep":
        return refine.withdraw_keep(s, planned["after_version"])
    from backend.schemas import Edit

    return db.edit(s, Edit(action="undo", revision=s.revision, version=s.version))
