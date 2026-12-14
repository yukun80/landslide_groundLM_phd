"""按原图冻结成员。抽样、审核进度和导出采用同一份工作集。"""

import json
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend import db
from backend.core.leakage_audit import audit_scope
from backend.core.quality_triage import BLOCKED
from backend.settings import digest


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(default="临时切片", min_length=1, max_length=100)
    mode: Literal["quota_subset", "full_active"] = "quota_subset"
    target_total: int = Field(default=0, ge=0)
    seed: int = 42
    quota_type: Literal["percent", "count"] = "percent"
    quotas: dict[str, Decimal] = {}
    stratify: Literal["none", "split", "hazard_type", "modality_group"] = "none"
    prefer_quality: bool = False
    positive_only: bool = False
    guard_training: bool = False
    aim_80_10_10: bool = False
    balance_prefix: bool = False
    within_cohort: str = ""
    exclude_cohort: str = ""
    splits: list[Literal["train", "val", "test"]] = ["train", "val", "test"]
    shortfall_policy: Literal["strict_fail", "redistribute_proportional"] = (
        "strict_fail"
    )

    @model_validator(mode="after")
    def valid(self):
        if self.within_cohort and self.within_cohort == self.exclude_cohort:
            raise ValueError("不能同时限定和排除同一个工作集")
        if not self.splits:
            raise ValueError("请选择至少一个数据划分")
        if self.mode == "full_active":
            if self.quotas or self.target_total:
                raise ValueError("全量集请勿同时填写配额")
            return self
        if (
            not self.target_total
            or not self.quotas
            or any(not k or v < 0 for k, v in self.quotas.items())
        ):
            raise ValueError("请填写目标总量和各来源非负配额")
        if self.quota_type == "count" and any(
            v != int(v) for v in self.quotas.values()
        ):
            raise ValueError("精确配额须为整数")
        if sum(self.quotas.values()) != (
            100 if self.quota_type == "percent" else self.target_total
        ):
            raise ValueError("比例合计必须为 100%，条数合计须等于目标数")
        return self


def allocation(total: int, weights: dict) -> dict:
    denominator = sum(weights.values())
    if not denominator:
        return dict.fromkeys(weights, 0)
    exact = {k: Decimal(total) * v / denominator for k, v in weights.items()}
    result = {k: int(v) for k, v in exact.items()}
    order = sorted(weights, key=lambda k: (result[k] - exact[k], k))
    for k in order[: total - sum(result.values())]:
        result[k] += 1
    return result


def candidates():
    with db.connect() as con:
        return [
            json.loads(r[0])
            for r in con.execute("select summary from catalog order by id")
        ]


def source_key(r: dict) -> str:
    return r.get("source_id") or r["source"]


def guarded(cohort_id: str) -> bool:
    if not cohort_id:
        return False
    with db.connect() as con:
        return bool(
            json.loads(db.active_cohort(con, cohort_id)["recipe"]).get("guard_training")
        )


def member_ids(cohort_id: str) -> list[str]:
    with db.connect() as con:
        con.execute("BEGIN")
        db.active_cohort(con, cohort_id)
        return [
            r[0]
            for r in con.execute(
                "select sid from cohort_members where cohort_id=? order by ordinal",
                (cohort_id,),
            )
        ]


def select(plan: Plan, allowed: set[str] | None = None) -> tuple[dict, list]:
    rows = candidates()
    if plan.within_cohort:
        members = set(member_ids(plan.within_cohort))
        allowed = members if allowed is None else members & allowed
    excluded = set(member_ids(plan.exclude_cohort)) if plan.exclude_cohort else set()
    pool = []
    ignored = Counter()
    for r in rows:
        if r["split"] not in plan.splits:
            continue
        if not r.get("quality_checked"):
            ignored["unchecked"] += 1
        elif r["triage_status"] in BLOCKED:
            ignored[r["triage_status"]] += 1
        elif r["review"]["status"] == "Rejected":
            ignored["rejected"] += 1
        elif r["id"] in excluded:
            ignored["reserved"] += 1
        elif plan.positive_only and (
            r["triage_status"] != "active"
            or not r["raw_mask_nonempty"]
            or not r["fraction"]
        ):
            ignored["nonpositive"] += 1
        elif allowed is not None and r["id"] not in allowed:
            ignored["unavailable"] += 1
        else:
            pool.append(r)
    # 使用同一个全库索引检查跨划分冲突，避免按来源抽样漏掉其它来源。
    risk = (
        audit_scope(
            {r["id"] for r in pool},
            cases=read_cases(),
            strict_training=plan.guard_training,
        )["leaks"]
        if pool
        else {}
    )
    groups = defaultdict(list)
    for r in pool:
        if r["id"] in risk:
            historical = any("training_key" in hit["checks"] for hit in risk[r["id"]])
            ignored["training_key" if historical else "duplicate"] += 1
        else:
            groups[source_key(r)].append(r)
    return sample_groups(plan, groups, ignored)


def desired_splits(total: int, available: Counter) -> dict:
    """保留冻结划分，在各组容量内优先接近 8:1:1。"""
    goals = allocation(total, {0: 8, 1: 1, 2: 1})
    keys = ("train", "val", "test")
    result = {k: min(available[k], goals[i]) for i, k in enumerate(keys)}
    while left := total - sum(result.values()):
        room = {k: available[k] - n for k, n in result.items() if available[k] > n}
        if not room:
            raise ValueError("可用数量不足")
        for key, n in allocation(left, room).items():
            result[key] += n
    return result


def sample_groups(plan: Plan, groups: dict, ignored: Counter) -> tuple[dict, list]:
    weights = plan.quotas
    capacity = {k: len(groups[k]) for k in sorted(set(groups) | set(weights))}
    targets = (
        capacity.copy()
        if plan.mode == "full_active"
        else allocation(plan.target_total, weights)
    )
    counts = {k: min(capacity[k], v) for k, v in targets.items()}
    goal = sum(targets.values())
    if plan.shortfall_policy == "redistribute_proportional":
        while left := goal - sum(counts.values()):
            extra = {k: w for k, w in weights.items() if w and counts[k] < capacity[k]}
            if not extra:
                break
            for k, n in allocation(left, extra).items():
                counts[k] = min(capacity[k], counts[k] + n)
    picked = []
    for source in sorted(counts):
        layers = defaultdict(list)
        for r in groups[source]:
            second = ""
            if plan.stratify == "hazard_type":
                second = "+".join(sorted(r["hazard_types"]))
            elif plan.stratify == "modality_group":
                second = "+".join(sorted(r["available_modalities"]))
            layers[(r["split"], second)].append(r)
        # 先在原有划分内确定目标条数，再在各划分内分配二级配额。
        per_split = allocation(
            counts[source], Counter(r["split"] for r in groups[source])
        )
        if plan.aim_80_10_10 and plan.mode == "quota_subset":
            per_split = desired_splits(
                counts[source], Counter(r["split"] for r in groups[source])
            )
        for split in sorted(per_split):
            goals = allocation(
                per_split[split],
                {k: len(v) for k, v in layers.items() if k[0] == split},
            )
            for k in sorted(goals):

                def rank(r):
                    priority = (
                        (not r.get("raw_mask_good"), not r.get("raw_mask_nonempty"))
                        if plan.prefer_quality
                        else ()
                    )
                    return priority, digest(f"{plan.seed}:{r['id']}"), r["id"]

                ranked = sorted(layers[k], key=rank)
                if plan.balance_prefix:
                    buckets = Counter()

                    def turn(row, buckets=buckets):
                        prefix = Path(row["key"]).stem.split("_", 1)[0]
                        buckets[prefix] += 1
                        return buckets[prefix]

                    ranked.sort(key=turn)
                picked.extend(ranked[: goals[k]])
    selected = len(picked)
    tasks = sum(len(r["hazard_types"]) or 1 for r in picked)
    calls = sum(
        max(0, (len(r["hazard_types"]) or 1) - r.get("completed_targets", 0))
        for r in picked
        if r["triage_status"] == "active"
    )
    distribution = {
        k: {
            "available": v,
            "target": targets.get(k, 0),
            "selected": counts.get(k, 0),
            "shortage": max(0, targets.get(k, 0) - v),
            "redistributed": max(0, counts.get(k, 0) - targets.get(k, 0)),
        }
        for k, v in capacity.items()
    }
    fingerprint = digest(
        plan.model_dump_json()
        + json.dumps(
            [distribution, [(r["id"], r["version"]) for r in picked]], sort_keys=True
        )
    )
    return {
        "sources": distribution,
        "selected": selected,
        "target": goal,
        "shortage": goal - selected,
        "can_lock": bool(selected and selected == goal),
        "ignored": dict(ignored),
        "tasks": tasks,
        "max_text_calls": calls,
        "split_distribution": dict(Counter(r["split"] for r in picked)),
        "split_percent": {
            key: round(
                100 * sum(r["split"] == key for r in picked) / max(selected, 1), 2
            )
            for key in ("train", "val", "test")
        },
        "source_splits": {
            key: dict(Counter(r["split"] for r in picked if source_key(r) == key))
            for key in counts
        },
        "fingerprint": fingerprint,
    }, picked


def read_cases():
    from backend.core import rag_workshop as rag

    path = rag.FOLDER / "cases.json"
    return (
        json.loads(path.read_text())
        if path.is_file()
        else rag.reference("rag/cases.json")
    ).get("cases", [])


def create(plan: Plan, fingerprint: str) -> dict:
    report, chosen = select(plan)
    if not report["can_lock"]:
        raise ValueError("可用原图不足，请调整配额或缺口策略")
    if report["fingerprint"] != fingerprint:
        raise ValueError("预演后数据或配方已改变，请重新预演")
    key = uuid.uuid4().hex[:16]
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        for ref in (plan.within_cohort, plan.exclude_cohort):
            if ref:
                db.active_cohort(con, ref)
        if con.execute(
            "select 1 from cohort_plans where name=? and deleted_at is null",
            (plan.name,),
        ).fetchone():
            raise ValueError("工作集名称已存在，请使用新名称")
        versions = dict(
            con.execute("select id,json_extract(summary,'$.version') from catalog")
        )
        if any(versions.get(s["id"]) != s["version"] for s in chosen):
            raise ValueError("预演后样本已更新")
        con.execute(
            "insert into cohort_plans(id,name,created,recipe,preview) values (?,?,?,?,?)",
            (
                key,
                plan.name,
                datetime.now(UTC).isoformat(),
                plan.model_dump_json(),
                json.dumps(report, ensure_ascii=False),
            ),
        )
        con.executemany(
            "insert into cohort_members values(?,?,?,?,?)",
            (
                (key, r["id"], i, source_key(r), r["split"])
                for i, r in enumerate(chosen)
            ),
        )
    return dict(cohort_id=key, name=plan.name, **report)


def counts(con, cohort_id: str) -> dict:
    return dict(
        con.execute(
            """select count(*) total,
        count(*) filter(where json_extract(summary,'$.triage_status') in ('quarantined','excluded_invalid')) blocked,
        count(*) filter(where json_extract(summary,'$.mask_state')='confirmed') mask_confirmed,
        count(*) filter(where json_extract(summary,'$.mask_state') in ('high','medium','low','confirmed')) mask_ready,
        count(*) filter(where json_extract(summary,'$.mask_state')!='blocked') mask_total,
        count(*) filter(where json_extract(summary,'$.completed_targets')>0 and stale=0) drafted,
        count(*) filter(where json_extract(summary,'$.reviewed_targets')>=max(1,json_array_length(summary,'$.hazard_types'))
         and stale=0 and json_extract(summary,'$.triage_status') not in ('quarantined','excluded_invalid')) reviewed
        from cohort_members m join catalog c on m.sid=c.id where m.cohort_id=?""",
            (cohort_id,),
        ).fetchone()
    )


def plans(cohort_id: str = "", *, include_members: bool = False) -> list:
    with db.connect() as con:
        con.execute("BEGIN")
        rows = (
            [db.active_cohort(con, cohort_id)]
            if cohort_id
            else con.execute(
                "select * from cohort_plans where deleted_at is null order by rowid desc"
            )
        )
        result = []
        for row in rows:
            item = dict(
                cohort_id=row["id"],
                name=row["name"],
                created=row["created"],
                revision=row["revision"],
                recipe=json.loads(row["recipe"]),
                preview=json.loads(row["preview"]),
                **counts(con, row["id"]),
            )
            if include_members:
                item["members"] = [
                    m[0]
                    for m in con.execute(
                        "select sid from cohort_members where cohort_id=? order by ordinal",
                        (row["id"],),
                    )
                ]
            result.append(item)
    return result


def trash() -> list:
    with db.connect() as con:
        return [
            dict(row)
            for row in con.execute(
                """select id cohort_id,name,created,deleted_at,revision,
            (select count(*) from cohort_members where cohort_id=p.id) total
            from cohort_plans p where deleted_at is not null order by deleted_at desc"""
            )
        ]


def deletion_impact(con, cohort_id: str) -> dict:
    row = db.active_cohort(con, cohort_id)
    linked = [
        dict(r)
        for r in con.execute(
            """select id cohort_id,name,case when json_extract(recipe,'$.within_cohort')=?
        then 'within' else 'exclude' end relation from cohort_plans where deleted_at is null
        and (json_extract(recipe,'$.within_cohort')=? or json_extract(recipe,'$.exclude_cohort')=?)
        order by id""",
            (cohort_id,) * 3,
        )
    ]
    jobs = dict(
        con.execute(
            """select state,count(*) from batch_jobs where json_extract(recipe,'$.cohort_id')=?
        group by state""",
            (cohort_id,),
        )
    )
    impact = dict(
        cohort_id=cohort_id,
        name=row["name"],
        revision=row["revision"],
        **counts(con, cohort_id),
        linked=linked,
        jobs=jobs,
        can_delete=not (jobs.get("running") or jobs.get("queued")),
    )
    impact["fingerprint"] = digest(json.dumps(impact, sort_keys=True))
    return impact


def move_to_trash(cohort_id: str, fingerprint: str) -> dict:
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        impact = deletion_impact(con, cohort_id)
        if not impact["can_delete"]:
            raise ValueError("工作集有运行或排队中的批次，请先暂停或等待完成")
        if impact["fingerprint"] != fingerprint:
            raise ValueError("工作集或关联任务已变化，请重新确认删除")
        now = datetime.now(UTC).isoformat()
        con.execute(
            "update cohort_plans set deleted_at=?,revision=revision+1 where id=?",
            (now, cohort_id),
        )
        con.execute(
            "insert into cohort_events values(?,?,?,?,?)",
            (cohort_id, impact["revision"] + 1, now, "delete", impact["name"]),
        )
    return {"cohort_id": cohort_id, "deleted_at": now}


class Restore(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    revision: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=100)


def restore(cohort_id: str, request: Restore) -> dict:
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "select * from cohort_plans where id=?", (cohort_id,)
        ).fetchone()
        if not row or not row["deleted_at"] or request.revision != row["revision"]:
            raise ValueError("回收站记录已变化，请刷新后重试")
        name = request.name or row["name"]
        if con.execute(
            "select 1 from cohort_plans where name=? and deleted_at is null", (name,)
        ).fetchone():
            raise ValueError("已有同名工作集，请填写其他名称后恢复")
        con.execute(
            """update cohort_plans set name=?,recipe=json_set(recipe,'$.name',?),
                    deleted_at=null,revision=revision+1 where id=?""",
            (name, name, cohort_id),
        )
        con.execute(
            "insert into cohort_events values(?,?,?,?,?)",
            (
                cohort_id,
                request.revision + 1,
                datetime.now(UTC).isoformat(),
                "restore",
                name,
            ),
        )
    return {"cohort_id": cohort_id, "name": name}
