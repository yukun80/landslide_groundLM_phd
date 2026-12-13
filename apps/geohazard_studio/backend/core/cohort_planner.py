"""按原图冻结成员。抽样、审核进度和导出采用同一份工作集。"""

import json
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal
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
    splits: list[Literal["train", "val", "test"]] = ["train", "val", "test"]
    shortfall_policy: Literal["strict_fail", "redistribute_proportional"] = (
        "strict_fail"
    )

    @model_validator(mode="after")
    def valid(self):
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


def member_ids(cohort_id: str) -> list[str]:
    with db.connect() as con:
        if not con.execute(
            "select 1 from cohort_plans where id=?", (cohort_id,)
        ).fetchone():
            raise ValueError("工作集不存在")
        return [
            r[0]
            for r in con.execute(
                "select sid from cohort_members where cohort_id=? order by ordinal",
                (cohort_id,),
            )
        ]


def select(plan: Plan, allowed: set[str] | None = None) -> tuple[dict, list]:
    rows = candidates()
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
        elif allowed is not None and r["id"] not in allowed:
            ignored["unavailable"] += 1
        else:
            pool.append(r)
    # 使用同一个全库索引检查跨划分冲突，避免按来源抽样漏掉其它来源。
    risk = (
        audit_scope({r["id"] for r in pool}, cases=read_cases())["leaks"]
        if pool
        else {}
    )
    groups = defaultdict(list)
    for r in pool:
        if r["id"] in risk:
            ignored["duplicate"] += 1
        else:
            groups[source_key(r)].append(r)
    return sample_groups(plan, groups, ignored)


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

                picked.extend(sorted(layers[k], key=rank)[: goals[k]])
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
        if con.execute(
            "select 1 from cohort_plans where name=?", (plan.name,)
        ).fetchone():
            raise ValueError("工作集名称已存在，请使用新名称")
        versions = dict(
            con.execute("select id,json_extract(summary,'$.version') from catalog")
        )
        if any(versions.get(s["id"]) != s["version"] for s in chosen):
            raise ValueError("预演后样本已更新")
        con.execute(
            "insert into cohort_plans values (?,?,?,?,?)",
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


def plans(cohort_id: str = "") -> list:
    with db.connect() as con:
        result = []
        for row in con.execute(
            "select * from cohort_plans where ?='' or id=? order by rowid desc",
            (cohort_id, cohort_id),
        ):
            count = con.execute(
                """select count(*) total,
                count(*) filter(where json_extract(summary,'$.triage_status') in ('quarantined','excluded_invalid')) blocked,
                count(*) filter(where json_extract(summary,'$.reviewed_targets')>=max(1,json_array_length(summary,'$.hazard_types'))
                 and stale=0 and json_extract(summary,'$.triage_status') not in ('quarantined','excluded_invalid')) reviewed
                from cohort_members m join catalog c on m.sid=c.id where m.cohort_id=?""",
                (row["id"],),
            ).fetchone()
            result.append(
                dict(
                    cohort_id=row["id"],
                    name=row["name"],
                    recipe=json.loads(row["recipe"]),
                    preview=json.loads(row["preview"]),
                    **dict(count),
                )
            )
    return result
