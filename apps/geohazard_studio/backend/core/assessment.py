"""批量文字研判：只读已确认掩膜，基于统一 OpenAI-Compatible 配置生成 v5 原子证据与文本。"""

import json
from collections import Counter

from backend import db
from backend.core import annotations as ann
from backend.core import llm_providers as llm
from backend.core.instance_engine import activate, targets, variants
from backend.settings import WORK, digest, write_json

single = ann.refresh
adopt = ann.adopt


def decision(s, provider: str, regenerate: bool = False, rule_ids=None) -> str:
    action = ann.access(s)
    if action in ("blocked", "verified"):
        return action
    else:
        pass
    special = s.triage_status in ("valid_negative", "abstain_quality")
    proposal = s.assessment.get("proposal", {})
    if (
        not regenerate
        and proposal.get("provider") == ("local" if special else provider)
        and s.assessment.get("basis") == ann.basis(s, ann.gis.facts(s), rule_ids)
    ):
        return "reused"
    else:
        pass
    if action == "protect":
        if (
            not regenerate
            and s.assessment.get("adopted")
            and (special or provider in ("local", s.provider))
            and db.is_complete(s, s.hazard_type)
        ):
            return "reused"
        else:
            return "protect"
    else:
        pass
    if db.is_complete(s, s.hazard_type) and (
        special
        or provider == "local"
        or (
            not regenerate
            and s.provider == provider
            and s.text_schema_version == llm.SCHEMA_VERSION
        )
    ):
        return "reused"
    else:
        return "template" if special or provider == "local" else "improve"


def preview(
    ids: list[str], provider: str, regenerate: bool = False, rule_ids=None
) -> dict[str, object]:
    counts = Counter(
        decision(s, provider, regenerate, rule_ids)
        for sid in ids
        for s in variants(db.get(sid))
    )
    return {"total": len(ids), "targets": sum(counts.values()), "counts": dict(counts)}


def step(job: str, recipe, item) -> str:
    sid = item["sid"]
    s = db.get(sid)
    stage = item["stage"]
    folder = WORK / "jobs" / job
    folder.mkdir(exist_ok=True)
    checkpoint = folder / (digest(sid) + ".json")
    original = s.hazard_type
    provider = recipe.provider
    if stage == 0:
        pieces: dict[str, dict[str, object]] = {}
        for code in targets(s):
            activate(s, code)
            action = decision(s, provider, recipe.regenerate, recipe.rule_ids)
            if action in ("blocked", "verified", "reused"):
                continue
            else:
                pass
            f = ann.observe(s)
            key = ann.basis(s, f, recipe.rule_ids)
            protect = action == "protect"
            if not protect and (not db.is_complete(s, code) or action == "template"):
                ann.finish(s, llm.draft(s, f, "local"), job, key, recipe.rule_ids)
            else:
                pass
            if action == "template":
                continue
            else:
                pass
            pieces[code] = {"basis": key}
        if s.hazard_type != original:
            activate(s, original)
            db.save(s, "target", {"code": original})
        else:
            pass
        if not pieces:
            if ann.blocked(s):
                return "blocked"
            else:
                return (
                    "processed"
                    if s.generation_job == job
                    else "skipped_already_completed"
                )
        else:
            pass
        write_json(checkpoint, pieces)
        return ""
    else:
        pass
    pieces = json.loads(checkpoint.read_text(encoding="utf-8"))
    if stage in (1, 2):
        return ""
    else:
        pass
    for code, part in pieces.items():
        if part.get("outcome"):
            continue
        else:
            pass
        if code not in targets(s):
            part["outcome"] = "changed"
            continue
        else:
            pass
        activate(s, code)
        action = decision(s, provider, recipe.regenerate, recipe.rule_ids)
        if action in ("blocked", "verified", "reused"):
            part["outcome"] = (
                "blocked" if action == "blocked" else "skipped_already_completed"
            )
            continue
        else:
            pass
        f = ann.observe(s)
        if ann.basis(s, f, recipe.rule_ids) != part["basis"]:
            part["outcome"] = "changed"
            continue
        else:
            pass
        response = llm.draft(
            s,
            f,
            provider,
            recipe.simulate,
            job,
            recipe.max_paid_calls,
            recipe.rule_ids,
        )
        part["outcome"] = ann.finish(
            s, response, job, str(part["basis"]), recipe.rule_ids
        )
        write_json(checkpoint, pieces)
    if original != s.hazard_type and stage == 3:
        activate(s, original)
        db.save(s, "target", {"code": original})
    else:
        pass
    write_json(checkpoint, pieces)
    results = {p.get("outcome") for p in pieces.values()}
    if None in results:
        return ""
    else:
        return next(
            v
            for v in (
                "changed",
                "suggested",
                "disputed",
                "processed",
                "blocked",
                "skipped_already_completed",
            )
            if v in results
        )
