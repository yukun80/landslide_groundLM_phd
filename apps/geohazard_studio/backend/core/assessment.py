"""研判只读现有掩码。独立回答按批次、原图和灾种暂存，采纳前核对版本。"""

import json
from collections import Counter

from backend import db
from backend.core import annotations as ann
from backend.core import joint_vision as joint
from backend.core import llm_providers as llm
from backend.core.instance_engine import activate, targets, variants
from backend.settings import WORK, digest, write_json

single = ann.refresh
adopt = ann.adopt

PROVIDERS = ("local", "qwen", "xiaomi", "dual_local", "deepseek_vision")


def decision(s, provider, regenerate=False, rule_ids=None):
    action = ann.access(s)
    if action in ("blocked", "verified"):
        return action
    special = s.triage_status in ("valid_negative", "abstain_quality")
    proposal = s.assessment.get("proposal", {})
    if (
        not regenerate
        and proposal.get("provider") == ("local" if special else provider)
        and s.assessment.get("basis") == ann.basis(s, ann.gis.facts(s), rule_ids)
    ):
        return "reused"
    if action == "protect":
        if (
            not regenerate
            and s.assessment.get("adopted")
            and (special or provider in ("local", s.provider))
            and db.is_complete(s, s.hazard_type)
        ):
            return "reused"
        return "protect"
    if db.is_complete(s, s.hazard_type) and (
        special or provider == "local" or (not regenerate and s.provider == provider)
    ):
        return "reused"
    return "template" if special or provider == "local" else "improve"


def preview(ids, provider, regenerate=False, rule_ids=None):
    counts = Counter(
        decision(s, provider, regenerate, rule_ids)
        for sid in ids
        for s in variants(db.get(sid))
    )
    return {"total": len(ids), "targets": sum(counts.values()), "counts": dict(counts)}


def step(job, recipe, item):
    sid = item["sid"]
    s = db.get(sid)
    stage = item["stage"]
    folder = WORK / "jobs" / job
    folder.mkdir(exist_ok=True)
    checkpoint = folder / (digest(sid) + ".json")
    original = s.hazard_type
    provider = recipe.provider
    if stage == 0:
        pieces = {}
        for code in targets(s):
            activate(s, code)
            action = decision(s, provider, recipe.regenerate, recipe.rule_ids)
            if action in ("blocked", "verified", "reused"):
                continue
            f = ann.observe(s)
            key = ann.basis(s, f, recipe.rule_ids)
            protect = action == "protect"
            if not protect and (not db.is_complete(s, code) or action == "template"):
                ann.finish(s, llm.draft(s, f, "local"), job, key, recipe.rule_ids)
            if action == "template":
                continue
            pieces[code] = {
                "basis": key,
                "views": {},
            }
        if s.hazard_type != original:
            activate(s, original)
            db.save(s, "target", {"code": original})
        if not pieces:
            if ann.blocked(s):
                return "blocked"
            return (
                "processed" if s.generation_job == job else "skipped_already_completed"
            )
        write_json(checkpoint, pieces)
        return ""
    pieces = json.loads(checkpoint.read_text())
    if stage in (1, 2) and provider != "dual_local":
        return ""
    for code, part in pieces.items():
        if part.get("outcome"):
            continue
        if code not in targets(s):
            part["outcome"] = "changed"
            continue
        activate(s, code)
        action = decision(s, provider, recipe.regenerate, recipe.rule_ids)
        if action in ("blocked", "verified", "reused"):
            part["outcome"] = (
                "blocked" if action == "blocked" else "skipped_already_completed"
            )
            continue
        f = ann.observe(s)
        if ann.basis(s, f, recipe.rule_ids) != part["basis"]:
            part["outcome"] = "changed"
            continue
        if stage in (1, 2):
            if s.triage_status != "active":
                continue
            kind = "xiaomi" if stage == 1 else "qwen"
            if kind not in part["views"]:
                part["views"][kind] = joint.independent(
                    s, f, kind, recipe.simulate, recipe.rule_ids
                )
        else:
            if provider == "dual_local" and s.triage_status == "active":
                response = joint.combine(
                    s, f, part["views"], recipe.simulate, recipe.rule_ids
                )
            else:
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
                s, response, job, part["basis"], recipe.rule_ids
            )
        write_json(checkpoint, pieces)
    if original != s.hazard_type and stage == 3:
        activate(s, original)
        db.save(s, "target", {"code": original})
    write_json(checkpoint, pieces)
    results = {p.get("outcome") for p in pieces.values()}
    if None in results:
        return ""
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
