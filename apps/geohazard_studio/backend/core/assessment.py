"""研判只读现有掩码。独立回答按批次、原图和灾种暂存，采纳前核对版本。"""

import json
from collections import Counter

from backend import db
from backend.core import annotations as ann
from backend.core import joint_vision as joint
from backend.core import llm_providers as llm
from backend.core import local_runtime, prompt_templates, rag_workshop
from backend.core.instance_engine import activate, source_signature, targets, variants
from backend.core.quality_triage import eligible
from backend.settings import WORK, digest, write_json

PROVIDERS = ("local", "qwen", "xiaomi", "dual_local", "deepseek_vision")


def manual(s):
    if s.manual_text is not None:
        return s.manual_text
    if not s.review.answers:
        return False
    # 旧库保守处理。仅当有证据表明当前文字由机器写入且之后没有人工保存，才自动覆盖。
    with db.connect() as con:
        last = con.execute(
            """select action,detail from audit where id=? and action in ('draft','review')
        and coalesce(json_extract(detail,'$.hazard_type'),'landslide')=? order by rowid desc limit 1""",
            (s.id, s.hazard_type),
        ).fetchone()
    return (
        not last
        or last[0] == "review"
        or json.loads(last[1]).get("answers") != s.review.answers
    )


def decision(s, provider, regenerate=False):
    if (
        not eligible(s)
        or s.review.status == "Rejected"
        or "疑似重复" in s.quality_flags
    ):
        return "blocked"
    if s.reviewed_hash or s.review.status in ("Approved", "Abstain"):
        return "verified"
    special = s.triage_status in ("valid_negative", "abstain_quality")
    proposal = s.assessment.get("proposal", {})
    if not regenerate and proposal.get("provider") == (
        "local" if special else provider
    ):
        return "reused"
    if manual(s):
        return "protect"
    if db.is_complete(s, s.hazard_type) and (
        special or provider == "local" or (not regenerate and s.provider == provider)
    ):
        return "reused"
    return "template" if special or provider == "local" else "improve"


def preview(ids, provider, regenerate=False):
    counts = Counter(
        decision(s, provider, regenerate) for sid in ids for s in variants(db.get(sid))
    )
    return {"total": len(ids), "targets": sum(counts.values()), "counts": dict(counts)}


def basis(s, f, rule_ids):
    info, selected = llm.evidence(s, f, rule_ids)
    return digest(
        json.dumps(
            [
                s.mask_revision_hash,
                s.basis_revision,
                s.triage_status,
                s.source_signature,
                f.model_dump(),
                info,
                [rag_workshop.rule_digest(r) for r in selected],
                prompt_templates.library()[s.hazard_type],
            ],
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def finish(s, f, response, job, protect):
    if source_signature(s) != s.source_signature:
        raise ValueError("原图已变化，未采用结果")
    if protect:
        # 保留已采用文字的来源和独立回答，建议单独展示，不流入导出。
        s.manual_text = True
        s.assessment = {
            **s.assessment,
            "proposal": response,
            "facts": digest(f.model_dump_json()),
            "mask": s.mask_revision_hash,
            "revision": s.basis_revision,
            "job": job,
        }
        db.save(
            s,
            "suggestion",
            {"provider": response["provider"], "job": job, "response": response},
        )
        return "suggested"
    ann.apply_draft(s, response, job)
    return "disputed" if response.get("differences") else "processed"


def adopt(s, version):
    item = s.assessment
    if (
        s.version != version
        or not item.get("proposal")
        or not eligible(s)
        or s.review.status in ("Approved", "Abstain", "Rejected")
    ):
        raise ValueError("记录已变化或没有可采用的建议")
    f = ann.observe(s)
    if (s.mask_revision_hash, s.basis_revision, digest(f.model_dump_json())) != (
        item["mask"],
        item["revision"],
        item["facts"],
    ):
        raise ValueError("研判依据已变化，请重新生成")
    return ann.apply_draft(s, item["proposal"], item["job"])


def single(s, provider, simulated):
    if not eligible(s) or s.review.status in ("Approved", "Abstain", "Rejected"):
        raise ValueError("该样本不能研判")
    f = ann.observe(s)
    protect = manual(s) or bool(s.reviewed_hash)
    with local_runtime.session():
        if provider == "dual_local" and s.triage_status == "active":
            views = {
                kind: joint.independent(s, f, kind, simulated)
                for kind in ("xiaomi", "qwen")
            }
            response = joint.combine(s, f, views, simulated)
        else:
            response = llm.draft(s, f, provider, simulated)
    response["outcome"] = finish(s, f, response, "", protect)
    return response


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
            action = decision(s, provider, recipe.regenerate)
            if action in ("blocked", "verified", "reused"):
                continue
            f = ann.observe(s)
            protect = action == "protect"
            if not protect and (not db.is_complete(s, code) or action == "template"):
                ann.apply_draft(s, llm.draft(s, f, "local"), job)
            if action == "template":
                continue
            pieces[code] = {
                "basis": basis(s, f, recipe.rule_ids),
                "views": {},
                "protect": protect,
            }
        if s.hazard_type != original:
            activate(s, original)
            db.save(s, "target", {"code": original})
        if not pieces:
            if (
                not eligible(s)
                or s.review.status == "Rejected"
                or "疑似重复" in s.quality_flags
            ):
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
        action = decision(s, provider, recipe.regenerate)
        if action in ("blocked", "verified", "reused"):
            part["outcome"] = (
                "blocked" if action == "blocked" else "skipped_already_completed"
            )
            continue
        f = ann.observe(s)
        if basis(s, f, recipe.rule_ids) != part["basis"]:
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
            part["outcome"] = finish(s, f, response, job, part["protect"] or manual(s))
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
