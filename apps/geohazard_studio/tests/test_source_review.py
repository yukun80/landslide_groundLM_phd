"""来源交集、跨页名单、失败恢复和单图结果对照。"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from solo_pool import backup, cache, failed_job, pool
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate  # noqa: F401

from backend import db
from backend.core import batch_runner as batch
from backend.core import cohort_planner as cp
from backend.core import mask_refinement as mr
from backend.core import quality_triage as qc
from backend.core import refinement_review as rr
from backend.main import app
from backend.schemas import Edit

pytestmark = pytest.mark.usefixtures("isolate")


def scoped(cid="", key="name:坡面", **kwargs):
    return batch.Recipe(
        scope_mode="cohort" if cid else "all_active",
        cohort_id=cid,
        refinement_only=True,
        simulate=True,
        review_scope={"source_key": key, **kwargs},
    )


def lock(name="全部"):
    p = cp.Plan(mode="full_active", name=name)
    return cp.create(p, cp.select(p)[0]["fingerprint"])["cohort_id"]


def accept(recipe, **selection):
    v = batch.preview_assessment(recipe)
    summary = rr.summarize(v["preview_key"], rr.Selection(**selection))
    return summary["ticket"]


def execute(ticket):
    job = batch.run(rr.choice(ticket).recipe, ticket=ticket)
    info = batch.status(job)
    assert info["state"] == "completed", info
    return info["outcomes"]


def test_pages_and_scope_selections(tmp_path, monkeypatch):
    ids = pool(tmp_path)
    backup(tmp_path / "same.sqlite")
    view = batch.preview_assessment(scoped())
    token = view["preview_key"]
    assert view["counts"] == {"ready": 1201}, view
    assert view["targets"] == 0
    with TestClient(app) as c:
        assert c.get("/api/samples").json()["page_size"] == 40
        assert c.get("/api/samples?page_size=501").status_code == 422
        assert len(c.get("/api/samples?page_size=500").json()["items"]) == 500
    for n in (0, 1, 100, 101, 500, 501, 1201):
        with db.connect() as con:
            con.execute(
                "insert into batch_jobs(id,state,created,recipe) values(?, 'completed','', '{}')",
                (str(n),),
            )
            con.executemany(
                "insert into batch_job_items(job,seq,sid,input) values(?,?,?,'{}')",
                [(str(n), i, sid) for i, sid in enumerate(ids[:n])],
            )
        first = db.page(1, 500, job=str(n))
        assert first["total"] == n and len(first["items"]) == min(n, 500)
    for size in (25, 50, 100, 200, 500):
        pages = (len(ids) + size - 1) // size
        if size in (100, 500):
            assert pages == (13 if size == 100 else 3)
        found = []
        for page in range(1, pages + 1):
            listed = db.page(page, size)
            rows = rr.view_page(token, page, size)["items"]
            assert [i["id"] for i in listed["items"]] == [r["sid"] for r in rows]
            found.extend(i["id"] for i in listed["items"])
        assert set(found) == set(ids) and len(found) == len(ids)
        if size == 500:
            assert len(rows) == 201
    first = rr.view_page(token, 1, 100)["items"]
    subset = [i["sid"] for i in first]
    single = rr.summarize(token, rr.Selection(ids=subset))
    assert single["selected"] == 100 and single["high"] == sum(
        i["risk"] == "high" for i in first
    )
    assert execute(single["ticket"]) == {"accepted": 100}
    assert {s.id for s in db.records() if s.mask_confirmation} == set(subset)
    monkeypatch.setattr(db, "DB", tmp_path / "same.sqlite")
    selection = rr.summarize(
        token, rr.Selection(all_eligible=True, exclude=[first[0]["sid"]])
    )
    assert selection["selected"] == 1200 and selection["high"] == view["ready_high"] - (
        first[0]["risk"] == "high"
    )
    assert execute(selection["ticket"]) == {"accepted": 1200}
    assert [s.id for s in db.records() if not s.mask_confirmation] == [first[0]["sid"]]
    print(
        "分页和跨页实写",
        single["selected"],
        single["high"],
        selection["selected"],
        selection["high"],
    )


def test_failures_and_quarantine(tmp_path):
    ids = pool(tmp_path, 501)
    job = failed_job(ids)
    assert batch.status(job, compact=True)["failure_count"] == 205
    rows = batch.items_page(job, "failed", 3, 100)
    assert rows["total"] == 205 and rows["items"][-1]["seq"] == 204
    batch.run(job, [204])
    assert batch.failures(job) == list(range(204))
    batch.run(job, batch.failures(job))
    assert batch.status(job)["done"] == 205 and not batch.failures(job)
    with pytest.raises(ValueError):
        qc.Decision(ids=ids, reason="测试", status="excluded_invalid")
    items = db.page(1, 500)["items"]
    db.decide_many(
        qc.Decision(
            ids=[i["id"] for i in items],
            status="excluded_invalid",
            reason="模糊",
            versions={i["id"]: i["version"] for i in items},
        )
    )
    assert db.page(1, 500, triage="active")["total"] == 1
    assert db.get(db.page(2, 500)["items"][0]["id"]).triage_status == "active"


def test_source_intersection_scope_and_full_reference(tmp_path, monkeypatch):
    group = sample_pool(tmp_path, 3)
    for s, k in zip(group, ["A", "A", "B"], strict=True):
        s.source_id = k
        db.save(s, "registration_fixture", {})
    cid = lock()
    extra = tmp_path / "more"
    extra.mkdir()
    # 第四张属于 A，工作集锁定后才入库。
    import numpy as np
    from PIL import Image

    from backend.core.adapters import generic

    (extra / "rgb").mkdir()
    Image.fromarray(
        np.random.default_rng(83).integers(20, 210, (48, 48, 3), dtype="uint8")
    ).save(extra / "rgb" / "outside.png")
    other = generic.sample(
        generic.Source(name="坡面", root=str(extra), no_mask=True),
        {"RGB": "rgb/outside.png"},
    )
    other.source_id = "A"
    db.save(other, "import", {})
    spec = scoped(cid, "id:A")
    a, b, c = group
    ids = {a.id, b.id}
    assert set(batch.existing_ids(spec)) == ids
    assert {i["key"] for i in db.page(1, 500, cohort_id=cid)["source_groups"]} == {
        "id:A",
        "id:B",
    }
    assert set(
        batch.existing_ids(scoped(cid, "id:A", selected_ids=[a.id, c.id, other.id]))
    ) == {a.id}
    original = mr.suggest
    monkeypatch.setattr(mr, "suggest", lambda *a, **kw: pytest.fail("预检不应调用模型"))
    estimate = batch.preview_assessment(spec)
    assert estimate["total"] == estimate["targets"] == 2
    assert {
        i["sid"] for i in rr.view_page(estimate["preview_key"], 1, 25)["items"]
    } == ids
    spec.preview_key = estimate["preview_key"]
    with pytest.raises(ValueError):
        batch.create_job(
            spec.model_copy(update={"review_scope": rr.Scope(source_key="id:B")})
        )
    with pytest.raises(ValueError):
        batch.preview_assessment(scoped(cid, "id:gone"))
    with pytest.raises(ValueError):
        scoped(cid, "")
    with pytest.raises(ValueError):
        scoped(cid, "id:A", selected_ids=[])
    monkeypatch.setattr(mr, "suggest", original)
    job = batch.run(spec)
    assert {r["sid"] for r in batch.items_page(job, "all", 1, 25)["items"]} == ids
    assert set(batch.existing_ids(scoped(cid, "id:A", job=job))) == ids
    assert all(not db.get(s.id).refinement for s in (other, c))
    assert all(db.get(i).revision == 0 and db.get(i).refinement for i in ids)
    ticket = accept(scoped(cid, "id:A"), all_eligible=True)
    c.phash = a.phash
    db.save(c, "test_other_source_conflict", {})
    assert batch.preview_assessment(scoped(cid, "id:A"))["counts"]["conflict"] == 1
    assert execute(ticket) == {"conflict": 1, "accepted": 1}
    assert [db.get(s.id).revision for s in (a, b, c, other)] == [0, 1, 0, 0]
    text = batch.Recipe(
        scope_mode="cohort", cohort_id=cid, assessment_only=True, simulate=True
    )
    assert batch.preview_assessment(text)["pending_masks"] == 2
    with pytest.raises(ValueError, match="未确认"):
        batch.create_job(text)
    assert not db.is_complete(db.get(b.id), b.hazard_type, True)


def test_ticket_concurrent_change_pause_retry_and_undo(tmp_path, monkeypatch):
    ids = pool(tmp_path, 7)
    cid = lock()
    second = lock("共享")
    ticket = accept(scoped(cid), all_eligible=True)
    planned = list(rr.choice(ticket).rows)
    first, changed, deleted, broken, failed, later, last = planned
    db.edit(db.get(changed), Edit(action="clear", revision=0))
    # 仅模拟隔离目录中的源文件和建议损坏。
    Path(db.get(deleted).paths["RGB"]).write_bytes(b"unreadable")
    from backend.settings import WORK

    (
        WORK / "cache" / ("refine-" + db.get(broken).refinement["key"] + ".json")
    ).write_bytes(b"broken")
    original = mr.confirm

    def intercept(s, *args, **kw):
        if s.id == failed:
            raise OSError("模拟中断")
        out = original(s, *args, **kw)
        if s.id == first:
            batch.pause(ticket)
        return out

    monkeypatch.setattr(mr, "confirm", intercept)
    batch.run(rr.choice(ticket).recipe, ticket=ticket)
    assert batch.status(ticket)["done"] == 1
    batch.run(ticket)
    assert batch.failures(ticket) == [4]
    monkeypatch.setattr(mr, "confirm", original)
    batch.run(ticket, [4])
    assert batch.status(ticket)["outcomes"] == {
        "accepted": 4,
        "changed": 1,
        "skip_blocked": 1,
        "skip_broken": 1,
    }
    assert db.page(1, 500, cohort_id=second, mask_filter="confirmed")["total"] == 4
    with TestClient(app) as client:
        for _ in range(2):
            result = client.post("/api/refinements/confirm", json={"ticket": ticket})
            assert result.status_code == 200 and result.json()["id"] == ticket
        assert (
            client.post(
                "/api/refinements/confirm", json={"ticket": ticket, "ids": ids}
            ).status_code
            == 422
        )
    for sid in (first, failed, later, last):
        assert db.get(sid).revision == 1
        actions = [r["detail"] for r in db.audit(sid) if r["action"] == "mask"]
        assert len(actions) == 1 and actions[0]["job"] == ticket
        assert actions[0]["reviewer"] == "本机用户"
    assert db.get(changed).working_instances == []
    assert not db.get(deleted).mask_confirmation
    assert not db.get(broken).mask_confirmation
    undone = rr.undo(ticket, 0)
    assert undone.revision == 2 and not undone.mask_confirmation and undone.redo
    db.edit(db.get(later), Edit(action="clear", revision=1))
    with pytest.raises(ValueError, match="后续操作"):
        rr.undo(ticket, 5)


def test_discarded_cohort_and_cannot_expand(tmp_path):
    ids = pool(tmp_path, 4)
    cid = lock()
    spec = scoped(cid, selected_ids=ids[:2])
    token = batch.preview_assessment(spec)["preview_key"]
    with pytest.raises(ValueError):
        rr.summarize(token, rr.Selection(ids=ids))
    ticket = rr.summarize(token, rr.Selection(all_eligible=True))["ticket"]
    with db.connect() as con:
        impact = cp.deletion_impact(con, cid)
    cp.move_to_trash(cid, impact["fingerprint"])
    with pytest.raises(ValueError, match="回收站"):
        execute(ticket)
    assert all(not s.revision for s in db.records())


def test_no_changes_partial_and_conflicts(tmp_path):
    s = sample_pool(tmp_path, 2)[0]
    mr.generate(
        s, mr.Request(version=s.version, revision=0, instance_id=1, simulate=True)
    )
    assert rr.inspect_sample(s)["state"] == "partial"
    report = mr.generate(s, mr.Request(version=s.version, revision=0, simulate=True))
    one, two = report["items"]
    assert rr.inspect_sample(s)["state"] == "ready"
    assert rr.inspect_sample(s, running=True)["state"] == "running"
    two["proposal"] = {**one["proposal"], "instance_id": 2, "label": two["label"]}
    cache(s, report)
    assert rr.inspect_sample(s)["state"] == "conflict"
    two.update(proposal=None, reason="极小区域，保留并复核")
    cache(s, report)
    ready = rr.inspect_sample(s)
    assert (
        ready["state"] == "ready"
        and ready["accept"] == [1]
        and list(ready["kept"]) == [2]
    )
    copy = s.model_copy(deep=True)
    one.update(proposal=None, reason="未改变")
    two.update(reason="未改变")
    cache(copy, report)
    assert rr.inspect_sample(copy)["state"] == "unchanged"
    db.save(s, "test_partial", {})
    ticket = accept(scoped(), ids=[s.id])
    assert execute(ticket) == {"accepted": 1}
    after = db.get(s.id)
    assert after.working_instances[1] == s.working_instances[1]
    assert after.working_instances[0] != s.working_instances[0]
    assert after.mask_confirmation["instances"] == [1]


def test_protected_and_missing_local_model(tmp_path, monkeypatch):
    s, fresh = sample_pool(tmp_path, 2)
    mr.generate(s, mr.Request(version=s.version, revision=0, simulate=True))
    monkeypatch.delenv("SAM2_CHECKPOINT", raising=False)
    spec = scoped().model_copy(update={"simulate": False})
    info = batch.preview_assessment(spec)
    assert info["counts"] == {"ready": 1, "new": 1}
    assert "SAM2_CHECKPOINT" in info["issue"]
    assert info["available"] == 1
    assert db.get(fresh.id) == fresh
    key = s.refinement["key"]
    s.candidate = "separate"
    assert rr.inspect_sample(s)["state"] == "manual"
    with pytest.raises(ValueError, match="交互候选"):
        mr.confirm(
            s, mr.Decision(version=s.version, revision=s.revision, key=key, accept=[1])
        )
    fresh.candidate = "unadopted"
    db.save(fresh, "candidate", {})
    mr.confirm(fresh, mr.Decision(version=fresh.version, revision=fresh.revision))
    saved = db.get(fresh.id)
    assert (
        saved.candidate == "unadopted"
        and saved.revision == 0
        and saved.mask_confirmation["decision"] == "keep"
    )
    s.candidate = ""
    s.working_instances[0].source = "manual"
    assert rr.inspect_sample(s)["state"] == "manual"
    for status in (
        "excluded_invalid",
        "quarantined",
        "valid_negative",
        "abstain_quality",
    ):
        s.triage_status = status
        assert rr.inspect_sample(s)["state"] in {"blocked", "confirmed"}
    s = db.get(s.id)
    assert rr.inspect_sample(s)["state"] == "ready"
    assert execute(
        rr.summarize(info["preview_key"], rr.Selection(ids=[s.id]))["ticket"]
    ) == {"accepted": 1}
    assert db.get(s.id).mask_confirmation["reviewer"] == "本机用户"


def test_frozen_split_mismatch_at_submission(tmp_path):
    ids = pool(tmp_path, 3)
    cid = lock()
    spec = scoped(cid)
    ticket = accept(spec, all_eligible=True)
    with db.connect() as con:
        con.execute(
            "update cohort_members set split='test' where cohort_id=? and sid=?",
            (cid, ids[0]),
        )
    assert execute(ticket) == {"conflict": 1, "accepted": 2}
    assert db.get(ids[0]).revision == 0
    assert batch.items_page(ticket, "skipped", 1, 25)["items"][0]["sid"] == ids[0]
    for r in batch.items_page(ticket, "accepted", 1, 25)["items"]:
        assert r["instance_count"] and r["selected_instances"]


def test_keep_mixed_page_and_withdraw_without_undo(tmp_path):
    ids = pool(tmp_path, 26)
    cid = lock()
    spec = scoped(cid)
    second = lock("第二名单")
    edited = db.edit(db.get(ids[0]), Edit(action="delete", instance_id=1, revision=0))
    before = edited.model_dump()
    assert rr.inspect_sample(edited)["can_keep"]
    preview = batch.preview_assessment(spec)
    token = preview["preview_key"]
    with TestClient(app) as client:
        url = f"/api/refinements/{token}/page"
        page = client.post(url, json={"page": 1, "size": 25}).json()
        other = client.post(url, json={"page": 2, "size": 25}).json()
        assert len(other["items"]) == 1
        with pytest.raises(ValueError, match="页面已变化"):
            rr.summarize(
                token,
                rr.Selection(page_key=page["page_key"], keep_ids=[page["order"][0]]),
            )
        with pytest.raises(ValueError, match="当前页"):
            rr.summarize(
                token,
                rr.Selection(page_key=other["page_key"], keep_ids=page["order"][:2]),
            )
        with pytest.raises(ValueError, match="当前页"):
            rr.summarize(token, rr.Selection(keep_ids=[edited.id]))
        overlap = rr.queue_page(token, rr.ReviewPage(page=1, size=25, group="manual"))
        assert overlap["order"] == [edited.id]
        page = rr.queue_page(token, rr.ReviewPage(page=1, size=50))
        key = page["page_key"]
        for invalid in (
            {"all_eligible": True, "keep_ids": [edited.id]},
            {"ids": [ids[1]], "keep_ids": [ids[1]]},
        ):
            with pytest.raises(ValueError):
                rr.summarize(token, rr.Selection(page_key=key, **invalid))
        summary = rr.summarize(
            token,
            rr.Selection(page_key=key, keep_ids=ids[:2], ids=[ids[2]], seen=[ids[0]]),
        )
        assert (
            summary["adopted"] == 1
            and summary["retained"] == 2
            and len(summary["unseen"]) == 2
        )
        assert summary["kept"] == len(edited.working_instances) + 1
        assert db.get(edited.id).model_dump() == before
        ticket = summary["ticket"]
        assert execute(ticket) == {"accepted": 3}
        assert batch.status(ticket)["retained"] == 2
        assert db.page(1, 25, cohort_id=second, mask_filter="confirmed")["total"] == 3
        assert db.get(ids[3]).revision == 0 and not db.get(ids[3]).mask_confirmation
        assert db.get(ids[2]).revision == 1
        receipt = {
            r["sid"]: r for r in batch.items_page(ticket, "accepted", 1, 25)["items"]
        }
        for sid in ids[:2]:
            saved = db.get(sid)
            assert saved.mask_confirmation["decision"] == "keep"
            assert receipt[sid]["decision"] == "keep"
            assert not db.is_complete(saved, saved.hazard_type, True)
            seq = receipt[sid]["seq"]
            fresh = rr.undo(ticket, seq)
            assert not fresh.mask_confirmation
            with pytest.raises(ValueError):
                rr.undo(ticket, seq)
            if sid == edited.id:
                for k in (
                    "working_instances",
                    "revision",
                    "mask_revision_hash",
                    "derived",
                    "review",
                    "undo",
                    "redo",
                ):
                    assert fresh.model_dump()[k] == before[k]
            else:
                assert mr.cached(fresh)["id"] == sid
        assert db.page(1, 25, cohort_id=second, mask_filter="confirmed")["total"] == 1


def test_keep_conflicts_filters_and_protection(tmp_path):
    ids = pool(tmp_path, 28)
    s = db.get(ids[0])
    report = mr.cached(s)
    report["items"][0].update(conflict=True, reason="建议间重叠")
    cache(s, report)
    db.save(s, "test_overlap", {})
    bad = db.get(ids[1])
    bad.candidate = "pending"
    db.save(bad, "test_candidate", {})
    assert not rr.inspect_sample(s, conflict=True)["can_keep"]
    assert not rr.inspect_sample(s, running=True)["can_keep"]
    token = batch.preview_assessment(scoped())["preview_key"]
    page = rr.queue_page(token, rr.ReviewPage(page=1, size=25, group="overlap"))
    assert (
        page["order"] == [s.id] and page["items"][0]["can_keep"] and page["ready"] == 0
    )
    page = rr.queue_page(
        token, rr.ReviewPage(page=1, size=50, group="skipped", skipped=ids[:2])
    )
    assert page["total"] == 2
    with pytest.raises(ValueError):
        rr.summarize(token, rr.Selection(keep_ids=ids[:2], page_key=page["page_key"]))
    ticket = rr.summarize(
        token, rr.Selection(keep_ids=[s.id], page_key=page["page_key"])
    )["ticket"]
    assert execute(ticket) == {"accepted": 1}
    assert db.get(s.id).revision == 0 and db.get(bad.id).candidate == "pending"
    db.save(db.get(s.id), "later", {})
    with pytest.raises(ValueError, match="后续操作"):
        rr.undo(ticket, 0)
    token = batch.preview_assessment(scoped())["preview_key"]
    page = rr.queue_page(
        token, rr.ReviewPage(page=1, size=25, group="ready", risk="high")
    )
    assert page["ready"] == page["high"] > 0
    ticket = rr.summarize(
        token, rr.Selection(page_key=page["page_key"], all_eligible=True)
    )["ticket"]
    assert set(rr.choice(ticket).rows) == set(page["order"])


def test_mask_navigation_and_short_listing(tmp_path):
    ids = pool(tmp_path, 5)
    cid = lock()
    spec = scoped(cid)
    token = batch.preview_assessment(spec)["preview_key"]
    with TestClient(app) as c:
        assert c.get("/api/settings").json()["refinement_version"] == 3
        res = c.post(
            "/api/mask-queue",
            json={
                "cohort_id": cid,
                "source_key": "name:坡面",
                "selected_ids": ids[1:3],
            },
        ).json()
        assert {item[0] for item in res} == set(ids[1:3])
        assert (
            c.post(
                "/api/mask-queue", json={"cohort_id": cid, "selected_ids": []}
            ).status_code
            == 422
        )
        s = db.get(ids[0])
        decision = {
            "revision": s.revision,
            "version": s.version,
            "key": s.refinement["key"],
        }
        url = "/api/samples/" + s.id
        with db.connect() as con:
            con.execute("UPDATE cohort_plans SET deleted_at='2026' WHERE id=?", (cid,))
        assert (
            c.post(
                url + "/confirm-mask?preview_key=" + token, json=decision
            ).status_code
            >= 400
        )
        assert not db.get(s.id).mask_confirmation
        assert c.post("/api/mask-queue", json={"cohort_id": cid}).status_code >= 400


def test_generation_uses_filtered_scope(tmp_path):
    pool(tmp_path, 10)
    for s in db.records():
        s.refinement = {}
        db.save(s, "reset_synthetic", {})
    spec = scoped()
    info = batch.preview_assessment(spec)
    spec.preview_key = info["preview_key"]
    page = rr.queue_page(
        spec.preview_key,
        rr.ReviewPage(group="skipped", skipped=[db.records()[1].id], page=1, size=25),
    )
    assert page["targets"] == 1
    spec.page_key = page["page_key"]
    job = batch.run(spec)
    assert batch.status(job)["total"] == 1
    assert [s.id for s in db.records() if s.refinement] == page["order"]
