"""仅使用合成标注和独立工作区。"""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mask_helpers import confirm_pool
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate  # noqa: F401

from backend import db
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core import cohort_planner as cp
from backend.core import mask_refinement as refine
from backend.core.benchmark_exporter import export_package
from backend.core.raster_engine import instance_pixels, observed
from backend.main import app
from backend.schemas import Edit
from backend.settings import WORK, file_hash

pytestmark = pytest.mark.usefixtures("isolate")


def propose(s, instance=None):
    return refine.generate(
        s,
        refine.Request(
            version=s.version, revision=s.revision, simulate=True, instance_id=instance
        ),
    )


def choose(s, *accept):
    return refine.Decision(
        version=s.version,
        revision=s.revision,
        reviewer="测试",
        key=s.refinement.get("key", ""),
        accept=list(accept),
    )


def test_refine_one_keep_others_and_undo(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    raw = {k: file_hash(Path(path)) for k, path in s.paths.items()}
    ann.refresh(s)
    old = s.model_copy(deep=True)
    a, b = s.working_instances
    first = propose(s, a.instance_id)
    assert not s.refinement["complete"] and len(first["items"]) == 1
    assert len(propose(s)["items"]) == 2 and s.refinement["complete"]
    assert s.derived == old.derived and s.revision == old.revision
    assert s.working_instances == old.working_instances
    assert db.page(1, 10, mask_filter="suggested")["total"] == 1
    refine.confirm(s, choose(s, a.instance_id))
    assert db.mask_state(db.get(s.id)) == "confirmed"
    assert (
        s.working_instances[1] == b
        and s.working_instances[0].instance_id == a.instance_id
    )
    assert s.working_instances[0].source == "sam2" and s.revision == old.revision + 1
    assert all(
        s.derived[k].stale for k in ("annotations", "som_preview", "atomic_facts")
    )
    assert not s.refinement and s.mask_confirmation["instances"] == [a.instance_id]
    db.edit(s, Edit(action="undo", revision=s.revision))
    assert s.working_instances == old.working_instances and not s.mask_confirmation
    assert db.mask_state(s) == "manual"
    assert raw == {k: file_hash(Path(path)) for k, path in s.paths.items()}


def test_keep_and_stale_requests(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    ann.refresh(s)
    old = s.model_copy(deep=True)
    url = f"/api/samples/{s.id}"
    with TestClient(app) as client:
        client.post(
            url + "/refinement",
            json={"version": s.version, "revision": s.revision, "simulate": True},
        ).raise_for_status()
        assert (
            client.post(
                url + "/confirm-mask", json=choose(old).model_dump()
            ).status_code
            == 422
        )
        s = db.get(s.id)
        payload = choose(s).model_dump()
        assert client.get(url + "/refinement").json()["key"] == payload["key"]
        assert (
            client.post(url + "/confirm-mask", json={**payload, "key": ""}).status_code
            == 422
        )
        assert (
            client.post(
                url + "/confirm-mask", json={**payload, "accept": [1234]}
            ).status_code
            == 422
        )
        client.post(url + "/confirm-mask", json=payload).raise_for_status()
        assert client.post(url + "/confirm-mask", json=payload).status_code == 422
    saved = db.get(s.id)
    assert (
        saved.working_instances == old.working_instances
        and saved.derived == old.derived
    )
    assert saved.revision == old.revision and saved.review == old.review
    assert saved.mask_confirmation["decision"] == "keep"


def test_whole_scope_gate_rechecked_on_resume(tmp_path):
    pool = sample_pool(tmp_path)
    plan = cp.Plan(name="检查", mode="full_active")
    cid = cp.create(plan, cp.select(plan)[0]["fingerprint"])["cohort_id"]
    spec = batch.Recipe(
        scope_mode="cohort", cohort_id=cid, simulate=True, provider="bailian_qwen4_max"
    )
    for s in pool[1:]:
        refine.confirm(s, choose(s))
    assert cp.plans(cid)[0]["mask_confirmed"] == 2
    assert batch.preview_assessment(spec)["pending_masks"] == 1
    for r in (spec, batch.Recipe(scope_mode="all_active")):
        with pytest.raises(ValueError, match="掩膜未确认"):
            batch.create_job(r)
    confirm_pool()
    job = batch.create_job(spec)
    batch.change_state(job, "running")
    s = db.get(pool[0].id)
    db.edit(s, Edit(action="clear", revision=s.revision))
    assert batch.status(job)["state"] == "paused"
    with pytest.raises(ValueError, match="掩膜未确认"):
        batch.run(job)
    assert db.page(1, 10, mask_filter="pending")["total"] == 1
    refine.confirm(s, choose(s))
    assert batch.status(batch.run(job))["state"] == "completed"


def test_batch_cache_retry_and_no_text(tmp_path, monkeypatch):
    pool = sample_pool(tmp_path)
    spec = batch.Recipe(scope_mode="all_active", simulate=True, refinement_only=True)
    real = refine.suggest
    calls = []

    def stub(s, *args, **kwargs):
        calls.append(s.id)
        if len(calls) == 1:
            raise RuntimeError("模拟推理中断")
        return real(s, *args, **kwargs)

    monkeypatch.setattr(refine, "suggest", stub)
    assert batch.preview_assessment(spec)["targets"] == 4 and not calls
    job = batch.run(spec)
    assert batch.status(job)["state"] == "partial"
    assert db.page(1, 10, mask_filter="failed")["total"] == 1
    batch.run(job, retry=batch.failures(job))
    assert batch.status(job)["state"] == "completed"
    assert len(calls) == 5
    assert batch.status(batch.run(spec))["outcomes"] == {"reused": 3}
    assert len(calls) == 5
    assert all(not s.review.answers and s.revision == 0 for s in db.records())
    with pytest.raises(ValueError, match="精修批次"):
        export_package(pool, "benchmark_v1", job)
    s = db.get(pool[0].id)
    key = s.refinement["key"]
    (WORK / "cache" / f"refine-{key}.json").write_text("damaged")
    with pytest.raises(ValueError, match="损坏"):
        refine.confirm(s, choose(s, 1))
    assert batch.preview_assessment(spec)["counts"] == {"refine": 1, "reused": 2}
    assert batch.status(batch.run(spec))["state"] == "completed"
    assert refine.cached(db.get(s.id))["items"]


def test_prompts_clip_ignore_tiny_and_protect_neighbors(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 1)[0]
    obj = s.working_instances[0]
    occupied = instance_pixels(s, s.working_instances)
    pixels = instance_pixels(s, [obj])
    valid = observed(s)
    p, prior = refine.prompts(s, obj, pixels, occupied, valid, "soft")
    assert 1 <= sum(label for x, y, label in p.points) <= 3
    assert all(
        pixels[y, x] if label else not occupied[y, x] for x, y, label in p.points
    )
    assert min(p.box) >= 0 and max(p.box) <= 48 and prior.shape == (1, 256, 256)
    tiny = np.zeros_like(pixels)
    tiny[1:3, 3:5] = True
    assert "proposal" not in refine.suggest(s, obj, tiny, occupied, valid)
    monkeypatch.setattr(
        refine.sam,
        "predict",
        lambda *a, **k: {"masks": [np.ones_like(occupied)], "scores": [0.99]},
    )
    assert "proposal" not in refine.suggest(s, obj, pixels, occupied, valid)
    s.source_signature = "old"
    with pytest.raises(ValueError, match="源文件"):
        propose(s)


def test_edit_during_prediction_does_not_commit(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 1)[0]
    real = refine.suggest

    def edit(*args, **kwargs):
        db.edit(db.get(s.id), Edit(action="clear", revision=s.revision))
        return real(*args, **kwargs)

    monkeypatch.setattr(refine, "suggest", edit)
    with pytest.raises(ValueError, match="记录已更新"):
        propose(s, s.working_instances[0].instance_id)
    saved = db.get(s.id)
    assert not saved.refinement and not saved.working_instances
    assert refine.decision(saved, "simulation") == "manual"


def test_refinement_pause_resume_and_no_paid_options(tmp_path, monkeypatch):
    sample_pool(tmp_path)
    kwargs = {"scope_mode": "all_active", "refinement_only": True, "simulate": True}
    for extra in (
        {"max_paid_calls": 1},
        {"options": {"auto_replace_low_quality": True}},
        {"provider": "bailian_qwen4_max"},
        {"assessment_only": True},
        {"catalog_only": True},
    ):
        with pytest.raises(ValueError):
            batch.Recipe(**kwargs, **extra)
    run_one = refine.step
    seen = []

    def pause_after_first(s, job, simulate):
        seen.append(s.id)
        out = run_one(s, job, simulate)
        if len(seen) == 1:
            batch.pause(job)
        return out

    monkeypatch.setattr(refine, "step", pause_after_first)
    job = batch.run(batch.Recipe(**kwargs))
    assert batch.status(job)["state"] == "paused" and len(seen) == 1
    assert batch.status(batch.run(job))["state"] == "completed"
    assert len(set(seen)) == len(seen) == 3
    assert not batch.status(job)["spent"]


def observe_fields(s):
    return s.model_dump(
        include={"version", "revision", "mask_revision_hash", "hazard_type"}
    )


def test_two_observations_reopen_preserve_text_and_confirmation(tmp_path, monkeypatch):
    from backend.settings import digest

    s = sample_pool(tmp_path, 2)[1]
    file_digests = {name: file_hash(Path(name)) for name in s.paths.values()}
    with TestClient(app) as client:
        url = f"/api/samples/{s.id}"

        def post(s):
            res = client.post(url + "/observations", json=observe_fields(s))
            assert res.status_code == 200, res.text
            saved = db.get(s.id)
            report = res.json()
            assert report["facts"]["mask_pixels"] == sum(
                o.area_px for o in saved.working_instances
            )
            assert (
                digest(client.get(url + "/som").content)
                == saved.derived["som_preview"].key
            )
            assert client.get(url).json()["derived"] == report["sample"]["derived"]
            return saved

        assert not s.derived
        s = post(s)
        assert (
            set(s.derived) == {"atomic_facts", "som_preview"} and not s.review.answers
        )
        ann.refresh(s)
        s.derived["rag_case_sync"] = ann.ref(s, "test")
        s.derived["rag_case_sync"].stale = True
        db.save(s, "fixture", {})
        refine.confirm(s, choose(s))
        previous = s.model_copy(deep=True)

        def never(*args, **kwargs):
            pytest.fail("观测更新不得调用分割、起草或外部地图")

        monkeypatch.setattr(ann, "draft", never)
        monkeypatch.setattr(ann.gis, "fetch", never)
        monkeypatch.setattr(refine, "suggest", never)
        monkeypatch.setattr(ann, "refresh", never)
        assert post(s) == previous
        assert ann.current(s, "annotations") and not ann.current(s, "rag_case_sync")
        s.derived.pop("som_preview")
        db.save(s, "missing", {})
        s = post(s)
        assert (
            s.review == previous.review
            and s.mask_confirmation == previous.mask_confirmation
        )
        assert not ann.current(s, "annotations") and ann.current(s, "som_preview")
        assert post(s) == s
        for action in ("clear", "undo", "redo"):
            db.edit(s, Edit(revision=s.revision, action=action))
            assert (
                client.post(
                    url + "/observations", json=observe_fields(previous)
                ).status_code
                == 422
            )
            assert not ann.current(db.get(s.id), "atomic_facts")
            with monkeypatch.context() as patch:
                patch.setattr(
                    ann,
                    "panel",
                    lambda *a, **kw: (_ for _ in ()).throw(OSError("编号图生成失败")),
                )
                assert (
                    client.post(
                        url + "/observations", json=observe_fields(s)
                    ).status_code
                    == 422
                )
                assert db.get(s.id) == s
            saved = post(s)
            assert (
                saved.revision == s.revision
                and not ann.current(saved, "annotations")
                and not ann.current(saved, "rag_case_sync")
            )
            assert (
                saved.review.answers == previous.review.answers and post(saved) == saved
            )
            s = saved
    assert file_digests == {name: file_hash(Path(name)) for name in s.paths.values()}


def test_refresh_changed_hazard_only_and_race(tmp_path, monkeypatch):
    from backend.core.instance_engine import activate

    s = sample_pool(tmp_path, 1)[0]
    ann.refresh(s)
    first = s.model_copy(deep=True)
    activate(s, "talus_slope")
    ann.refresh(s)
    db.edit(
        s,
        Edit(
            revision=0,
            action="update",
            instance_id=2,
            polygon=[[[(32, 22), (40, 23), (38, 28), (32, 22)]]],
        ),
    )
    assert not ann.current(s, "annotations")
    old = observe_fields(s)
    with pytest.raises(ValueError):
        ann.update_observations(s, **{**old, "hazard_type": "landslide"})
    actual = ann.panel

    def concurrent(*args, **kwargs):
        fresh = db.get(s.id)
        db.edit(fresh, Edit(revision=fresh.revision, action="undo"))
        return actual(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ann, "panel", concurrent)
        with pytest.raises(ValueError, match="更新"):
            ann.update_observations(s, **old)
    saved = db.get(s.id)
    assert not ann.current(saved, "som_preview")
    ann.update_observations(saved, **observe_fields(saved))
    activate(saved, first.hazard_type)
    assert saved.derived == first.derived and saved.review == first.review


def test_withdraw_keep_does_not_rewind_prior_hand_edit(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    s = db.edit(s, Edit(revision=s.revision, action="delete", instance_id=2))
    ann.refresh(s)
    original = s.model_copy(deep=True)
    refine.confirm(s, choose(s))
    with pytest.raises(ValueError):
        refine.withdraw_keep(db.get(s.id), original.version)
    withdrawn = refine.withdraw_keep(db.get(s.id), s.version)
    assert withdrawn.revision == original.revision
    assert withdrawn.working_instances == original.working_instances
    assert withdrawn.review == original.review and withdrawn.derived == original.derived
    assert not withdrawn.mask_confirmation
    assert db.mask_state(withdrawn) == "manual"
    with pytest.raises(ValueError):
        refine.withdraw_keep(db.get(s.id), withdrawn.version)
