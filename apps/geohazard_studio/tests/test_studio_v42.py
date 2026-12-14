"""离线检查双模型、模板升级、人工保护、断点恢复与图像外发边界。"""

import json

import pytest
from fastapi.testclient import TestClient
from mask_helpers import confirm_pool
from test_studio_v4 import sample_pool

from backend import db
from backend.core import (
    annotations,
    assessment,
    joint_vision,
    local_runtime,
    model_requests,
    rag_workshop,
)
from backend.core import batch_runner as batch
from backend.core import cohort_planner as cp
from backend.core.instance_engine import variants
from backend.main import app
from backend.schemas import Edit, Review
from backend.settings import WORK


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "unit.sqlite")
    monkeypatch.setattr(rag_workshop, "FOLDER", tmp_path)
    monkeypatch.setattr(
        rag_workshop,
        "reference",
        lambda _: {
            "samples": [
                {
                    "id": "outside",
                    "source_sample_id": "outside",
                    "footprint": [30, 30, 31, 31],
                }
            ]
        },
    )
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_OFFLINE", "1")
    db.init()


def recipe(**kwargs):
    return batch.Recipe(
        scope_mode="all_active", provider="dual_local", simulate=True, **kwargs
    )


def run(spec):
    result = batch.status(batch.run(spec))
    assert result["state"] == "completed", result
    return result


def test_template_upgrade_cohort_stages_and_manual_protection(tmp_path, monkeypatch):
    multi, template, human, approved = sample_pool(tmp_path, 4)
    for s in [template, human, approved]:
        annotations.refresh(s)
    answers = {**human.review.answers, "T5": "保留人工结论"}
    annotations.review(human, Review(status="Edit", answers=answers))
    annotations.review(
        approved,
        Review(status="Approved", reviewer="人工", answers=approved.review.answers),
    )
    plan = cp.Plan(name="四张", mode="full_active")
    cid = cp.create(plan, cp.select(plan)[0]["fingerprint"])["cohort_id"]
    stages = []
    simulate = model_requests.simulate

    def capture(request):
        body = json.loads(request.content)
        kind = request.url.path[1:]
        if kind == "xiaomi":
            assert body["image_base64"] and len(body["additional_images"]) == 1
            assert "独立回答" not in body["prompt"]
        else:
            parts = body["messages"][0]["content"]
            if len(parts) == 1:
                assert "独立回答" in parts[0]["text"]
                kind = "combine"
            else:
                assert len(parts) == 3 and "独立回答" not in parts[0]["text"]
        stages.append(kind)
        return simulate(request)

    monkeypatch.setattr(model_requests, "simulate", capture)
    spec = batch.Recipe(
        scope_mode="cohort", cohort_id=cid, provider="dual_local", simulate=True
    )
    before = assessment.preview(batch.existing_ids(spec), spec.provider)
    assert before["counts"] == {"verified": 1, "improve": 3, "protect": 1}
    confirm_pool()
    result = run(spec)
    assert (
        result["outcomes"]["suggested"] == 1
        and result["skipped_already_completed"] == 1
    )
    assert stages == ["xiaomi"] * 4 + ["qwen"] * 4 + ["combine"] * 4
    assert db.get(approved.id).model_dump() == approved.model_dump()
    assert all(s.provider == "dual_local" for s in variants(db.get(multi.id)))
    assert db.get(template.id).text_pipeline_mode == "dual_local"
    assert db.page(1, 10, drafting="suggested")["total"] == 1
    copy = db.get(human.id)
    assert copy.review.answers == answers and copy.assessment["proposal"]["views"]
    assert run(recipe())["skipped_already_completed"] == 4 and len(stages) == 12
    with pytest.raises(ValueError):
        assessment.adopt(copy, copy.version - 1)
    assessment.adopt(copy, copy.version)
    assert db.get(copy.id).review.answers != answers
    assert db.get(copy.id).review.status == "Edit"
    fresh = db.get(template.id)
    db.edit(fresh, Edit(action="clear", revision=fresh.revision))
    assert db.page(1, 10, drafting="stale")["total"] == 1
    confirm_pool()
    assert run(recipe())["processed"] == 1
    assert len(stages) == 15


def test_resume_keeps_first_answer_and_detects_edits(tmp_path, monkeypatch):
    samples = sample_pool(tmp_path)
    spec = recipe()
    confirm_pool()
    job = batch.create_job(spec)
    orig = joint_vision.independent
    calls = []

    def interrupt(s, f, kind, *args):
        result = orig(s, f, kind, *args)
        calls.append((s.unit_id, kind))
        if kind == "qwen":
            batch.change_state(job, "paused")
        return result

    monkeypatch.setattr(joint_vision, "independent", interrupt)
    batch.run(job)
    assert batch.status(job)["state"] == "paused"
    monkeypatch.setattr(joint_vision, "independent", orig)
    s = db.get(samples[1].id)
    db.edit(s, Edit(action="clear", revision=s.revision))
    h = db.get(samples[2].id)
    annotations.review(
        h, Review(status="Edit", answers={**h.review.answers, "T5": "人工修订"})
    )
    monkeypatch.setattr(
        joint_vision,
        "independent",
        lambda s, f, k, *args: (
            orig(s, f, k, *args) if k == "qwen" else pytest.fail("重复观察")
        ),
    )
    with pytest.raises(ValueError, match="未确认"):
        run(job)
    confirm_pool()
    result = run(job)
    assert result["outcomes"]["changed"] == 1
    assert db.get(s.id).derived["annotations"].stale
    assert db.get(h.id).review.answers["T5"] == "人工修订"
    assert db.get(h.id).assessment["proposal"]


def test_cloud_requires_consent_and_images(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 2)[1]
    client = TestClient(app)
    url = f"/api/samples/{s.id}/refresh?provider=deepseek_vision"
    assert client.post(url).status_code == 422
    with pytest.raises(ValueError, match="确认上传"):
        batch.Recipe(scope_mode="all_active", provider="deepseek_vision")
    calls = []
    mock = model_requests.simulate

    def trace(request):
        calls.append(request.url.path)
        content = json.loads(request.content)["messages"][0]["content"]
        assert [p["type"] for p in content] == ["text", "image_url", "image_url"]
        assert all(
            p["image_url"]["url"].startswith("data:image/png;base64,")
            for p in content[1:]
        )
        assert str(tmp_path) not in content[0]["text"]
        return mock(request)

    monkeypatch.setattr(model_requests, "simulate", trace)
    result = client.post(url + "&simulate=true")
    assert result.status_code == 200, result.text
    assert (
        calls == ["/deepseek_vision"] and result.json()["provider"] == "deepseek_vision"
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
    assert client.post(url + "&confirm_upload=true").status_code == 422
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    assert client.post(url + "&confirm_upload=true").status_code == 422


def test_local_runtime_one_switch_and_release(monkeypatch):
    calls = []
    monkeypatch.setattr(local_runtime, "managed", lambda: True)
    monkeypatch.setattr(local_runtime, "available", lambda k: True)
    state = {}

    def start(k, _):
        calls.append(("start", k))
        state[k] = {"pid": 1}

    def stop(k):
        calls.append(("stop", k))
        state.pop(k)

    monkeypatch.setattr(local_runtime.model_service, "running", state.get)
    monkeypatch.setattr(local_runtime.model_service, "start", start)
    monkeypatch.setattr(local_runtime.model_service, "stop", stop)
    with local_runtime.session():
        for kind in ["xiaomi", "xiaomi", "qwen", "qwen"]:
            local_runtime.ensure(kind)
        with pytest.raises(ValueError, match="显卡"), local_runtime.segmentation_slot():
            pass
    assert calls == [
        ("start", "XIAOMI"),
        ("stop", "XIAOMI"),
        ("start", "QWEN"),
        ("stop", "QWEN"),
    ]


def test_disagreement_and_human_review_gate(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 2)[1]
    orig = joint_vision.independent

    def disagree(s, f, k, *args):
        view = orig(s, f, k, *args)
        view["answer"]["判断"] = "支持" if k == "qwen" else "不支持"
        return view

    monkeypatch.setattr(joint_vision, "independent", disagree)
    result = assessment.single(s, "dual_local", True)
    assert result["differences"] and "复核" in s.review.answers["T1"]
    assert db.page(1, 8, drafting="disputed")["total"] == 1
    assert s.review.status == "Edit" and not s.reviewed_hash
    assert "InSAR" in s.review.answers["T4"]


def test_gpu_cooldown_pauses_entire_job_and_resumes(tmp_path, monkeypatch):
    runner = local_runtime.model_service
    free = iter(["10900", "11500", "15100"])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: next(free))
    monkeypatch.setattr(runner.time, "sleep", lambda n: None)
    runner.wait_for_memory(12000)
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "7900")
    with pytest.raises(SystemExit, match="空闲显存"):
        runner.wait_for_memory(12000, timeout=0)
    pool = sample_pool(tmp_path)
    old = joint_vision.independent
    attempts = []

    def busy(*args):
        assert db.page(1, 10, drafting="running")["total"] == len(pool)
        attempts.append(1)
        raise local_runtime.ServiceUnavailable("显存不足")

    monkeypatch.setattr(joint_vision, "independent", busy)
    confirm_pool()
    job = batch.run(recipe())
    assert batch.status(job)["state"] == "paused"
    assert not batch.failures(job) and attempts == [1]
    assert db.page(1, 10, drafting="running")["total"] == 0
    assert db.page(1, 10, drafting="template")["total"] == len(pool)
    monkeypatch.setattr(joint_vision, "independent", old)
    assert run(job)["processed"] == len(pool)


def test_cloud_preflight_never_uploads_or_confirms(tmp_path, monkeypatch):
    sample_pool(tmp_path)
    monkeypatch.setattr(
        model_requests.httpx, "post", lambda *a, **k: pytest.fail("预检不能发送")
    )
    plan = json.dumps({"scope_mode": "all_active", "provider": "deepseek_vision"})
    preview = batch.parse(plan, preview=True)
    assert batch.preview_assessment(preview)["targets"] == 4
    with pytest.raises(ValueError, match="确认上传"):
        batch.create_job(preview)
    with db.connect() as con:
        assert con.execute("select count(*) from calls").fetchone()[0] == 0
        assert con.execute("select count(*) from batch_jobs").fetchone()[0] == 0


def test_stale_suggestion_and_human_only_edits(tmp_path):
    s = sample_pool(tmp_path, 2)[1]
    assessment.single(s, "dual_local", True)
    amended = {**s.review.answers, "T5": "人工核对，仍需确认位置"}
    annotations.review(s, Review(status="Edit", answers=amended))
    assert assessment.decision(s, "dual_local") == "protect"
    confirm_pool()
    run(recipe())
    after = db.get(s.id)
    assert after.review.answers == amended and after.assessment["proposal"]
    db.edit(after, Edit(action="clear", revision=after.revision))
    after = db.get(s.id)
    assert not after.assessment and after.manual_text
    with pytest.raises(ValueError):
        assessment.adopt(after, after.version)
    confirm_pool()
    run(recipe())
    after = db.get(s.id)
    assert after.assessment["proposal"] and after.review.answers == amended
    assessment.adopt(after, after.version)
    assert db.is_complete(after, after.hazard_type)


def test_guard_unavailable_evidence_and_unapproved_text(tmp_path, monkeypatch):
    sample = sample_pool(tmp_path, 2)[1]
    original = joint_vision.llm.call_model

    def overreach(kind, prompt, *args):
        if prompt.startswith("联合研判"):
            return (
                {
                    "判断": "支持",
                    "形态": "出现明显形变",
                    "建议": "确认道路切坡",
                    "分歧": "",
                },
                "fixture",
                False,
            )
        return original(kind, prompt, *args)

    monkeypatch.setattr(joint_vision.llm, "call_model", overreach)
    result = assessment.single(sample, "dual_local", True)
    assert result["differences"]
    assert (
        "形变" not in result["answers"]["T2"] and "切坡" not in result["answers"]["T5"]
    )
    assert sample.model_recipe["disputed"] and not sample.reviewed_hash
