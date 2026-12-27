"""历史起草入口、人工校对及按实际图层核对导出。"""

import json
import zipfile

import httpx
import numpy as np
import pytest
import rasterio
from mask_helpers import confirm_pool
from PIL import Image
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate, run  # noqa: F401 复用独立工作区夹具

from backend import db
from backend.api import routes
from backend.api.v4 import Screenshot
from backend.core import adapters, model_requests
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core.adapters import create
from backend.core.benchmark_exporter import export_package
from backend.schemas import Edit, ImportRequest, Review
from backend.settings import WORK
from scripts import check_demo, check_live
from scripts.verify_export import verify

pytestmark = pytest.mark.usefixtures("isolate")


def manual_sample(tmp_path, status="Edit"):
    s = sample_pool(tmp_path, 2)[1]
    ann.refresh(s)
    answers = {**s.review.answers, "T5": "保留人工判读"}
    ann.review(
        s,
        Review(
            status=status,
            reviewer="人工",
            answers=answers,
            abstention_type="quality_occlusion" if status == "Abstain" else None,
        ),
    )
    return s


@pytest.mark.parametrize(
    "provider", ["gemini", "openai", "qwen_deepseek", "xiaomi_deepseek"]
)
@pytest.mark.parametrize("status", ["Approved", "Edit"])
def test_old_entry_never_overwrites(tmp_path, provider, status):
    s = manual_sample(tmp_path, status)
    with pytest.raises(ValueError, match="停用"):
        routes.generate(s.id, provider, True)
    saved = db.get(s.id)
    assert (saved.review, saved.reviewed_hash) == (s.review, s.reviewed_hash)


@pytest.mark.parametrize("assessment_only", [True, False])
def test_recheck_manual_after_mask(tmp_path, assessment_only):
    s = manual_sample(tmp_path)
    db.edit(s, Edit(action="clear", revision=s.revision))
    confirm_pool()
    run(
        batch.Recipe(
            scope_mode="all_active", provider="local", assessment_only=assessment_only
        )
    )
    after = db.get(s.id)
    assert after.review.answers == s.review.answers and after.assessment["proposal"]
    assert not ann.current(after, "annotations")
    with pytest.raises(ValueError, match="过期"):
        export_package([after], "benchmark_v1")
    with pytest.raises(ValueError):
        ann.recheck(after, after.version - 1)
    ann.recheck(after, after.version)
    assert db.is_complete(after, after.hazard_type)
    assert after.review.status == "Edit" and not after.reviewed_hash
    assert after.manual_text and not after.assessment
    assert after.review.answers == s.review.answers
    ann.review(
        after, Review(status="Approved", reviewer="人工", answers=after.review.answers)
    )
    assert db.is_complete(after, after.hazard_type, reviewed=True)


@pytest.mark.parametrize("status", ["Approved", "Abstain"])
def test_skip_before_generation(tmp_path, monkeypatch, status):
    s = manual_sample(tmp_path, status)
    monkeypatch.setattr(ann, "draft", lambda *args: pytest.fail("已核验不得发出请求"))
    with pytest.raises(ValueError, match="已核验"):
        ann.refresh(s, "local_openai", True)
    assert db.get(s.id) == s


def test_concurrent_save_and_explicit_adoption(tmp_path, monkeypatch):
    s = manual_sample(tmp_path)
    draft = ann.draft

    def edit(*args):
        other = db.get(s.id)
        ann.review(
            other,
            Review(status="Edit", answers={**s.review.answers, "T5": "另一窗口已更新"}),
        )
        return draft(*args)

    monkeypatch.setattr(ann, "draft", edit)
    with pytest.raises(ValueError, match="已更新"):
        ann.refresh(s)
    monkeypatch.setattr(ann, "draft", draft)
    s = db.get(s.id)
    assert s.review.answers["T5"] == "另一窗口已更新" and not s.assessment
    ann.refresh(s)
    ann.adopt(s, s.version)
    assert s.manual_text and not s.reviewed_hash
    assert ann.refresh(s)["outcome"] == "suggested"


def test_optical_zip_and_corruption(tmp_path):
    s = sample_pool(tmp_path, 2)[1]
    ann.refresh(s)
    out = export_package([s], "preview")
    path = WORK / "exports" / (out["id"] + ".zip")
    verify(path)
    broken = tmp_path / "damaged.zip"
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(broken, "w") as dst:
        for name in z.namelist():
            dst.writestr(name, b"[]" if name == "benchmark.json" else z.read(name))
    with pytest.raises(ValueError, match="摘要"):
        verify(broken)


@pytest.mark.parametrize("kind", ["signed", "positive", "display"])
def test_window_validity_and_statistics(tmp_path, synthetic, kind):
    paths = {k: k + ".tif" for k in synthetic.paths}
    if kind == "positive":
        with rasterio.open(tmp_path / "InSAR.tif", "r+") as src:
            data = src.read(1)
            data[1:] = np.abs(data[1:])
            data[0, 3:] = 1
            src.write(data, 1)
    if kind == "display":
        paths["DEM"] = "dem.png"
        Image.fromarray(np.ones((16, 16), dtype=np.uint8)).save(tmp_path / "dem.png")
    s = create("fixture", "window", "train", tmp_path, paths, window=(1, 0, 12, 11))
    out = export_package([s], "preview")
    path = WORK / "exports" / (out["id"] + ".zip")
    verify(path)
    with zipfile.ZipFile(path) as z:
        row = json.loads(z.read("benchmark.json"))["samples"][-1]
        assert row["layers"]["InSAR"]["stats"]["count"] == 130
        assert row["layers"]["DEM"]["is_quantitative"] == (kind != "display")
    with rasterio.open(tmp_path / "InSAR.tif", "r+") as src:
        data = src.read(1)
        data[2, 2] += 1
        src.write(data, 1)
    with pytest.raises(ValueError, match="统计不一致"):
        verify(path)


def test_retired_recipe_readable_no_resume_or_spend(tmp_path):
    sample_pool(tmp_path, 2)
    confirm_pool()
    job = batch.create_job(
        batch.Recipe(scope_mode="all_active", provider="local_openai", simulate=True)
    )
    original = batch.status(job)["recipe"]
    for override in (
        {"provider": "dual_local"},
        {"provider": "qwen"},
        {"provider": "deepseek_vision"},
        {"provider": "openai"},
        {"options": {"provider": "gemini"}},
        {"source_options": {"a": {"provider": "qwen_deepseek"}}},
    ):
        old = {**original, **override}
        with db.connect() as con:
            con.execute(
                "update batch_jobs set recipe=?,state='paused' where id=?",
                (json.dumps(old), job),
            )
        before = batch.status(job)
        assert before["retired_provider"] and before["recipe"] == old
        with pytest.raises(ValueError, match="停用"):
            batch.run(job, [0], max_paid_calls=30)
        with pytest.raises(ValueError, match="正在运行"):
            routes.update_job(job, "pause")
        assert batch.status(job) == before
    with pytest.raises(ValueError, match="停用"):
        batch.parse("datasets: [{source: GeoTIFF, provider: xiaomi_deepseek}]")
    assert "local" in routes.settings()["providers"]
    assert "bailian_qwen4_max" in routes.settings()["providers"]
    assert "dual_local" not in routes.settings()["providers"]


def test_old_requests_blocked_before_cache_and_demo_gated(monkeypatch):
    from backend.core import provider_profiles

    for old in ("openai", "gemini", "deepseek", "dual_local", "qwen", "xiaomi", "deepseek_vision"):
        with pytest.raises(ValueError, match="停用"):
            provider_profiles.get_profile(old)
    with pytest.raises(ValueError, match="已下线"):
        model_requests.segment(None, False)
    monkeypatch.setattr(routes, "profile", "")
    monkeypatch.setattr(adapters, "profile", "")
    assert "demo" not in routes.settings()["adapters"]
    with pytest.raises(ValueError):
        ImportRequest.model_validate({})
    with pytest.raises(ValueError, match="独立测试"):
        adapters.ingest(ImportRequest(source="demo"))


def test_demo_requires_separate_matching_server(tmp_path, monkeypatch):
    monkeypatch.setattr(check_demo, "profile", "")
    monkeypatch.setattr(check_live, "profile", "")
    for script in (check_demo, check_live):
        with pytest.raises(ValueError, match="独立"):
            script.check()
    monkeypatch.setattr(check_live, "profile", "demo12")
    monkeypatch.setattr(check_live, "WORK", tmp_path)
    monkeypatch.setenv("STUDIO_PORT", "8766")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/demo-samples.json").write_text(
        json.dumps({"ids": [str(i) for i in range(12)]})
    )

    def serve(request):
        assert request.method == "GET"
        assert request.url.path in ("/", "/docs", "/api/settings")
        return httpx.Response(
            200, json={"test_profile": True, "test_profile_id": "other"}
        )

    client = httpx.Client
    monkeypatch.setattr(
        check_live.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(serve), **kwargs),
    )
    with pytest.raises(ValueError, match="不一致"):
        check_live.check()
    monkeypatch.setattr(adapters, "profile", "demo12")
    monkeypatch.delenv("GDCLD_ROOT", raising=False)
    with pytest.raises(ValueError, match="GDCLD_ROOT"):
        adapters.ingest(ImportRequest(source="demo"))


def test_operator_for_writes_only_and_preserve_declaration(tmp_path):
    from backend.core import leakage_audit
    from backend.core.adapters import generic
    from backend.core.quality_triage import Decision
    from backend.schemas import SourceDeclaration

    s = manual_sample(tmp_path, "Approved")
    s.derived["rag_case_sync"] = ann.ref(s, "case")
    db.save(s, "test_rag", {})
    old = s.declaration
    assert old and old.reviewer == "离线验收"
    before = db.audit(s.id)
    for name in ("", "   ", "新署名"):
        leakage_audit.declare(old.model_copy(update={"reviewer": name}))
        assert db.get(s.id) == s and db.audit(s.id) == before
    record = generic.register(
        generic.Source(
            name=s.source,
            root=str(tmp_path),
            mask_pattern="mask/{name}",
            declaration=old,
        )
    )
    edited = generic.lookup(record["id"])
    edited.declaration.reviewer = ""
    edited.thresholds.min_blur = 9
    generic.register(edited, record["id"])
    assert generic.lookup(record["id"]).declaration == old and db.get(s.id) == s
    with pytest.raises(ValueError):
        SourceDeclaration.model_validate({**old.model_dump(), "confirmed": False})
    with pytest.raises(ValueError):
        SourceDeclaration.model_validate({**old.model_dump(), "evidence": "  "})
    leakage_audit.declare(
        old.model_copy(update={"reviewer": "   ", "evidence": "复核新的隔离依据"})
    )
    changed = db.get(s.id)
    assert changed.review.status == "Edit" and not changed.reviewed_hash
    assert changed.declaration.reviewer == "本机用户" and not ann.current(
        changed, "rag_case_sync"
    )
    with pytest.raises(ValueError):
        Decision(ids=[s.id], status="excluded_invalid", reason=" ")
    with pytest.raises(ValueError, match="灾害实例"):
        db.decide_many(Decision(ids=[s.id], status="valid_negative", reason="保留"))
    for status in ("excluded_invalid", "active"):
        db.decide_many(Decision(ids=[s.id], status=status, reason="排查", reviewer=" "))
        assert db.audit(s.id)[-1]["detail"]["reviewer"] == "本机用户"


@pytest.mark.parametrize(
    "name,expected",
    [
        (None, "本机用户"),
        ("", "本机用户"),
        ("  ", "本机用户"),
        ("旧调用者", "旧调用者"),
    ],
)
def test_manual_identity_and_keep(tmp_path, name, expected):
    from backend.core import mask_refinement as mr

    s = sample_pool(tmp_path, 2)[1]
    assert not db.get(s.id).review.reviewer
    ann.refresh(s)
    assert not db.get(s.id).review.reviewer
    who = {"reviewer": name} if name is not None else {}
    with pytest.raises(ValueError):
        Review(status="Abstain", **who)
    ann.review(s, Review(status="Edit", answers=s.review.answers, **who))
    assert db.get(s.id).review.reviewer == expected
    mr.confirm(s, mr.Decision(version=s.version, revision=0, **who))
    assert s.revision == 0 and db.get(s.id).mask_confirmation["reviewer"] == expected
    db.edit(
        s,
        Edit(
            action="clear", revision=0, **({"editor": name} if name is not None else {})
        ),
    )
    assert db.audit(s.id)[-1]["detail"]["editor"] == expected
