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
        ann.refresh(s, "qwen", True)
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
    job = batch.create_job(batch.Recipe(scope_mode="all_active", provider="qwen"))
    original = batch.status(job)["recipe"]
    for override in (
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
    assert set(routes.settings()["providers"]) == {
        "local",
        "qwen",
        "xiaomi",
        "dual_local",
        "deepseek_vision",
    }


def test_old_requests_blocked_before_cache_and_demo_gated(monkeypatch):
    with pytest.raises(ValueError):
        Screenshot(path="unread", provider="gemini")
    for old in ("openai", "gemini", "deepseek"):
        with pytest.raises(ValueError, match="停用"):
            model_requests.request_json(old, "", {}, {}, True)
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
