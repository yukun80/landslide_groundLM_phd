"""历史起草入口、人工校对及按实际图层核对导出。"""

import json
import zipfile

import numpy as np
import pytest
import rasterio
from PIL import Image
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate, run  # noqa: F401 复用独立工作区夹具

from backend import db
from backend.api import routes
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core.adapters import create
from backend.core.benchmark_exporter import export_package
from backend.schemas import Edit, Review
from backend.settings import WORK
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
    if status == "Approved":
        with pytest.raises(ValueError, match="已核验"):
            routes.generate(s.id, provider, True)
    else:
        assert routes.generate(s.id, provider, True)["outcome"] == "suggested"
    saved = db.get(s.id)
    assert (saved.review, saved.reviewed_hash) == (s.review, s.reviewed_hash)


@pytest.mark.parametrize("assessment_only", [True, False])
def test_recheck_manual_after_mask(tmp_path, assessment_only):
    s = manual_sample(tmp_path)
    db.edit(s, Edit(action="clear", revision=s.revision))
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
