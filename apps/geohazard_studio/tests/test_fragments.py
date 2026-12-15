"""不启动真实模型，验证交互候选、已保存实例及其后续审核。"""

import base64
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_numbering import sparse, text
from test_studio_v4 import sample_pool
from test_studio_v42 import isolate  # noqa: F401

from backend import db
from backend.api import routes
from backend.core import annotations as ann
from backend.core import instance_engine as engine
from backend.core import numbering
from backend.core.raster_engine import mask, png
from backend.main import app
from backend.schemas import Edit
from backend.settings import WORK, file_hash

pytestmark = pytest.mark.usefixtures("isolate")


def candidate_mask():
    a = np.zeros((128, 128), np.uint8)
    a[1:10, 1:12] = 255
    a[15:25, 1:11] = 255
    a[31:41, 1:11] = 255
    a[41, 11] = 255  # 仅对角接触，按八邻域合为 101 个像素。
    a[60, 12] = 255
    a[70, 70] = 255
    return a


def encoded(binary):
    return base64.b64encode(png(binary)).decode()


def request(s, **kw):
    return {"version": s.version, "revision": s.revision, **kw}


def test_predict_preview_and_save_exact_pixels(tmp_path, monkeypatch):
    s = sparse(tmp_path)
    image = candidate_mask()
    expected = image.copy()
    expected[1:10] = 0
    expected[70, 70] = 0
    calls = []

    def model(*args):
        calls.append(1)
        return {"mask": encoded(image), "score": 0.93}

    monkeypatch.setattr(routes, "segment", model)
    client = TestClient(app)
    url = "/api/samples/" + s.id
    params = request(
        s,
        id=s.id,
        points=[[12.7, 60.2, 1], [12, 60, 1], [70, 70, 0]],
        fragment_min_area_px=100,
    )
    result = client.post("/api/sam2/predict?simulate=true", json=params).json()
    info = result["cleanup"]
    assert (
        info["before"],
        info["retained"],
        info["protected"],
        info["removed_pixels"],
    ) == (5, 3, 1, 100)
    assert np.array_equal(engine.from_png(s, info["mask"]), expected > 0)
    assert np.array_equal(engine.from_png(s, info["removed_mask"]), image != expected)
    assert result["mask"] == encoded(image)
    change = request(s, candidate=result["candidate"], fragment_min_area_px=100)
    for minimum, keep in [(1, 5), (2, 4), (101, 2), (100, 3)]:
        response = client.post(
            url + "/candidate/preview", json={**change, "fragment_min_area_px": minimum}
        )
        assert response.status_code == 200 and response.json()["retained"] == keep
    assert len(calls) == 1 and db.get(s.id) == s
    replace = {**change, "preview_hash": info["preview_hash"], "action": "replace"}
    for wrong in (
        {"preview_hash": "a" * 64},
        {"fragment_min_area_px": 99},
        {"version": s.version + 1},
        {"revision": s.revision + 1},
        {"action": "union"},
    ):
        assert (
            client.post(url + "/instances", json={**replace, **wrong}).status_code
            == 422
        )
    assert db.get(s.id) == s
    assert client.post(url + "/instances", json=replace).status_code == 200
    saved = db.get(s.id)
    assert np.array_equal(mask(saved), expected > 0)
    assert [o.area_px for o in saved.working_instances] == [100, 101, 1]
    assert saved.simulated and saved.revision == s.revision + 1
    assert db.audit(s.id)[-1]["detail"]["candidate_filter"]["removed_pixels"] == 100
    assert client.post(url + "/candidate/preview", json=change).status_code == 422
    assert client.post(url + "/instances", json=replace).status_code == 422
    assert db.get(s.id) == saved


def test_empty_corrupt_and_manual_paths(tmp_path):
    s = sparse(tmp_path)
    raw = encoded(candidate_mask())
    key = engine.store_candidate(s, raw, "sam2", 0.89, positive_points=[])
    info = engine.preview_fragments(s, key, 102)
    assert info["retained"] == 0
    with pytest.raises(ValueError, match="降低"):
        db.edit(
            s,
            Edit(
                **request(
                    s,
                    action="replace",
                    candidate=key,
                    fragment_min_area_px=102,
                    preview_hash=info["preview_hash"],
                )
            ),
        )
    assert db.get(s.id) == s
    with pytest.raises(ValueError, match="预览"):
        db.edit(s, Edit(**request(s, action="append", candidate=key)))
    info = engine.preview_fragments(s, key, 100)
    (WORK / "cache" / f"candidate-{key}.json").write_text("{}")
    with pytest.raises(ValueError, match="损坏"):
        db.edit(
            s,
            Edit(
                **request(
                    s,
                    action="append",
                    candidate=key,
                    fragment_min_area_px=100,
                    preview_hash=info["preview_hash"],
                )
            ),
        )
    assert db.get(s.id) == s
    legacy = engine.store_candidate(s, raw, "sam2", 0.89)
    db.edit(s, Edit(action="replace", revision=s.revision, candidate=legacy))
    assert len(s.working_instances) == 5
    db.edit(
        s,
        Edit(
            action="append",
            revision=s.revision,
            polygon=[[[[81, 80], [82, 80], [82, 81], [81, 81]]]],
        ),
    )
    assert s.working_instances[-1].area_px == 1


def test_union_and_subtract_use_raw_candidate(tmp_path):
    s = sparse(tmp_path)
    raw = np.zeros((128, 128), np.uint8)
    raw[14, 14] = raw[9, 10] = 255
    for action in ("union", "subtract"):
        key = engine.store_candidate(s, encoded(raw), "sam2", 0.91, positive_points=[])
        assert engine.preview_fragments(s, key, 100)["retained"] == 0
        db.edit(s, Edit(**request(s, action=action, candidate=key, instance_id=2)))
        assert mask(s)[9, 10] == mask(s)[14, 14] == (action == "union")
        assert len(s.working_instances) == 3


def test_delete_many_one_revision_undo_and_ownership(tmp_path):
    s = sparse(tmp_path)
    original = {p: file_hash(Path(p)) for p in s.paths.values()}
    ann.refresh(s)
    text(s, "区域 #2 需要复查")
    s.mask_confirmation = {"revision": s.revision}
    db.save(s, "keep", {})
    before = s.model_copy(deep=True)
    count = len(db.audit(s.id))
    change = Edit(**request(s, action="delete_many", instance_ids=[4, 2]))
    db.edit(s, change)
    assert len(db.audit(s.id)) == count + 1
    log = db.audit(s.id)[-1]["detail"]
    assert log["previous_labels"] == ["#1", "#3"] and log["instance_ids"] == [2, 4]
    assert log["before_count"] == 3 and log["after_count"] == 1
    assert log["editor"] == "本机用户" and log["removed_area_px"] == 760
    assert not s.mask_confirmation and not s.reviewed_hash
    assert s.revision == before.revision + 1 and s.undo == [before.revision]
    assert (
        all(v.stale for v in s.derived.values())
        and s.review.answers == before.review.answers
    )
    assert (
        numbering.mapping(s) == {1: 3}
        and s.working_instances == before.working_instances[1:2]
    )
    with pytest.raises(ValueError, match="更新"):
        db.edit(db.get(s.id), change)
    assert len(db.audit(s.id)) == count + 1
    db.edit(s, Edit(**request(s, action="undo")))
    assert s.working_instances == before.working_instances and not s.mask_confirmation
    db.edit(s, Edit(**request(s, action="redo")))
    assert s.working_instances == before.working_instances[1:2]
    assert original == {p: file_hash(Path(p)) for p in s.paths.values()}


def test_delete_many_guards(tmp_path, monkeypatch):
    s = sparse(tmp_path)

    def remove(**kw):
        return Edit(**{**request(s, action="delete_many", instance_ids=[2, 4]), **kw})

    for invalid in ([], [2, 2], [False], [2.1], [-1], None):
        with pytest.raises(ValueError):
            remove(instance_ids=invalid)
    with pytest.raises(ValueError):
        remove(version=None)
    with pytest.raises(ValueError):
        remove(action="delete")
    for ids in [[2, 3, 4], [1, 4], [4, 999]]:
        with pytest.raises(ValueError):
            db.edit(db.get(s.id), remove(instance_ids=ids))
    for status in (
        "excluded_invalid",
        "quarantined",
        "valid_negative",
        "abstain_quality",
    ):
        with pytest.raises(ValueError):
            db.edit(s.model_copy(update={"triage_status": status}), remove())
    with pytest.raises(ValueError, match="候选"):
        db.edit(s.model_copy(update={"candidate": "waiting"}), remove())
    with monkeypatch.context() as patch:
        patch.setattr(db, "running", lambda *args: True)
        with pytest.raises(ValueError, match="正在处理"):
            db.edit(db.get(s.id), remove())
    assert db.get(s.id) == s
    monkeypatch.setattr(engine, "source_signature", lambda _: "changed")
    with pytest.raises(ValueError, match="源文件"):
        db.edit(db.get(s.id), remove())
    assert db.get(s.id) == s


def test_replace_cannot_overwrite_reviewed_empty_mask(tmp_path):
    s = sparse(tmp_path)
    db.edit(s, Edit(**request(s, action="clear")))
    ann.refresh(s)
    text(s, "当前没有目标", "Approved")
    assert (
        not s.working_instances
        and "landslide" in ann.presentation(s)["protected_hazards"]
    )
    key = engine.store_candidate(
        s, encoded(candidate_mask()), "sam2", 0.9, positive_points=[]
    )
    info = engine.preview_fragments(s, key, 2)
    before = db.get(s.id)
    with pytest.raises(ValueError, match="已核验"):
        db.edit(
            s,
            Edit(
                **request(
                    s,
                    action="replace",
                    label="talus_slope",
                    candidate=key,
                    fragment_min_area_px=2,
                    preview_hash=info["preview_hash"],
                )
            ),
        )
    assert db.get(s.id) == before


def test_mixed_hazard_append_and_protected_text(tmp_path):
    s = sample_pool(tmp_path, 1)[0]
    engine.activate(s, "talus_slope")
    ann.refresh(s)
    text(s, "#1 岩屑坡", "Approved")
    before = s.model_copy(deep=True)
    engine.activate(s, "landslide")
    raw = np.zeros((48, 48), np.uint8)
    raw[24:29, 1:6] = 255
    raw[27, 12] = 255
    key = engine.store_candidate(s, encoded(raw), "sam2", 0.85, positive_points=[])
    info = engine.preview_fragments(s, key, 2)
    args = request(
        s, candidate=key, fragment_min_area_px=2, preview_hash=info["preview_hash"]
    )
    with pytest.raises(ValueError, match="已核验"):
        db.edit(s, Edit(action="replace", **args))
    db.edit(s, Edit(action="append", **args))
    assert [o.area_px for o in s.working_instances] == [99, 64, 25]
    with pytest.raises(ValueError, match="已核验"):
        db.edit(s, Edit(**request(s, action="delete_many", instance_ids=[2, 3])))
    db.edit(s, Edit(**request(s, action="delete_many", instance_ids=[1, 3])))
    assert s.hazard_type == "talus_slope"
    assert s.review == before.review and s.derived == before.derived
    assert s.reviewed_hash == before.reviewed_hash
    assert numbering.mapping(s) == {1: 2}
