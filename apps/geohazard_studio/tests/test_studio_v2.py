"""V2 回归用例只写测试工作区。所有模型接口均由内存模拟。"""

import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from mask_helpers import confirm_pool
from PIL import Image

from backend import db
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core import leakage_audit as leakage
from backend.core import lineage, numbering
from backend.core import llm_providers as llm
from backend.core import model_requests as model
from backend.core import rag_workshop as rag
from backend.core.adapters import create
from backend.core.benchmark_exporter import export_package
from backend.core.instance_engine import extract, store_candidate
from backend.core.mask_quality import assess
from backend.core.raster_engine import mask, png
from backend.schemas import Edit, Review, SourceDeclaration
from backend.settings import WORK, file_hash


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "unit.sqlite")
    monkeypatch.setattr(rag, "FOLDER", tmp_path)
    monkeypatch.setattr(
        rag,
        "reference",
        lambda name: {"samples": [{"id": "control", "footprint": [1, 1, 2, 2]}]},
    )
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_OFFLINE", "1")
    db.init()


@pytest.fixture
def rgb(tmp_path):
    Image.fromarray(
        np.random.default_rng(5).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    ).save(tmp_path / "rgb.png")
    pixels = np.zeros((32, 32), dtype=np.uint8)
    pixels[1:6, 1:8] = 255
    pixels[2:4, 2:4] = 0
    pixels[6, 8] = 255
    pixels[13:16, 13:16] = 255
    Image.fromarray(pixels).save(tmp_path / "raw.png")
    return create(
        "GeoTIFF", "west-01", "train", tmp_path, {"RGB": "rgb.png", "mask": "raw.png"}
    )


def change(s, action, **kwargs):
    return db.edit(s, Edit(action=action, revision=s.revision, **kwargs))


def approve(s):
    ann.review(
        s, Review(status="Approved", reviewer="fixture", answers=s.review.answers)
    )


def declare(s):
    return leakage.declare(
        SourceDeclaration(
            source=s.source,
            split=s.split,
            prefix="west-",
            region="region A",
            evidence="fixture",
            reviewer="fixture",
            confirmed=True,
        )
    )


def test_readonly_crud_cascade_and_reopen(rgb):
    s = rgb
    path = Path(s.paths["mask"])
    before = file_hash(path)
    db.save(s, "import", {})
    assert not db.save(s, "import", {})
    assert s.source_mask_path == str(path)
    assert len(s.working_instances) == 2 and s.working_instances[0].area_px == 32
    original = mask(s)
    assert np.array_equal(original, np.asarray(Image.open(path)) > 0)
    assert len(extract(original, "raw", minimum_area_px=10)) == 1
    ann.refresh(s)
    assert declare(s) == 1
    s = db.get(s.id)
    approve(s)
    rag.edit(
        "cases",
        "sample",
        {
            "sample_id": s.id,
            "summary_text": "测试",
            "case_type": "positive",
            "required_modalities": ["RGB"],
        },
    )
    s = db.get(s.id)
    assert set(s.derived) == {
        "atomic_facts",
        "som_preview",
        "annotations",
        "rag_case_sync",
    }
    old = db.get(s.id)
    change(s, "delete", instance_id=2)
    assert mask(s).sum() == 32 and s.review.status == "Edit"
    with pytest.raises(ValueError, match="已更新"):
        change(old, "clear")
    assert all(d.stale for d in s.derived.values())
    with pytest.raises(ValueError, match="过期"):
        approve(s)
    assert ann.refresh(s)["outcome"] == "suggested"
    assert not ann.current(s, "annotations")
    ann.adopt(s, s.version)
    assert s.derived["rag_case_sync"].stale
    assert all(
        ann.current(s, k) for k in ("annotations", "atomic_facts", "som_preview")
    )
    key = store_candidate(
        s, base64.b64encode(png(original.astype(np.uint8) * 255)).decode(), "sam2", 0.95
    )
    change(s, "replace", candidate=key)
    assert s.replaced_from_raw and all(o.replaced_from_raw for o in s.working_instances)
    assert len(s.working_instances) == 2 and np.array_equal(original, mask(s))
    assert s.mask_revision_hash != old.derived["annotations"].based_on_mask_hash
    with pytest.raises(ValueError, match="旧版本"):
        change(s, "replace", candidate=key)
    s = db.get(s.id)
    change(s, "undo")
    assert not s.replaced_from_raw and mask(s).sum() == 32
    change(s, "redo")
    assert s.replaced_from_raw and mask(s).sum() == 41
    change(s, "clear")
    assert not mask(s).any() and s.review.scene == "negative_confusion"
    change(s, "restore")
    assert np.array_equal(mask(s), original) and not s.replaced_from_raw
    assert (
        file_hash(path) == before
        and len([e for e in db.audit(s.id) if e["action"] == "mask"]) == 6
    )


def test_vertex_triangle_fusion_labels_and_empty(rgb):
    db.save(rgb, "import", {})
    old_ids = {o.instance_id for o in rgb.working_instances}
    change(rgb, "clear")
    assert {k for k, d in rgb.derived.items() if d.stale} == {
        "atomic_facts",
        "som_preview",
        "annotations",
    }
    change(rgb, "append", polygon=[[[(0, 0), (6, 0), (0, 6)]]])
    assert mask(rgb).any()
    new_id = rgb.working_instances[0].instance_id
    assert new_id not in old_ids and numbering.mapping(rgb) == {1: new_id}
    with pytest.raises(ValueError, match="请先选择实例"):
        change(rgb, "delete", instance_id=min(old_ids))
    change(
        rgb, "update", instance_id=new_id, polygon=[[[(0, 0), (5, 0), (5, 5), (0, 5)]]]
    )
    assert mask(rgb).sum() == 25

    def key(n):
        b = np.zeros((32, 32), np.uint8)
        b[:n, :n] = 255
        return store_candidate(rgb, base64.b64encode(png(b)).decode(), "sam2", 0.86)

    change(rgb, "union", instance_id=new_id, candidate=key(7))
    change(rgb, "subtract", instance_id=new_id, candidate=key(2))
    assert mask(rgb).sum() == 45
    change(rgb, "update", instance_id=new_id, label="hard_negative")
    assert not mask(rgb).any() and rgb.working_instances[0].area_px == 45
    with pytest.raises(ValueError, match="候选为空"):
        change(rgb, "replace", candidate=key(0))
    with pytest.raises(ValueError, match="无效"):
        change(rgb, "append", polygon=[[[(1, 1), (7, 7), (1, 7), (7, 1)]]])


def test_migration_is_idempotent(rgb, monkeypatch, tmp_path):
    import sqlite3

    old = tmp_path / "legacy.sqlite"
    monkeypatch.setattr(db, "DB", old)
    with sqlite3.connect(old) as con:
        con.execute("create table samples(id text primary key,record text not null)")
        con.execute(
            "insert into samples values(?,?)",
            (rgb.id, rgb.model_dump_json(exclude_defaults=True)),
        )
    db.init()
    db.init()
    assert np.array_equal(mask(db.get(rgb.id)), mask(rgb))
    with db.connect() as con:
        assert con.execute("pragma journal_mode").fetchone()[0] == "wal"
        assert con.execute("pragma busy_timeout").fetchone()[0] == 15000
        assert con.execute("select count(*) from revisions").fetchone()[0] == 2


@pytest.mark.parametrize(
    "provider,kinds,mode",
    [
        ("qwen", ["qwen"], "local"),
        ("xiaomi", ["xiaomi"], "local"),
        ("deepseek_vision", ["deepseek_vision"], "cloud"),
    ],
)
def test_routes_and_refusal(rgb, monkeypatch, provider, kinds, mode):
    db.save(rgb, "import", {})
    seen = []
    simulate = model.simulate

    def trace(request):
        kind = request.url.path[1:]
        seen.append(kind)
        if kind == "deepseek_vision":
            assert b"image_url" in request.content
        return simulate(request)

    monkeypatch.setattr(model, "simulate", trace)
    monkeypatch.setattr(
        httpx, "get", lambda *args, **kwargs: pytest.fail("OSM requested")
    )
    assert ann.set_osm(rgb, True)["status"] == "skipped_no_crs"
    result = ann.refresh(rgb, provider, True)
    assert result["mode"] == mode and seen == kinds and rgb.simulated
    assert all(key in result["answers"]["T4"] for key in ("DEM", "InSAR"))
    assert ann.refresh(rgb, provider, True)["cached"] and seen == kinds
    f = ann.observe(rgb)
    for text in ("距道路 21 米", "实例 666", "东经 120", "坡度 30°", "发现形变"):
        with pytest.raises(ValueError):
            llm.check_grounding({"T4": text}, f)


def test_osm_disabled_and_signed_stats(synthetic, monkeypatch, tmp_path):
    monkeypatch.setattr(
        ann.gis, "cache_path", lambda sample: tmp_path / "local.geojson"
    )
    db.save(synthetic, "import", {})
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: pytest.fail("OSM requested"))
    assert ann.set_osm(synthetic, False)["status"] == "disabled_by_config"
    assert ann.set_osm(synthetic, True)["status"] == "offline"
    f = ann.observe(synthetic)
    assert f.physical["InSAR"]["min"] < 0 < f.physical["InSAR"]["max"]
    assert f.physical["DEM"]["count"] > 0


def test_malformed_response_no_approval(rgb, monkeypatch):
    db.save(rgb, "import", {})
    monkeypatch.setattr(
        model, "simulate", lambda _: httpx.Response(200, json={"choices": []})
    )
    with pytest.raises(ValueError, match="无法解析"):
        ann.refresh(rgb, "qwen", True)
    assert db.get(rgb.id).text_warning and not rgb.reviewed_hash
    with pytest.raises(ValueError, match="模拟服务"):
        model.validate_payload({"studio_mock": True}, False)


def test_export_stale_unverified_cross_split_and_tamper(rgb):
    db.save(rgb, "import", {})
    ann.refresh(rgb)
    v1 = export_package([rgb], "benchmark_v1")
    assert v1["unverified"] == 1
    approve(rgb)
    with pytest.raises(ValueError, match="来源证明"):
        export_package([rgb], "benchmark_v2", parent=v1["id"])
    declare(rgb)
    s = db.get(rgb.id)
    approve(s)
    s.derived["annotations"].stale = True
    with pytest.raises(ValueError, match="过期"):
        export_package([s], "benchmark_v2", parent=v1["id"])
    s = db.get(rgb.id)
    assert export_package([s], "benchmark_v2", parent=v1["id"])["test_only"]
    twin = rgb.model_copy(
        deep=True,
        update={"id": "second", "source": "another", "split": "test", "key": "east"},
    )
    db.save(twin, "import", {})
    assert leakage.audit_scope()["leaks_found"] >= 2
    with pytest.raises(ValueError, match="疑似重复"):
        export_package([s], "benchmark_v2", parent=v1["id"])
    (WORK / "exports" / v1["id"] / "lineage.json").write_text("{}")
    with pytest.raises(ValueError, match="快照被修改"):
        lineage.checked_snapshot("", v1["id"])


def test_phash_regions_and_fragmentation(rgb):
    pairs = [
        ({"phash": "0000000000000000"}, {"phash": "000000000000000f"}, "phash"),
        (
            {"footprint": [0, 0, 0.1, 0.1]},
            {"footprint": [0.099, 0, 0.4, 0.4]},
            "footprint",
        ),
        (
            {"declaration": {"region": "A"}, "split": "test"},
            {"declaration": {"region": "a"}, "split": "train"},
            "declared_region",
        ),
    ]
    for item, other, key in pairs:
        assert key in next(leakage.ReferenceIndex([other]).matches(item))[1]
    pixels = np.zeros((50, 50), bool)
    pixels[::3, ::3] = True
    assess(rgb, pixels, np.ones_like(pixels))
    assert "碎片过多" in rgb.quality_flags and rgb.needs_review_priority == 1
    assess(rgb, np.ones_like(pixels), np.ones_like(pixels))
    assert "面积异常" in rgb.quality_flags


def recipe_file(tmp_path, provider="local", limit=1):
    rows = [
        {"id": "west-01", "paths": {"RGB": "rgb.png", "mask": "raw.png"}},
        {"id": "west-02", "paths": {"RGB": "missing.png"}},
    ]
    (tmp_path / "rows.json").write_text(json.dumps({"samples": rows}))
    recipe = batch.parse(
        json.dumps(
            {
                "max_samples": limit,
                "provider": provider,
                "datasets": [
                    {
                        "root": str(tmp_path),
                        "source": "GeoTIFF",
                        "count": 2,
                        "index": "rows.json",
                        "mask_policy": "keep",
                    }
                ],
            }
        )
    )
    assert (
        batch.parse("provider: local\ndatasets:\n  - source: GeoTIFF").max_samples == 24
    )
    return batch.create_job(recipe)


def test_pause_retry_failed_only(rgb, tmp_path, monkeypatch):
    job = recipe_file(tmp_path, limit=2)
    real_step = batch.step
    seen = []

    def paused(job, recipe, item):
        seen.append((item["seq"], item["stage"]))
        if len(seen) == 1:
            batch.change_state(job, "paused")
        return real_step(job, recipe, item)

    monkeypatch.setattr(batch, "step", paused)
    batch.run(job)
    assert batch.status(job)["state"] == "paused"
    confirm_pool()
    batch.run(job)
    state = batch.status(job)
    assert state["state"] == "partial" and state["failed"][0]["seq"] == 1
    Image.fromarray(
        np.random.default_rng(15).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    ).save(tmp_path / "missing.png")
    batch.run(job, [1])
    assert batch.status(job)["done"] == 2 and batch.status(job)["state"] == "completed"
    assert [n for i, n in seen if not i] == [0, 1, 2, 3]
    assert db.records(job)[1].original_missing


def test_budget_resume_no_double_charge(rgb, tmp_path, monkeypatch):
    db.save(rgb, "import", {})
    confirm_pool()
    job = batch.create_job(
        batch.Recipe(
            scope_mode="all_active", provider="deepseek_vision", confirm_upload=True
        )
    )
    assert batch.status(job)["total"] == 1
    seen = []

    def fake_post(url, **kwargs):
        seen.append(url)
        payload = model.simulate(
            httpx.Request(
                "POST", "http://simulation.invalid/deepseek_vision", json=kwargs["json"]
            )
        ).json()
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("STUDIO_OFFLINE", "0")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    batch.run(job)
    assert batch.status(job)["state"] == "budget_stop" and not seen
    batch.run(job, max_paid_calls=1)
    assert batch.status(job)["state"] == "completed"
    s = db.records(job)[0]
    assert ann.refresh(s, "deepseek_vision", False, job, 1, confirm_upload=True)[
        "cached"
    ]
    with db.connect() as con:
        con.execute("update batch_job_items set stage=3 where job=?", (job,))
    batch.run(job)
    assert len(seen) == batch.status(job)["spent"] == 1
    with pytest.raises(model.BudgetStop):
        model.reserve("other", job, 1)
    batch.change_state(job, "running")
    model.reserve("pending", job, 2)
    with pytest.raises(model.BudgetStop, match="结果未知"):
        model.reserve("pending", job, 3)
    assert batch.status(job)["spent"] == 2


def test_auto_replace_gated(rgb, tmp_path, monkeypatch):
    job = recipe_file(tmp_path)
    recipe = batch.Recipe.model_validate(batch.status(job)["recipe"])
    recipe.simulate = True
    d = recipe.datasets[0]
    d.mask_policy = "candidate"
    db.save(rgb, "import", {})
    rgb.mask_quality_score = 0.1
    batch.propose(rgb, d, recipe)
    assert rgb.candidate and not rgb.revision
    d.auto_replace_low_quality = True
    batch.propose(rgb, d, recipe)
    assert rgb.replaced_from_raw and rgb.simulated and rgb.revision == 1
    batch.propose(rgb, d, recipe)
    assert rgb.revision == 1


def test_pause_for_model_switch_and_offline_guard(rgb, tmp_path, monkeypatch):
    job = recipe_file(tmp_path)
    recipe = batch.Recipe.model_validate(batch.status(job)["recipe"])
    recipe.pause_before_text = True
    with db.connect() as con:
        con.execute(
            "update batch_jobs set recipe=? where id=?", (recipe.model_dump_json(), job)
        )
    batch.run(job)
    assert batch.status(job)["state"] == "paused" and batch.status(job)["progress"] == {
        3: 1
    }
    confirm_pool()
    batch.run(job)
    assert batch.status(job)["state"] == "completed"
    assert db.page(1, 40)["counts"]["pending"] == 1
    monkeypatch.setattr(batch, "profile", "")
    recipe.simulate = True
    with pytest.raises(ValueError, match="独立测试"):
        batch.create_job(recipe)
    with pytest.raises(ValueError, match="离线"):
        model.request_json(
            "deepseek_vision",
            "https://example.invalid",
            {"job": job},
            {},
            False,
            job,
            1,
        )


def test_source_change_invalidates_review(rgb):
    db.save(rgb, "import", {})
    ann.refresh(rgb)
    rgb.source_signature = "previous-file"
    with pytest.raises(ValueError, match="源文件发生改变"):
        ann.refresh(rgb)
