"""新旧登记、整目录固定归属、后台续导和跨划分保护。"""

import fcntl
import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from backend import db
from backend.api import routes, v3, v4
from backend.core import batch_runner as batch
from backend.core import cohort_planner as cp
from backend.core import intake, leakage_audit, rag_workshop
from backend.core.adapters import generic
from backend.core.benchmark_exporter import distributions
from backend.core.quality_triage import Decision
from backend.settings import WORK, file_hash


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "test.sqlite")
    monkeypatch.setattr(rag_workshop, "reference", lambda _: {"samples": []})
    for k in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(k, raising=False)
    for name in ("segment", "refresh", "observe", "set_osm"):
        monkeypatch.setattr(
            batch,
            name,
            lambda *a, **kw: pytest.fail("仅入库任务不得调用模型或空间统计"),
        )
    db.init()


def images(base, n):
    for name in ("rgb", "mask"):
        (base / name).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        p = base / f"rgb/{i:03d}.png"
        if p.exists():
            continue
        data = np.random.default_rng(i).integers(15, 215, (32, 32, 3), dtype=np.uint8)
        Image.fromarray(data).save(p)
        raw = np.zeros((32, 32), dtype=np.uint8)
        raw[5:16, 4:18] = 255
        Image.fromarray(raw).save(base / "mask" / p.name)
    return generic.Source(name="GDCLD", root=str(base), mask_pattern="mask/{name}")


def frozen():
    with db.connect() as con:
        return dict(con.execute("select path,split from source_assignments"))


def lines(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def completed(job):
    end = time.monotonic() + 120
    while time.monotonic() < end:
        info = batch.status(job)
        if info["state"] not in ("running", "queued"):
            with (WORK / "jobs/worker.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                return batch.status(job)
        time.sleep(0.1)
    pytest.fail("未完成")


def test_v4_registration_survives_and_preview_is_read_only(tmp_path):
    old = images(tmp_path, 3).model_dump(
        exclude={
            "split_mode",
            "ratios",
            "seed",
            "split_manifest",
            "review_manifest",
            "preserve_train",
        }
    )
    with db.connect() as con:
        con.execute("drop table source_assignments")
        con.execute("insert into sources values('old','GDCLD',?)", (json.dumps(old),))
    db.init()
    preview = v3.preview_registered("old")
    assert preview["images"] == 3 and preview["remaining"] == 3
    assert not db.records() and not routes.jobs() and not frozen()
    changed = generic.lookup("old").model_copy(update={"name": "改名"})
    v3.update("old", changed)
    with pytest.raises(ValueError, match="预检"):
        v3.add("old", 0, 1, preview_key=preview["preview_key"])
    assert not routes.jobs() and not frozen()
    first = v3.add("old", 0, 1)
    assert first["added"] == 1 and len(frozen()) == 3
    s = db.get(first["ids"][0])
    s.review.notes = "人工备注"
    db.save(s, "review", {})
    v3.update("old", changed.model_copy(update={"name": "改名2", "split": "test"}))
    r = v3.add("old", 0, 3)
    assert r["added"] == 2 and r["duplicates"] == 1
    assert v4.sources() == [{"key": "old", "name": "改名2", "total": 3, "unchecked": 0}]
    assert db.get(s.id).review.notes == "人工备注"
    assert {s.split for s in db.records()} == {"train"}
    assert not routes.jobs(True)
    assert db.page(1, 10, job=first["job"])["total"] == 1
    v3.remove("old")
    assert not v3.sources() and len(db.records()) == 3
    with pytest.raises(ValueError):
        v3.add("old", 0, 1)


def test_history_match_triage_release_and_snapshot(tmp_path):
    spec = images(tmp_path, 4)
    normal = tmp_path / "normal"
    review = tmp_path / "review"
    normal.mkdir()
    review.mkdir()
    lines(
        normal / "train.jsonl",
        [
            {"source_record": {"png_paths": {"rgb": str(tmp_path / "rgb/000.png")}}},
            {"id": "001"},
        ],
    )
    lines(normal / "val.jsonl", [{"rgb": "rgb/002.png"}])
    lines(review / "test.jsonl", [{"id": "003", "split": "test"}])
    lines(
        review / "review_queue.jsonl",
        [
            {
                "id": "003",
                "original_split": "test",
                "defect_tags": ["zero_iou"],
                "screening_iou": 0.0,
            }
        ],
    )
    s = spec.model_copy(
        update={
            "split_mode": "manifest",
            "split_manifest": str(normal),
            "review_manifest": str(review),
        }
    )
    k = v3.create(s)["id"]
    r = v3.preview_registered(k)
    assert r["splits"] == {"train": 2, "val": 1, "test": 1} and r["historical"] == 1
    job = batch.create_job(
        batch.Recipe(
            catalog_only=True,
            datasets=[batch.Dataset(source="generic_dir", source_id=k)],
        )
    )
    (normal / "val.jsonl").write_text("")
    v3.remove(k)
    batch.run(job)
    assert batch.status(job)["catalog"]["quarantined"] == 1
    s = db.records(job)[-1]
    assert (
        s.triage_status == "quarantined" and s.historical_review["screening_iou"] == 0
    )
    assert "historical_review" in s.image_flags
    assert db.page(1, 10, quality="historical", triage="quarantined")["total"] == 1
    db.decide_many(
        Decision(ids=[s.id], status="active", reason="复核通过", reviewer="复核人")
    )
    assert db.get(s.id).split == "test" and db.get(s.id).triage_status == "active"
    assert distributions(db.records())["split_percent"] == {
        "train": 50,
        "val": 25,
        "test": 25,
    }


def test_bad_splits_cannot_freeze_or_fall_back(tmp_path):
    s = images(tmp_path, 2)
    f = lines(
        tmp_path / "list.jsonl",
        [{"id": "000", "split": k} for k in ("train", "train", "test")],
    )
    k = v3.create(s.model_copy(update={"split_mode": "manifest", "split_manifest": f}))[
        "id"
    ]
    assert v3.preview_registered(k)["issues"] == {
        "unmatched": 1,
        "conflicts": 1,
        "duplicates": 1,
    }
    with pytest.raises(ValueError, match="划分"):
        v3.add(k, 0, 1)
    assert not db.records() and not frozen() and not routes.jobs()
    with pytest.raises(ValueError, match="100%"):
        generic.Source(
            **{**s.model_dump(), "split_mode": "ratio", "ratios": [40, 10, 10]}
        )


def test_ratio_freezes_whole_directory_and_only_assigns_new_images(tmp_path):
    src = images(tmp_path, 30)
    k = v3.create(
        src.model_copy(
            update={
                "split_mode": "ratio",
                "ratios": (70, 15, 15),
                "preserve_train": False,
            }
        )
    )["id"]
    p = v3.preview_registered(k)
    assert p["splits"] == {"train": 21, "val": 5, "test": 4}
    assert v3.preview_registered(k) == p
    z = v3.add(k, 0, 2, preview_key=p["preview_key"])
    original = frozen()
    assert len(original) == 30 and z["added"] == 2
    images(tmp_path, 40)
    v3.update(k, generic.lookup(k).model_copy(update={"seed": 51}))
    result = v3.add(k, 0, 20, all_items=True)
    assert result["background"]
    info = completed(result["job"])
    assert info["spent"] == 0 and info["total"] == 40 and info["state"] == "completed"
    assert info["catalog"]["duplicates"] == 2 and info["catalog"]["added"] == 38
    assert original.items() <= frozen().items()
    assert v3.preview_registered(k)["splits"] == {"train": 28, "val": 6, "test": 6}
    assert len(db.records()) == 40


def test_preserve_train_vs_fresh_keeps_other_checks(tmp_path, monkeypatch):
    s = images(tmp_path, 3)
    previous = [
        {
            "id": str(i),
            "source_record": {"png_paths": {"rgb": str(tmp_path / f"rgb/{i:03d}.png")}},
        }
        for i in range(3)
    ]
    f = lines(tmp_path / "train.jsonl", previous)
    monkeypatch.setenv("TRAIN_MANIFEST", f)
    settings = s.model_copy(update={"split_mode": "ratio", "ratios": (0, 0, 100)})
    assert generic.preview(settings)["splits"]["train"] == 3
    k = v3.create(settings.model_copy(update={"preserve_train": False}))["id"]
    result = v3.add(k, 0, 3)
    assert result["added"] == 3
    sample = db.records()[0]
    assert sample.split == "test"
    previous[0]["image_sha256"] = sample.image_sha256
    lines(Path(f), previous)
    assert not leakage_audit.audit_scope({sample.id}, [])["leaks"]
    assert leakage_audit.audit_scope(
        {sample.id}, [{"id": "case", "image_sha256": sample.image_sha256}]
    )["leaks"]
    monkeypatch.setenv("SUPPLEMENT_MANIFEST", f)
    assert leakage_audit.audit_scope({sample.id}, [])["leaks"]
    monkeypatch.delenv("SUPPLEMENT_MANIFEST")
    previous[0]["source_record"]["png_paths"]["rgb"] = "/elsewhere/000.png"
    lines(Path(f), previous)
    assert leakage_audit.audit_scope({sample.id}, [])["leaks"]


def test_pause_retry_changed_files_and_worker_lock(tmp_path, monkeypatch):
    s = images(tmp_path, 3)
    key = v3.create(s)["id"]
    source = tmp_path / "rgb/001.png"
    original = source.read_bytes()
    with (WORK / "jobs/worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="已有运行任务"):
            v3.add(key, 0, 501)
    assert not routes.jobs() and not frozen()
    real = batch.step

    def pause(job, recipe, item):
        if item["seq"] == 0:
            batch.change_state(job, "paused")
        return real(job, recipe, item)

    monkeypatch.setattr(batch, "step", pause)
    job = v3.add(key, 0, 501)["job"]
    assert completed(job)["state"] == "paused"
    batch.change_state(job, "running")
    batch.recover_interrupted()
    assert batch.status(job)["state"] == "interrupted"
    monkeypatch.setattr(batch, "step", real)
    source.unlink()
    batch.run(job)
    assert batch.status(job)["failure_count"] == 1
    assert batch.failures(job) == [1]
    source.write_bytes(original)
    batch.run(job, [1])
    assert batch.status(job)["catalog"]["added"] == 3
    before = file_hash(source)
    source.touch()
    result = v3.add(key, 0, 3)
    assert result["failed"] == 1 and result["duplicates"] == 2
    assert len(db.records()) == 3 and before == file_hash(source)


def test_manifest_ambiguous_stem_and_same_name_adapter(tmp_path):
    src = images(tmp_path, 2)
    images(tmp_path / "extra", 2)
    config = src.model_copy(
        update={
            "rgb_glob": "**/rgb/*.png",
            "no_mask": True,
            "mask_pattern": "",
            "split_mode": "manifest",
            "split_manifest": lines(tmp_path / "test.jsonl", [{"id": "000"}]),
        }
    )
    assert generic.preview(config)["issues"]["ambiguous"] == 1
    (tmp_path / "test.jsonl").write_text("")
    f = tmp_path / "train.txt"
    f.write_text("rgb/000.png\nrgb/001.png\nextra/rgb/000.png\nextra/rgb/001.png\n")
    updated = config.model_copy(update={"split_manifest": str(f)})
    k = v3.create(updated)["id"]
    res = v3.add(k, 0, 4)
    assert res["added"] == 4 and all(
        s.source_id == k and s.original_missing for s in db.records()
    )
    assert v3.add(k, 0, 4)["duplicates"] == 4


def test_all_catalog_no_24_limit_and_atomic_conflict(tmp_path):
    first = images(tmp_path, 26)
    k = v3.create(first)["id"]
    d = batch.Dataset(source="generic_dir", source_id=k, all_items=True)
    second = batch.Dataset(
        source="generic_dir", directory=first.model_copy(update={"split": "val"})
    )
    with pytest.raises(ValueError, match="划分"):
        batch.create_job(batch.Recipe(datasets=[d, second], catalog_only=True))
    assert not frozen() and not routes.jobs()
    job = batch.create_job(batch.Recipe(datasets=[d], catalog_only=True))
    assert batch.status(job)["total"] == 26
    assert len(frozen()) == 26


def test_intake_stable_selection_and_guarded_heldout(tmp_path, monkeypatch):
    s = images(tmp_path, 30).model_copy(
        update={"split_mode": "ratio", "preserve_train": False}
    )
    key = v3.create(s)["id"]
    regions = {str(p): str(int(p.stem) % 2) for p in (tmp_path / "rgb").glob("*.png")}
    p = intake.preview(key, {"train": 10, "val": 3, "test": 3}, regions)
    assert p == intake.preview(key, {"train": 10, "val": 3, "test": 3}, regions)
    assert p["selected"] == 16 and not db.records() and not frozen()
    assert set(p["by_region"]) == {"0", "1"}
    assert not intake.preview(key, {"test": 4})["recipe"]
    assert not intake.preview(key, {"train": 1}, spatial=True)["recipe"]
    job = batch.run(batch.Recipe.model_validate(p["recipe"]))
    assert batch.status(job)["catalog"]["added"] == 16
    assert intake.preview(key, {"test": 1})["shortages"] == {"test": 1}
    p["recipe"]["datasets"][0]["selected_rgb"] = ["../invalid.png"]
    with pytest.raises(ValueError, match="抽样清单"):
        batch.run(batch.Recipe.model_validate(p["recipe"]))
    old = next(r for r in db.records() if r.split == "test")
    monkeypatch.setenv(
        "TRAIN_MANIFEST", lines(tmp_path / "prior.jsonl", [{"id": Path(old.key).stem}])
    )
    plan = cp.Plan(
        name="dev",
        target_total=10,
        quotas={key: 100},
        positive_only=True,
        guard_training=True,
        aim_80_10_10=True,
        balance_prefix=True,
    )
    preview, selected = cp.select(plan)
    assert preview["ignored"]["training_key"] == 1
    assert preview["split_distribution"] == {"train": 8, "val": 1, "test": 1}
    main = cp.create(plan, preview["fingerprint"])["cohort_id"]
    assert cp.guarded(main)
    ids = {r["id"] for r in selected}
    assert old.id not in ids
    for option in ("within_cohort", "exclude_cohort"):
        sub = plan.model_copy(update={option: main, "target_total": 3})
        summary, chosen = cp.select(sub)
        assert summary["can_lock"] and len(chosen) == 3
        assert all((r["id"] in ids) == (option == "within_cohort") for r in chosen)


def test_intake_selects_representatives_instead_of_dropping_both():
    graph = {
        "left": {"middle"},
        "middle": {"left", "right"},
        "right": {"middle"},
        "free": set(),
    }
    assert set(intake.representatives(graph, 42)) == {"left", "right", "free"}
    assert intake.balanced({"A": ["1", "2"], "B": ["3"]}, 2, 42).count("3") == 1
