"""所有路径与标注均在独立测试区，模型调用由本地模拟器截获。"""

import json
from pathlib import Path

import numpy as np
import pytest
from mask_helpers import confirm_pool
from PIL import Image

from backend import db
from backend.api import v3
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core import hazard_taxonomy as taxonomy
from backend.core import model_requests as models
from backend.core import prompt_templates as prompts
from backend.core import rag_workshop as rag
from backend.core.adapters import generic
from backend.core.benchmark_exporter import export_package
from backend.core.benchmark_merger import Mapping, Merge, merge
from backend.core.instance_engine import activate, variants
from backend.core.quality_triage import Decision
from backend.core.raster_engine import mask
from backend.schemas import Edit, Review
from backend.settings import WORK, file_hash


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "v3.sqlite")
    monkeypatch.setattr(rag, "FOLDER", tmp_path)
    monkeypatch.setattr(prompts, "PATH", tmp_path / "templates.json")
    monkeypatch.setattr(taxonomy, "PATH", tmp_path / "hazards.json")
    monkeypatch.setattr(
        rag,
        "reference",
        lambda name: {"samples": [{"id": "other", "footprint": [0, 0, 1, 1]}]},
    )
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_OFFLINE", "1")
    db.init()


def tile(base, name="a", kind="normal", seed=4):
    (base / "rgb").mkdir(exist_ok=True)
    (base / "mask").mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    image = rng.integers(10, 245, (80, 80, 3), dtype=np.uint8)
    if kind == "blur":
        image = np.tile(np.arange(80, dtype=np.uint8), (80, 1))
    if kind == "noise":
        image = rng.integers(0, 256, (80, 80), dtype=np.uint8)
    if kind == "uniform":
        image[:] = 255
    if kind == "stripe":
        image[::2] = 0
    path = base / "rgb" / (name + ".png")
    if kind == "bad":
        path.write_bytes(b"broken")
    else:
        Image.fromarray(image).save(path)
    raw = np.zeros((80, 80), dtype="uint8")
    if kind != "empty":
        raw[2:12, 1:8] = 1
    if kind == "multi":
        raw[23:31, 12:15] = 2
    if kind == "unknown":
        raw[20:25, 31:40] = 9
    if kind != "missing":
        Image.fromarray(raw).save(base / "mask" / path.name)


def source(base, **kwargs):
    return generic.Source(
        **{
            "name": "汛期",
            "root": str(base),
            "mask_pattern": "mask/{stem}.png",
            **kwargs,
        }
    )


def register(base, **kwargs):
    entry = generic.register(source(base, **kwargs))
    return v3.add(entry["id"], 0, 500)["ids"]


def decide(items, status, reason="test"):
    return db.decide_many(
        Decision(ids=items, status=status, reason=reason, reviewer="tester")
    )


def release_rows(release):
    return [
        json.loads(line)
        for line in (WORK / "exports" / release["id"] / "benchmark.jsonl")
        .read_text()
        .splitlines()
    ]


def test_source_crud_missing_candidate(tmp_path):
    tile(tmp_path, kind="missing")
    directory = source(
        tmp_path, no_mask=True, mask_pattern="", modalities={"Before": "prev/{name}"}
    )
    assert generic.preview(directory)["masks"] == 0
    key = v3.create(directory)["id"]
    v3.update(key, directory.model_copy(update={"name": "自定义"}))
    with pytest.raises(ValueError):
        v3.create(generic.lookup(key))
    recipe = batch.Recipe(
        datasets=[batch.Dataset(source="generic_dir", source_id=key, enable_osm=True)],
        simulate=True,
        provider="qwen",
    )
    job = batch.create_job(recipe)
    v3.remove(key)
    assert not v3.sources()
    batch.run(job)
    s = db.records(job)[0]
    assert s.source == "自定义" and s.candidate and s.triage_status == "active"
    assert not s.review.answers and not s.working_instances
    with pytest.raises(ValueError, match="缺失"):
        ann.refresh(s)
    db.edit(s, Edit(action="append", candidate=s.candidate, revision=0))
    ann.refresh(s)
    assert s.osm_status == "skipped_no_crs" and "缺少 DEM" in s.review.answers["T4"]
    with pytest.raises(ValueError):
        source(tmp_path, rgb_glob="../*.png")


def test_dispositions_batch_export_readonly(tmp_path, monkeypatch):
    kinds = ["bad", "blur", "empty", "noise", "normal", "stripe", "uniform"]
    for i, k in enumerate(kinds):
        tile(tmp_path, k, k, i + 7)
    originals = {p: file_hash(p) for p in tmp_path.rglob("*.png")}
    directory = source(tmp_path)
    stats = generic.preview(directory)
    assert stats["images"] == stats["masks"] == 7 and stats["corrupted"] == 1
    monkeypatch.setattr(
        batch, "segment", lambda *a, **k: pytest.fail("隔离区不调用分割")
    )
    job = batch.create_job(
        batch.Recipe(
            datasets=[
                batch.Dataset(source="generic_dir", directory=directory, count=10)
            ],
            provider="local",
        )
    )
    batch.run(job)
    assert batch.status(job)["state"] == "paused"
    confirm_pool()
    batch.run(job)
    assert batch.status(job)["state"] == "completed", batch.failures(job)
    rows = {Path(s.key).stem: s for s in db.records(job)}
    for k, f in {
        "bad": "corrupted",
        "blur": "blurry",
        "empty": "non_target_suspected",
        "noise": "noisy",
        "stripe": "striped",
        "uniform": "uniform",
    }.items():
        assert f in rows[k].image_flags and not rows[k].review.answers
    assert db.page(1, 5, triage="quarantined")["total"] == 6
    with pytest.raises(ValueError):
        decide([rows["empty"].id, rows["normal"].id], "valid_negative")
    assert db.get(rows["empty"].id).triage_status == "quarantined"
    decide(
        [rows[k].id for k in ["bad", "stripe", "uniform", "noise"]],
        "excluded_invalid",
        "不可用",
    )
    decide([rows["empty"].id], "valid_negative")
    decide([rows["blur"].id], "abstain_quality")
    for k in ["blur", "empty"]:
        s = db.get(rows[k].id)
        ann.refresh(s)
    with pytest.raises(ValueError, match="不能入库"):
        rag.edit("cases", "bad", {"sample_id": rows["bad"].id})
    out = export_package(db.records(job), "benchmark_v1", job)
    content = release_rows(out)
    assert len(content) == 3 and "excluded_invalid" not in json.dumps(content)
    assert sum(r["tasks"]["T1"]["negative"] for r in content) == 1
    assert sum(not r["tasks"]["T2"]["evaluate"] for r in content) == 1
    assert json.loads(
        (WORK / "exports" / out["id"] / "exclusion_audit_report.json").read_text()
    )["reasons"] == {"不可用": 4}
    assert all(file_hash(p) == h for p, h in originals.items())
    with pytest.raises(ValueError):
        decide([rows["bad"].id], "active")


def test_multiclass_targets_independent(tmp_path):
    tile(tmp_path, kind="multi")
    directory = source(tmp_path, class_map={1: "debris_flow", 2: "talus_slope"})
    job = batch.create_job(
        batch.Recipe(
            datasets=[batch.Dataset(source="generic_dir", directory=directory)],
            provider="qwen",
            simulate=True,
        )
    )
    batch.run(job)
    assert batch.status(job)["state"] == "paused"
    confirm_pool()
    batch.run(job)
    assert batch.status(job)["state"] == "completed", batch.failures(job)
    s = db.records(job)[0]
    assert db.page(1, 10, hazard="talus_slope")["total"] == 1
    assert [mask(v).sum() for v in variants(s)] == [70, 24]
    out = export_package([s], "benchmark_v1", job)
    two = release_rows(out)
    assert {r["atomic_facts"]["mask_pixels"] for r in two} == {70, 24}
    assert len({r["prompt_hash"] for r in two}) == 2
    for r in two:
        assert r["hazard_type"] in r["prompt_template_id"]
        assert r["hazard_type"] in r["sample_id"]
        assert r["atomic_facts"]["sample_id"] == r["sample_id"]
    ann.review(
        s, Review(status="Approved", reviewer="fixture", answers=s.review.answers)
    )
    old = s.reviewed_hash
    activate(s, "talus_slope")
    assert s.review.status == "Edit"
    db.edit(
        s,
        Edit(
            action="update",
            revision=0,
            instance_id=2,
            polygon=[[[(20, 20), (30, 20), (30, 30)]]],
        ),
    )
    assert s.derived["annotations"].stale
    activate(s, "debris_flow")
    assert (
        s.reviewed_hash == old
        and ann.current(s, "annotations")
        and s.review.status == "Approved"
    )
    assert ann.observe(s).mask_pixels == 70


def test_custom_and_unknown_class(tmp_path):
    tile(tmp_path, kind="unknown")
    h = taxonomy.Hazard(
        code="glacial",
        name="冰崩",
        english="Ice avalanche",
        color="#ff8040",
        group="rockfall",
    )
    v3.new_hazard(h)
    assert "陡崖" in prompts.library()["glacial"]["t5_report"]["body"]
    with pytest.raises(ValueError):
        v3.new_hazard(h)
    sid = register(tmp_path, class_map={1: h.code})[0]
    s = db.get(sid)
    assert "unmapped_class" in s.image_flags and s.triage_status == "quarantined"
    assert mask(s).sum() == 70


@pytest.mark.parametrize(
    "kind,provider,phase",
    [
        ("debris_flow", "qwen", "local_visual_obs"),
        ("talus_slope", "xiaomi", "local_visual_obs"),
        ("talus_slope", "deepseek_vision", "cloud_vlm_direct"),
        ("debris_flow", "xiaomi", "local_visual_obs"),
        ("debris_flow", "deepseek_vision", "t5_report"),
        ("rockfall", "xiaomi", "t1_t4_qa"),
    ],
)
def test_prompt_on_wire_and_restore(tmp_path, monkeypatch, kind, provider, phase):
    tile(tmp_path)
    s = db.get(register(tmp_path, hazard_type=kind)[0])
    seen = []
    vision_requests = []
    simulate = models.simulate

    def inspect(request):
        seen.append(json.loads(request.content))
        if request.url.path == "/deepseek_vision":
            vision_requests.append(seen[-1])
        return simulate(request)

    monkeypatch.setattr(models, "simulate", inspect)
    old = prompts.library()[kind][phase]["body"]
    ann.refresh(s, provider, True)
    ann.review(
        s, Review(status="Approved", reviewer="tester", answers=s.review.answers)
    )
    old_hash = s.prompt_hash
    seen.clear()
    prompts.update({kind: {phase: "验收区别 {{hazard_name}} {{modalities}}"}})
    assert db.page(1, 10, old_template=True)["total"] == 1
    assert db.get(s.id).review.status == "Approved"
    with pytest.raises(ValueError, match="已核验"):
        ann.refresh(s, provider, True)
    assert not seen
    ann.review(s, Review(status="Edit", answers=s.review.answers))
    assert ann.refresh(s, provider, True)["outcome"] == "suggested"
    assert s.prompt_hash == old_hash
    ann.adopt(s, s.version)
    content = json.dumps(seen, ensure_ascii=False)
    assert "验收区别" in content and prompts.GUARD in content and "严格 JSON" in content
    if "deepseek" in provider:
        assert vision_requests and "image_url" in json.dumps(vision_requests)
    assert s.prompt_hash != old_hash and s.prompt_template_version == 2
    assert db.page(1, 10, old_template=True)["total"] == 0
    assert all(k in s.review.answers["T4"] for k in ("DEM", "InSAR"))
    with pytest.raises(ValueError):
        prompts.update({kind: {phase: "{{not_a_variable}}"}})
    v3.restore(kind, phase)
    assert prompts.library()[kind][phase]["body"] == old


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


@pytest.mark.parametrize(
    "strategy", ["skip_existing", "prefer_newer", "quarantine_conflict"]
)
def test_merge_conflicts_and_mapping(tmp_path, strategy):
    base = write(
        tmp_path / "base.jsonl",
        [
            {
                "id": "x",
                "split": "test",
                "phash": "1111111111111111",
                "revision": 1,
                "footprint": [1, 1, 2, 2],
            }
        ],
    )
    extra = write(
        tmp_path / "new.jsonl",
        [
            {
                "uid": "x",
                "split": "test",
                "phash": "1111111111111111",
                "revision": 2,
                "footprint": [1, 1, 2, 2],
            },
            {"uid": "p", "split": "train", "phash": "1111111111111112"},
            {
                "uid": "geo",
                "split": "train",
                "phash": "3333333333333333",
                "footprint": [1.2, 1.2, 2.5, 2.5],
            },
            {"uid": "stale", "stale": True, "phash": "5555555555555555"},
            {
                "uid": "bad",
                "triage_status": "excluded_invalid",
                "phash": "5555555555555555",
            },
            {
                "uid": "ok",
                "split": "train",
                "phash": "5555555555555555",
                "comment": "keep",
            },
        ],
    )
    before = file_hash(Path(base))
    req = Merge(
        base=base,
        incoming=extra,
        incoming_mapping=Mapping(fields={"sample_id": "uid"}),
        strategy=strategy,
    )
    summary = merge(req)
    assert summary["added"] == 1 and summary["records"] == 2
    assert (
        summary["reasons"]["cross_split"] == 2
        and summary["reasons"]["stale"] == summary["reasons"]["excluded"] == 1
    )
    assert summary["replaced"] == (strategy == "prefer_newer")
    assert summary["skipped"] == (strategy == "skip_existing")
    target = Path(summary["output"])
    assert target != Path(base).parent and (target / "merge_diff_report.json").is_file()
    assert (
        json.loads((target / "benchmark.json").read_text())["samples"][1][
            "original_record"
        ]["comment"]
        == "keep"
    )
    assert file_hash(Path(base)) == before and merge(req)["output"] != summary["output"]


def test_gold_protected_and_explicit_downgrade(tmp_path):
    tile(tmp_path)
    s = db.get(register(tmp_path)[0])
    ann.refresh(s)
    out = export_package([s], "benchmark_v1")
    record = release_rows(out)[0]
    folder = WORK / "exports" / out["id"]
    record.update(
        annotation_tier="gold",
        mode="benchmark_v2",
        human_reviewed=True,
        test_only=False,
        status="Approved",
    )
    base = write(tmp_path / "gold.jsonl", [record])
    incoming = write(
        tmp_path / "new.jsonl",
        [
            {
                "id": "extra",
                "split": "train",
                "phash": "2222222222222222",
                "annotation_tier": "silver",
            }
        ],
    )
    req = Merge(base=base, incoming=incoming, base_mapping=Mapping(root=str(folder)))
    result = merge(req)
    assert result["records"] == 1 and result["reasons"] == {"gold_required": 1}
    req.downgrade = True
    result = merge(req)
    assert (
        result["records"] == 2
        and result["mode"] == "benchmark_v1"
        and result["studio_records"] == 1
    )


def test_real_nodata_and_damaged_mask(tmp_path):
    tile(tmp_path, "first")
    tile(tmp_path, "second", seed=92)
    valid = np.zeros((80, 80), np.uint8)
    valid[:8] = 255
    (tmp_path / "valid").mkdir()
    Image.fromarray(valid).save(tmp_path / "valid" / "first.png")
    (tmp_path / "mask" / "second.png").write_bytes(b"incomplete")
    cfg = source(
        tmp_path, modalities={"valid": "valid/*.png"}, mask_pattern="mask/*.png"
    )
    assert generic.preview(cfg)["modalities"]["valid"] == 1
    ids = v3.add(v3.create(cfg)["id"], 0, 20)["ids"]
    a, b = map(db.get, ids)
    assert a.quality_metrics["valid_ratio"] == 0.1 and "high_nodata" in a.image_flags
    assert "corrupted" in b.image_flags
    assert a.triage_status == b.triage_status == "quarantined"


def test_explicit_source_thresholds_and_migration(tmp_path):
    tile(tmp_path, kind="blur")
    sid = register(tmp_path, thresholds={"min_blur": 0})[0]
    s = db.get(sid)
    assert s.quality_checked and s.triage_status == "active"
    with db.connect() as con:
        legacy = s.model_dump_json(
            exclude={
                "quality_checked",
                "thresholds",
                "quality_metrics",
                "hazard_states",
                "hazard_types",
            }
        )
        con.execute("update samples set record=? where id=?", (legacy, sid))
        con.execute("pragma user_version=2")
    history = db.audit(sid)
    db.init()
    db.init()
    s = db.get(sid)
    assert db.audit(sid) == history and not s.quality_checked
    with pytest.raises(ValueError, match="隔离"):
        export_package([s], "benchmark_v1")
    assert db.get(sid).triage_status == "quarantined"
    assert db.audit(sid)[:-1] == history


def test_rag_card_archived_when_excluded(tmp_path):
    tile(tmp_path)
    declaration = {
        "source": "汛期",
        "split": "train",
        "region": "A",
        "reviewer": "qa",
        "confirmed": True,
        "evidence": "test",
    }
    sid = register(tmp_path, declaration=declaration)[0]
    s = db.get(sid)
    ann.refresh(s)
    ann.review(
        s, Review(status="Approved", reviewer="tester", answers=s.review.answers)
    )
    rag.edit(
        "cases",
        "case",
        {
            "sample_id": sid,
            "summary_text": "示例",
            "case_type": "positive",
            "required_modalities": ["RGB"],
        },
    )
    assert len(rag.load("cases")) == 1
    v3.triage(
        Decision(ids=[sid], status="excluded_invalid", reason="误放", reviewer="test")
    )
    assert not rag.stored("cases")
    assert "rag_case_sync" not in db.get(sid).derived
    assert not db.page(1, 10, quality="pending")["total"]
    assert list((WORK / "backups").glob("excluded-cases-*.json"))


def test_edit_restore_and_json_import_is_atomic(tmp_path):
    template = v3.download()
    assert len(template["rockfall"]) == 5
    template["debris_flow"]["t5_report"] = "模板甲 {{modalities}}"
    v3.upload(template)
    assert v3.download() == template
    with pytest.raises(ValueError):
        v3.upload({"debris_flow": {"t5_report": "不应保存", "bad": "错误"}})
    assert v3.download() == template
    v3.restore("debris_flow", "t5_report")
    assert (
        v3.download()["debris_flow"]["t5_report"]
        == prompts.FACTORY["debris_flow"]["t5_report"]
    )


def test_legacy_index_and_custom_import_roundtrip(tmp_path):
    tile(tmp_path)
    tile(tmp_path, "other", seed=5)
    old = {
        "id": "a",
        "gt_facts": {"ok": True},
        "images": ["rgb/a.png"],
        "mask": "mask/a.png",
        "human_reviewed": True,
    }
    base = tmp_path / "benchmark.json"
    base.write_text(
        json.dumps({"schema_version": "formal_benchmark_v2", "samples": [old]})
    )
    extra = write(
        tmp_path / "new.jsonl",
        [{"source": {"code": "b"}, "photos": ["archive/other.png"], "split": "train"}],
    )
    mapping = Mapping(
        fields={"sample_id": "source.code", "rgb": "photos.0"},
        paths={"archive": str(tmp_path / "rgb")},
    )
    req = Merge(base=str(base), incoming=extra, incoming_mapping=mapping)
    res = merge(req)
    assert res["records"] == 2 and not res["studio_records"]
    first = json.loads((Path(res["output"]) / "benchmark.json").read_text())["samples"][
        0
    ]
    assert first["original_record"] == old and first["annotation_tier"] == "development"
    repeat = merge(req.model_copy(update={"base": res["output"]}))
    assert repeat["records"] == 2 and repeat["quarantined"] == 1
    path = Path(res["output"]) / "benchmark.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="摘要"):
        merge(req.model_copy(update={"base": res["output"]}))


def test_empty_mask_cannot_reach_manual_model(tmp_path):
    from backend.api.routes import model_sample

    tile(tmp_path, kind="empty")
    sid = register(tmp_path)[0]
    with pytest.raises(ValueError, match="隔离区"):
        model_sample(sid)
    decide([sid], "active")
    assert model_sample(sid).id == sid


def test_external_verified_base_requires_explicit_review(tmp_path):
    record = {
        "id": "external",
        "status": "Approved",
        "human_reviewed": True,
        "stale": False,
        "phash": "1111111111111111",
        "annotation_tier": "gold",
    }
    base = write(tmp_path / "external.jsonl", [record])
    extra = write(
        tmp_path / "extra.jsonl",
        [{"id": "new", "phash": "eeeeeeeeeeeeeeee", "annotation_tier": "silver"}],
    )
    req = Merge(base=base, incoming=extra, preview=True)
    assert merge(req)["reasons"] == {"gold_required": 1}
    write(Path(base), [{**record, "human_reviewed": False}])
    with pytest.raises(ValueError, match="gold_required"):
        merge(req)
