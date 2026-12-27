"""V4 离线验收。隔离测试只使用合成影像、模拟审核人和模拟接口。"""

import fcntl
import json
import shutil
import socket
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mask_helpers import confirm_pool
from PIL import Image

from backend import db
from backend.core import annotations as ann
from backend.core import batch_runner as batch
from backend.core import benchmark_merger as merger
from backend.core import cohort_planner as cp
from backend.core import knowledge_importer as ki
from backend.core import knowledge_pack as pack
from backend.core import lineage
from backend.core import rag_workshop as rag
from backend.core.adapters import generic
from backend.core.benchmark_exporter import ScopedExport, export_package, scoped
from backend.core.instance_engine import activate, targets
from backend.core.quality_triage import Decision
from backend.main import app
from backend.schemas import Edit, KnowledgeChunk, Review
from backend.settings import WORK, digest, file_hash
from scripts import start_studio
from scripts.benchmark_cohorts import populate


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "unit.sqlite")
    monkeypatch.setattr(rag, "FOLDER", tmp_path)
    monkeypatch.setattr(
        rag,
        "reference",
        lambda name: {"samples": [{"id": "outside", "footprint": [30, 30, 31, 31]}]},
    )
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_OFFLINE", "1")
    db.init()


def sample_pool(base, n=3):
    for sub in ("rgb", "mask"):
        (base / sub).mkdir(exist_ok=True)
    for i in range(n):
        pixels = np.random.default_rng(i).integers(20, 240, (48, 48, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(base / "rgb" / f"{i}.png")
        mask = np.zeros((48, 48), dtype=np.uint8)
        mask[1:10, 2:13] = 1
        if not i:
            mask[21:29, 31:39] = 2
        Image.fromarray(mask).save(base / "mask" / f"{i}.png")
    spec = generic.Source(
        name="坡面",
        root=str(base),
        mask_pattern="mask/{stem}.png",
        class_map={1: "landslide", 2: "talus_slope"},
        declaration={
            "source": "坡面",
            "split": "train",
            "prefix": "",
            "region": "试验区",
            "evidence": "测试",
            "reviewer": "离线验收",
            "confirmed": True,
        },
    )
    for item in generic.scan(spec):
        s = generic.sample(spec, item["paths"])
        db.save(s, "import", {})
    return db.records()


def run(**kwargs):
    job = batch.create_job(batch.Recipe(provider="local_openai", simulate=True, **kwargs))
    batch.run(job)
    result = batch.status(job)
    assert result["state"] == "completed", result
    return result


def test_1000_images_100_target_and_reuse(tmp_path, monkeypatch):
    populate(1000, 50)
    plan = cp.Plan(
        name="dev_100",
        target_total=100,
        quotas={"A": 50, "B": 30, "C": 20},
        stratify="modality_group",
    )
    report, chosen = cp.select(plan)
    assert Counter(r["source"] for r in chosen) == plan.quotas
    assert {r["triage_status"] for r in chosen} == {"active"}
    assert not report["shortage"] and report["ignored"] == {"excluded_invalid": 50}
    assert cp.select(plan) == (report, chosen)
    cid = cp.create(plan, report["fingerprint"])["cohort_id"]
    members = set(cp.member_ids(cid))
    assert len(members) == 100 and db.page(1, 40, cohort_id=cid)["total"] == 100
    calls = []

    # 大池只模拟观测和推理，实际使用 SQLite 队列、分阶段处理、复用判断和审核状态。
    def mock_source(s):
        return s.source_signature

    def observe(s):
        s.derived["atomic_facts"] = ann.ref(s)
        s.derived["som_preview"] = ann.ref(s)

    def simulate(s, *args):
        calls.append(s.id)
        s.review.answers = {f"T{i}": "离线响应" for i in range(1, 6)}
        s.derived["annotations"] = ann.ref(s)
        if len(calls) % 2:
            s.review.status = "Approved"
            s.review.reviewer = "测试"
            s.reviewed_hash = s.mask_revision_hash
        db.save(s, "draft", {})

    monkeypatch.setattr(batch, "source_signature", mock_source)
    monkeypatch.setattr("backend.core.mask_refinement.source_signature", mock_source)
    confirm_pool()
    monkeypatch.setattr(batch, "refresh", simulate)
    monkeypatch.setattr(batch, "observe", observe)
    monkeypatch.setattr(batch, "segment", lambda *a: pytest.fail("触发额外分割"))
    monkeypatch.setattr(batch.sam, "predict", lambda *a: pytest.fail("触发额外精修"))
    first = run(scope_mode="cohort", cohort_id=cid)
    assert set(calls) == members and len(calls) == 100 and first["processed"] == 100
    calls.clear()
    second = run(scope_mode="all_active")
    assert len(calls) == 850 and not set(calls) & members
    assert second["skipped_already_completed"] == 100 and second["processed"] == 850
    assert cp.plans(cid)[0]["reviewed"] == 50
    print(
        "V4 1000 originals, 50 excluded, cohort=50/30/20, skipped=100, new=850, repeat=0"
    )


def test_planner_shortage_and_frozen_scope():
    populate(30)
    spec = {
        "name": "小集",
        "quotas": {"A": 15, "B": 3, "C": 2},
        "target_total": 20,
        "quota_type": "count",
    }
    plan = cp.Plan(**spec)
    result, _ = cp.select(plan)
    assert result["shortage"] == 5 and not result["can_lock"]
    with pytest.raises(ValueError):
        cp.create(plan, result["fingerprint"])
    p = cp.Plan(**spec, shortfall_policy="redistribute_proportional")
    report, chosen = cp.select(p)
    assert Counter(r["source"] for r in chosen) == {"A": 10, "B": 6, "C": 4}
    cid = cp.create(p, report["fingerprint"])["cohort_id"]
    with pytest.raises(ValueError):
        cp.create(p, "stale")
    db.decide_many(
        Decision(
            ids=[chosen[0]["id"]],
            reason="实验",
            reviewer="验收",
            status="excluded_invalid",
        )
    )
    assert len(cp.member_ids(cid)) == 20 and cp.plans(cid)[0]["blocked"] == 1
    assert cp.select(cp.Plan(mode="full_active"))[0]["selected"] == 29
    with pytest.raises(ValueError):
        cp.Plan(target_total=9, quotas={"A": 20})


def test_multihazard_and_durable_first_silver(tmp_path, monkeypatch):
    pool = sample_pool(tmp_path)
    a = pool[0]
    assert len(targets(a)) == 2
    ann.refresh(a, "bailian_qwen4_max", True)
    first_hash = a.prompt_hash
    calls = []
    real = batch.refresh

    def trace(s, *args):
        calls.append(s.unit_id)
        return real(s, *args)

    monkeypatch.setattr(batch, "refresh", trace)
    confirm_pool()
    job = run(scope_mode="all_active")
    assert a.unit_id not in calls and a.id + "--talus_slope" in calls
    assert len(calls) == 3 and db.get(a.id).prompt_hash == first_hash
    assert (
        run(
            scope_mode="all_active",
            options={"consistency": True, "mask_policy": "candidate"},
        )["skipped_already_completed"]
        == 3
    )
    assert len(calls) == 3
    out = export_package([db.get(a.id)], "benchmark_v1", job["id"])
    assert out["images"] == 1 and out["samples"] == 2
    rest = scoped(ScopedExport(missing_only=True))
    assert rest["images"] == 2
    assert rest["generation_jobs"] == {job["id"]: 2}
    merged = merger.merge(
        merger.Merge(
            base=str(WORK / "exports" / out["id"]),
            incoming=str(WORK / "exports" / rest["id"]),
            preview=True,
        )
    )
    assert (
        merged["records"] == 4
        and merged["source_scopes"]["incoming"]["export_scope"] == "all_active"
    )
    folder = WORK / "exports" / out["id"]
    shutil.move(folder, tmp_path / "archived")
    repeat = scoped(ScopedExport())
    assert repeat["images"] == 3 and repeat["samples"] == 4
    for sample in db.records():
        for code in targets(sample):
            activate(sample, code)
            answers = {**sample.review.answers, "T5": "已复核。"}
            ann.review(
                sample, Review(status="Approved", reviewer="验收", answers=answers)
            )
    gold = scoped(ScopedExport(mode="benchmark_v2"))
    assert gold["silver_parents"] == {out["id"]: 2, rest["id"]: 2}
    report = json.loads(
        (WORK / "exports" / gold["id"] / "v1_to_v2_diff_report.json").read_text()
    )
    assert (
        report["paired_samples"] == 4
        and len(report["by_batch"]) == 2
        and report["rates"]["text_revised"] == 1
    )
    assert len(report["by_model"]) == 2 and len(report["by_prompt"]) >= 2
    cut = scoped(
        ScopedExport(
            mode="benchmark_v2",
            export_scope="quota_subset",
            plan=cp.Plan(target_total=2, quotas={"坡面": 100}),
        )
    )
    assert cut["images"] == 2
    changed = db.get(a.id)
    obj = next(o for o in changed.working_instances if o.label == "talus_slope")
    db.edit(
        changed,
        Edit(revision=changed.revision, action="delete", instance_id=obj.instance_id),
    )
    after = scoped(ScopedExport(mode="benchmark_v2"))
    diff = json.loads(
        (WORK / "exports" / after["id"] / "v1_to_v2_diff_report.json").read_text()
    )
    assert diff["not_promoted"] == [a.id + "--talus_slope"]
    assert not diff["samples"][a.unit_id]["mask_deleted"]
    assert diff["by_release"][out["id"]]["not_promoted"] == 1
    with db.connect() as con:
        con.execute("update silver_lineage set snapshot='{}'")
    with pytest.raises(ValueError, match="银标摘要"):
        scoped(ScopedExport(mode="benchmark_v2"))


def test_knowledge_roundtrip(tmp_path, monkeypatch):
    # 手工录入降级测试不应尝试启动用户已配置的本地服务。
    monkeypatch.delenv("QWEN_BASE_URL", raising=False)
    from scripts.verify_knowledge import verify

    book = tmp_path / "book"
    (book / "images").mkdir(parents=True)
    pic = book / "images" / "图 1.png"
    Image.new("RGB", (24, 24), "navy").save(pic)
    md = book / "地学.md"
    md.write_text(
        "# 形成区\n判读说明\n![岩屑](images/图%201.png)\n\n|部位|特征|\n|---|---|\n|坡脚|碎屑|\n\n## 第二章\n待审"
    )
    initial = {p: file_hash(p) for p in [md, pic]}
    with TestClient(app) as client:
        cards = (
            client.post("/api/knowledge/import/preview", json={"directory": str(book)})
            .raise_for_status()
            .json()
        )
        assert len(cards) == 2 and not rag.load("rules")
        one = cards[0]
        assert one["structured_tables"][0]["rows_json"] == [
            {"部位": "坡脚", "特征": "碎屑"}
        ]
        table = (
            client.post(
                "/api/knowledge/assets/tables",
                files={"file": ("table.png", pic.read_bytes())},
            )
            .raise_for_status()
            .json()["path"]
        )
        one["structured_tables"][0]["table_image_rel_path"] = table
        client.post("/api/knowledge/import/confirm", json=cards).raise_for_status()
        assert (
            client.post("/api/knowledge/import/confirm", json=cards).status_code == 422
        )
        assert client.post("/api/knowledge/packs?pack_tier=official").status_code == 422
        one["figure_examples"][0].update(
            visual_cues="扇形", verified=True, modality="DEM"
        )
        one["structured_tables"][0].update(verified=True)
        client.put(
            "/api/knowledge/rules/" + one["rule_id"], json=one
        ).raise_for_status()
        legacy = {
            k: v
            for k, v in one.items()
            if k not in ("figure_examples", "structured_tables", "hazard_types")
        }
        rag.edit("rules", one["rule_id"], legacy)
        assert "examples" not in rag.usable_rule(one, "landslide", ["RGB"])
        assert "tables" in rag.usable_rule(one, "landslide", ["RGB"])
        assert len(rag.usable_rule(one, "landslide", ["RGB", "DEM"])["examples"]) == 1
        real = (
            client.post("/api/knowledge/packs?pack_tier=official")
            .raise_for_status()
            .json()
        )
        draft = pack.publish("preview")
        assert draft["rules"] == 2 and real["rules"] == 1 and real["assets"] == 2
        assert client.get(real["download"]).status_code == 200
        target = tmp_path / real["id"]
        shutil.copytree(real["output"], target)
        for line in (target / "multimodal_chunks.jsonl").read_text().splitlines():
            assert KnowledgeChunk.model_validate_json(line).verified
        assert verify(target, allow_test=True)["chunks"] == 3
        with pytest.raises(ValueError):
            verify(Path(draft["output"]))
        assert all(file_hash(p) == h for p, h in initial.items())
        request = {"provider": "local_openai", "path": table}
        assert (
            client.post("/api/knowledge/tables/draft", json=request).status_code == 422
        )
        assert (
            client.post(
                "/api/knowledge/tables/draft", json={**request, "simulate": True}
            )
            .raise_for_status()
            .json()["verified"]
            is False
        )
        shutil.move(ki.asset(table, "tables"), tmp_path / "lost.png")
        with pytest.raises(ValueError, match="附件"):
            pack.publish("official")


def test_table_guard_and_v3_citation(tmp_path):
    table = ki.parse_table('指标,单位,文字\n坡位,米,"甲,乙"\n坡脚,米,碎屑')
    assert ki.parse_table(table["markdown_table"]) == table
    for text in ("a,a\n3,4", "x,y\none", "x,y\n1,2,3", "<table rowspan='2'>"):
        with pytest.raises(ValueError):
            ki.parse_table(text)
    for link in [
        "../book.png",
        "https://test.invalid/im.jpg",
        "%2e%2e/f.png",
        "/etc/passwd",
    ]:
        with pytest.raises(ValueError):
            ki.image_link(tmp_path, tmp_path, link)
    rule = {
        "rule_id": "R23",
        "title": "岩性",
        "source_pdf": "试验.pdf",
        "source_section_or_page": "1",
        "rule_text": "颜色",
        "required_modalities": ["RGB"],
        "route_reviewed": True,
    }
    (tmp_path / "rules.json").write_text(json.dumps({"rules": [rule]}))
    old = digest(json.dumps(rule, sort_keys=True))
    assert rag.rule_digest(rag.load("rules")[0]) == old
    sample = sample_pool(tmp_path, 1)[0]
    ann.refresh(sample, "local_openai", True)
    assert sample.cited_rules == {}
    rule["structured_tables"] = [
        {
            "table_id": "T1",
            "title": "形变",
            "markdown_table": "| 类型 | 值 |\n|---|---|\n|形变|10 mm/yr|",
        }
    ]
    with pytest.raises(ValueError):
        rag.edit("rules", "R23", rule)


def test_repeated_migration_preserves_history(tmp_path):
    s = sample_pool(tmp_path, 2)[1]
    ann.refresh(s)
    out = export_package([s], "benchmark_v1")
    before = db.audit(s.id)
    with db.connect() as con:
        con.execute("DELETE FROM silver_lineage")
        con.execute("pragma user_version=3")
    db.init()
    db.init()
    assert lineage.first_silver({s.unit_id})[s.unit_id]["release_id"] == out["id"]
    assert db.audit(s.id) == before and db.get(s.id) == s


def test_case_leakage_and_revision(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 2)[1]
    ann.refresh(s, "local_openai", True)
    ann.review(
        s, Review(status="Approved", reviewer="离线测试", answers=s.review.answers)
    )
    rag.edit(
        "cases",
        "C-test",
        {
            "sample_id": s.id,
            "case_type": "regular",
            "summary_text": "演示案例",
            "required_modalities": ["RGB"],
        },
    )
    result = pack.publish("official")
    assert result["cases"] == 1
    chunks = (Path(result["output"]) / "multimodal_chunks.jsonl").read_text()
    assert KnowledgeChunk.model_validate_json(chunks).chunk_type == "case_prototype"
    with monkeypatch.context() as ctx:
        ctx.setattr(
            rag,
            "reference",
            lambda _: {
                "samples": [
                    {"id": "elsewhere", "phash": s.phash, "footprint": [30, 30, 31, 31]}
                ]
            },
        )
        for tier in [True, False]:
            cases, audit = pack.safe_cases(tier)
            assert not cases and audit["excluded"] == {"C-test": "overlap"}
    sample = db.get(s.id)
    db.edit(sample, Edit(revision=sample.revision, action="clear"))
    for tier in [True, False]:
        cases, audit = pack.safe_cases(tier)
        assert not cases and audit["excluded"] == {"C-test": "stale"}


def test_split_protection_and_quality_preference():
    populate(30)
    rows = db.records()
    first = next(s for s in rows if s.split == "train")
    second = next(s for s in rows if s.split == "test")
    good = next(
        s
        for s in rows
        if s.split == "train" and s.source == first.source and s.id != first.id
    )
    second.phash = first.phash
    blocked = next(s for s in rows if s.split == "val")
    blocked.triage_status = "quarantined"
    with db.connect() as con:
        db.index(con, second)
        db.index(con, blocked)
        for s in rows:
            if s.source == first.source and s.id != good.id:
                s.quality_metrics = {"raw_fraction": 0}
                db.index(con, s)
    report, chosen = cp.select(cp.Plan(mode="full_active"))
    assert report["ignored"] == {"quarantined": 1, "duplicate": 2}
    assert len(chosen) == 27
    p = cp.Plan(
        target_total=1,
        splits=["train"],
        quotas={first.source: 100},
        prefer_quality=True,
    )
    report, chosen = cp.select(p)
    assert chosen[0]["id"] == good.id
    assert report["ignored"]["duplicate"] == 1
    assert "test" not in report["split_distribution"]


def lock_plan(name, size, **kwargs):
    plan = cp.Plan(name=name, target_total=size, quotas={"A": 100}, **kwargs)
    return cp.create(plan, cp.select(plan)[0]["fingerprint"])["cohort_id"]


def test_cohort_version_matches_list_trash_and_preview():
    populate(12)
    cid = lock_plan("试做", 3)
    with TestClient(app) as client:
        settings = client.get("/api/settings").raise_for_status()
        assert settings.json()["cohort_api_version"] == 2
        assert settings.headers["cache-control"] == "no-store"
        rows = client.get("/api/cohorts").raise_for_status().json()
        assert rows[0]["created"] and rows[0]["revision"] == rows[0]["drafted"] == 0
        assert client.get("/api/cohorts/trash").raise_for_status().json() == []
        preview = client.get(f"/api/cohorts/{cid}/delete-preview").raise_for_status()
        assert preview.json()["cohort_id"] == cid and preview.json()["fingerprint"]
        assert preview.headers["cache-control"] == "no-store"
        missing = client.get("/api/cohorts/unknown/delete-preview")
        assert missing.status_code == 422 and "不存在" in missing.json()["detail"]


def test_startup_checks_port_and_workspace_before_build(monkeypatch, tmp_path):
    work = tmp_path / "startup"
    monkeypatch.setattr(start_studio, "WORK", work)
    before = file_hash(db.DB)
    monkeypatch.setattr(
        start_studio, "build_frontend", lambda: pytest.fail("不应更新页面")
    )
    with socket.create_server(("127.0.0.1", 0)) as listener:
        monkeypatch.setenv("STUDIO_PORT", str(listener.getsockname()[1]))
        with pytest.raises(SystemExit, match="已被占用"):
            start_studio.main()
        assert not work.exists()
    monkeypatch.setenv("STUDIO_PORT", "0")
    (work / "jobs").mkdir(parents=True)
    with (work / "jobs/studio.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="已有工作台运行"):
            start_studio.main()
    assert file_hash(db.DB) == before


def test_trash_restores_only_list_and_keeps_references():
    populate(27)
    main = lock_plan("开发", 6)
    pilot = lock_plan("试做", 2, within_cohort=main)
    reserve = lock_plan("备用", 3, exclude_cohort=main)
    before = {cid: cp.member_ids(cid) for cid in [main, pilot, reserve]}
    with TestClient(app) as client:
        path = "/api/cohorts/" + main

        def preview():
            return client.get(path + "/delete-preview").raise_for_status().json()

        def remove(info):
            return client.delete(path, params={"fingerprint": info["fingerprint"]})

        info = preview()
        assert {r["relation"] for r in info["linked"]} == {"within", "exclude"}
        assert info["total"] == 6
        assert remove(info).is_success
        assert remove(info).status_code == 422
        assert client.get(path).status_code == 422
        assert client.get("/api/samples", params={"cohort_id": main}).status_code == 422
        assert (
            client.post(
                "/api/exports",
                json={"export_scope": "cohort", "cohort_id": main, "preview": True},
            ).status_code
            == 422
        )
        for field in ["exclude_cohort", "within_cohort"]:
            assert (
                client.post(
                    "/api/cohorts/preview",
                    json={"target_total": 1, "quotas": {"A": 100}, field: main},
                ).status_code
                == 422
            )
        assert {r["cohort_id"] for r in client.get("/api/cohorts").json()} == {
            pilot,
            reserve,
        }
        for cid in [pilot, reserve]:
            assert cp.member_ids(cid) == before[cid]
        deleted = client.get("/api/cohorts/trash").json()[0]
        assert deleted["total"] == 6 and deleted["deleted_at"]
        other = lock_plan("开发", 1)
        rev = {"revision": deleted["revision"]}
        assert client.post(path + "/restore", json=rev).status_code == 422
        assert client.post(path + "/restore", json={**rev, "name": "原开发"}).is_success
        assert client.post(path + "/restore", json=rev).status_code == 422
        assert remove(info).status_code == 422
        assert (
            cp.plans(main)[0]["name"] == "原开发"
            and cp.plans(other)[0]["name"] == "开发"
        )
        assert not cp.trash() and cp.member_ids(main) == before[main]
        assert db.page(1, 40)["total"] == 27
        assert remove(preview()).is_success
        assert client.post(path + "/restore", json=rev).status_code == 422
        assert len(cp.trash()) == 1


def test_trash_rechecks_jobs_and_prevents_mutating_retries():
    populate(12)
    cid = lock_plan("正在执行", 3)
    recipe = batch.Recipe(
        scope_mode="cohort", cohort_id=cid, refinement_only=True, simulate=True
    )
    with db.connect() as con:
        old = cp.deletion_impact(con, cid)
    job = batch.create_job(recipe)
    for state in ("queued", "running"):
        batch.change_state(job, state)
        with pytest.raises(ValueError, match="暂停"):
            cp.move_to_trash(cid, old["fingerprint"])
    batch.change_state(job, "paused")
    with pytest.raises(ValueError, match="重新确认"):
        cp.move_to_trash(cid, old["fingerprint"])
    with db.connect() as con:
        con.execute(
            "update batch_job_items set error='failed' where job=? and seq=0", (job,)
        )
        fresh = cp.deletion_impact(con, cid)
    cp.move_to_trash(cid, fresh["fingerprint"])
    assert batch.status(job)["cohort_unavailable"]
    for run_job in (
        lambda: batch.run(job, retry=[0], max_paid_calls=100),
        lambda: batch.run(recipe),
    ):
        with pytest.raises(ValueError, match="回收站"):
            run_job()
    assert batch.failures(job) == [0]
    assert batch.status(job)["state"] == "paused"
    assert batch.status(job)["recipe"]["max_paid_calls"] == 0
    cp.restore(cid, cp.Restore(revision=1))
    assert not batch.status(job)["cohort_unavailable"]
    assert batch.status(job)["state"] == "paused"


def test_archived_pilot_keeps_first_silver_and_current_quality(tmp_path):
    sample_pool(tmp_path)
    spec = cp.Plan(name="主集", mode="full_active")
    main = cp.create(spec, cp.select(spec)[0]["fingerprint"])["cohort_id"]
    sub = spec.model_copy(update={"name": "试做", "within_cohort": main})
    pilot = cp.create(sub, cp.select(sub)[0]["fingerprint"])["cohort_id"]
    confirm_pool()
    run(scope_mode="cohort", cohort_id=pilot)
    out = scoped(ScopedExport(export_scope="cohort", cohort_id=pilot))
    archive = WORK / "exports" / (out["id"] + ".zip")
    signature = file_hash(archive)
    with db.connect() as con:
        preview = cp.deletion_impact(con, pilot)
    assert preview["drafted"] == 3 and preview["jobs"] == {"completed": 1}
    cp.move_to_trash(pilot, preview["fingerprint"])
    assert run(scope_mode="cohort", cohort_id=main)["processed"] == 0
    for sample in db.records():
        for code in targets(sample):
            activate(sample, code)
            ann.review(
                sample,
                Review(
                    status="Approved", reviewer="验收", answers=sample.review.answers
                ),
            )
    gold = scoped(
        ScopedExport(mode="benchmark_v2", export_scope="cohort", cohort_id=main)
    )
    assert gold["silver_parents"] == {out["id"]: 4}
    assert gold["cohort_overlap"] == {main: 3}
    assert gold["archived_cohort_overlap"] == {pilot: 3}
    assert file_hash(archive) == signature
    s = db.records()[1]
    s.triage_status = "excluded_invalid"
    db.save(s, "triage", {})
    cp.restore(pilot, cp.Restore(revision=1))
    assert db.get(s.id).triage_status == "excluded_invalid"
    assert cp.plans(pilot)[0]["blocked"] == 1


def test_upgrade_from_v4_keeps_original_members_and_trash():
    populate(18)
    key = lock_plan("开发", 5)
    before = cp.member_ids(key)
    with db.connect() as con:
        con.executescript("""
        CREATE TABLE legacy_cohorts(id TEXT PRIMARY KEY,name TEXT UNIQUE NOT NULL,created TEXT,recipe TEXT,preview TEXT);
        INSERT INTO legacy_cohorts SELECT id,name,created,recipe,preview FROM cohort_plans;
        DROP TABLE cohort_plans;
        ALTER TABLE legacy_cohorts RENAME TO cohort_plans;
        DROP TABLE cohort_events;
        PRAGMA user_version=4;
        """)
    backups = set((WORK / "backups").glob("before-v5-*"))
    db.init()
    assert len(set((WORK / "backups").glob("before-v5-*")) - backups) == 1
    assert cp.member_ids(key) == before and cp.plans(key)[0]["revision"] == 0
    with db.connect() as con:
        token = cp.deletion_impact(con, key)["fingerprint"]
    cp.move_to_trash(key, token)
    db.init()
    assert cp.trash()[0]["cohort_id"] == key and not cp.plans()
    new = lock_plan("开发", 2)
    assert new != key
    cp.restore(key, cp.Restore(revision=1, name="历史开发"))
    assert cp.member_ids(key) == before
    with db.connect() as con:
        assert [
            tuple(r)
            for r in con.execute(
                "select action,name from cohort_events order by revision"
            )
        ] == [("delete", "开发"), ("restore", "历史开发")]
