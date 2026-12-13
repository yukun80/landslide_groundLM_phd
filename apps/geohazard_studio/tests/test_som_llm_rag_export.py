import hashlib
import json
import zipfile

import httpx
import pytest

from backend import db
from backend.core import llm_providers as llm
from backend.core import rag_workshop as rag
from backend.core.adapters import from_list
from backend.core.benchmark_exporter import export_package
from backend.core.osm_gis_engine import facts
from backend.schemas import BenchmarkExport, Review
from backend.settings import WORK


@pytest.mark.parametrize(
    "text",
    [
        "坡度为30°",
        "检测到明显形变",
        "沉降速率为 8 mm/yr",
        "精确高差约为150米",
        "坡角是20度",
        "发生明显沉降",
    ],
)
def test_guards(text):
    with pytest.raises(ValueError):
        llm.validate_answers({"T4": text}, ["RGB"], {})


def test_no_physical():
    s = from_list("GDCLD", "train", [0])[0]
    f = facts(s)
    assert f.physical == {}
    answer = llm.draft(s, f, "local")
    assert (
        "缺少 InSAR" in answer["answers"]["T4"]
        and "缺少 DEM" in answer["answers"]["T4"]
    )
    assert len(llm.questions(["RGB"], {})) == 2
    assert llm.panel(s).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        Review(status="Abstain", reviewer="test")


@pytest.mark.parametrize("provider", ["qwen", "deepseek_vision", "xiaomi"])
def test_protocol_cache_retry(synthetic, monkeypatch, provider):
    f = facts(synthetic)
    calls = []
    monkeypatch.setenv("QWEN_BASE_URL", "http://127.0.0.1:9998/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    monkeypatch.setenv("STUDIO_MANAGE_MODELS", "0")

    def post(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.ConnectError("test")
        answers = llm.template(f)
        text = json.dumps(answers)
        payload = (
            {"answers": answers}
            if provider == "xiaomi"
            else {"choices": [{"message": {"content": text}}]}
        )
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setenv("STUDIO_OFFLINE", "0")
    monkeypatch.setenv("STUDIO_INTERACTIVE_LIMIT", "20")
    monkeypatch.setenv("XIAOMI_LENS_URL", "http://127.0.0.1:9999/vision")
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    db.init()
    assert not llm.draft(synthetic, f, provider)["cached"]
    assert llm.draft(synthetic, f, provider)["cached"] and len(calls) == 2


def test_leakage(synthetic, monkeypatch):
    obj = rag.signature(synthetic)
    assert len(rag.compare(obj, obj)) == 6
    for key in (
        "source_sample_id",
        "image_sha256",
        "optical_sha256",
        "dhash",
        "phash",
        "footprint",
    ):
        assert rag.compare(obj, {key: obj[key]}) == [key]
    assert rag.compare(obj, {"dhash": obj["dhash"] ^ 3}) == ["dhash"]
    monkeypatch.setattr(rag, "reference", lambda name: {"samples": [obj]})
    assert rag.audit([synthetic], [])["leaks_found"] == 1
    with pytest.raises(ValueError):
        export_package([synthetic], "reviewed")
    with pytest.raises(ValueError):
        rag.check_card(
            "rules",
            {
                "rule_id": "r",
                "title": "无来源",
                "rule_text": "abc",
                "required_modalities": ["RGB"],
            },
        )
    with pytest.raises(ValueError):
        rag.check_card("rules", {"rule_id": "r", "title": "无模态", "rule_text": "abc"})


def test_export_subset(synthetic):
    db.init()
    out = export_package([synthetic], "preview")
    with zipfile.ZipFile(WORK / "exports" / (out["id"] + ".zip")) as package:
        assert package.testzip() is None
        for k, h in out["sha256"].items():
            assert hashlib.sha256(package.read(k)).hexdigest() == h
        rows = [
            json.loads(line) for line in package.read("benchmark.jsonl").splitlines()
        ]
        assert len(rows) == 3
        for row in rows:
            BenchmarkExport.model_validate(row)
        assert rows[0]["atomic_facts"]["physical"] == {} and "insar_mean" not in str(
            rows[0]
        )
        assert set(rows[1]["raw"]) == {"RGB", "DEM"}
        assert len(rows[0]["tasks"]["T1"]["refusal_tests"]) == 2
        assert all(not row["human_reviewed"] for row in rows)


def test_explicit_review_routing_and_clean_release(synthetic, monkeypatch, tmp_path):
    """仅使用测试目录与虚拟对照，不在用户数据登记审核。"""
    db.init()
    monkeypatch.setattr(rag, "FOLDER", tmp_path)
    foreign = {
        "source_sample_id": "foreign",
        "dhash": synthetic.dhash ^ ((1 << 64) - 1),
        "optical_sha256": "foreign",
        "image_sha256": "foreign",
        "footprint": [1, 1, 2, 2],
    }
    monkeypatch.setattr(rag, "reference", lambda name: {"samples": [foreign]})
    with pytest.raises(ValueError):
        export_package([synthetic], "reviewed")
    db.save(synthetic, "import", {})
    from backend.core import annotations

    # 该统计测试的原始掩码覆盖全图，需先在隔离区确认。
    from backend.core.quality_triage import Decision

    assert "mask_area" in synthetic.image_flags
    db.decide_many(
        Decision(
            ids=[synthetic.id],
            status="active",
            reason="全幅统计对照",
            reviewer="fixture",
        )
    )
    synthetic = db.get(synthetic.id)
    annotations.refresh(synthetic)
    reviewed = Review(
        status="Approved",
        reviewer="automated fixture",
        answers=llm.template(facts(synthetic)),
    )
    annotations.review(synthetic, reviewed)
    rule = {
        "title": "测试",
        "required_modalities": ["RGB"],
        "rule_text": "仅可参考光学特征",
        "source_pdf": "source.pdf",
        "source_section_or_page": "1",
    }
    rag.edit("rules", "test", rule)
    rag.edit(
        "cases",
        "case-test",
        {
            "sample_id": synthetic.id,
            "case_type": "positive",
            "required_modalities": ["RGB"],
            "summary_text": "测试",
        },
    )
    release = export_package([synthetic], "reviewed")
    assert release["reviewed_views"] == 1 and release["leaks"] == 0
    rag.edit("rules", "test", None)
    assert not rag.load("rules")
    synthetic.split = "test"
    assert rag.audit([synthetic], rag.load("cases"))["leaks_found"] > 0
    with pytest.raises(ValueError):
        export_package([synthetic], "reviewed")
