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
    assert "InSAR" in answer["answers"]["T4"] and (
        "DEM" in answer["answers"]["T4"] or "高程" in answer["answers"]["T4"]
    )
    assert len(llm.questions(["RGB"], {})) == 2
    assert llm.panel(s).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        Review(status="Abstain", reviewer="test")


@pytest.mark.parametrize("provider", ["bailian_qwen4_max", "local_openai"])
def test_protocol_cache_retry(synthetic, monkeypatch, provider):
    f = facts(synthetic)
    calls = []
    monkeypatch.setenv("DASHSCOPE_API_KEY", "fixture")
    monkeypatch.setenv("STUDIO_OFFLINE", "0")
    monkeypatch.setenv("STUDIO_INTERACTIVE_LIMIT", "20")

    def post(url, **kw):
        calls.append((url, kw["json"]))
        if len(calls) == 1:
            raise httpx.ConnectError("test")
        visual = {
            "surface_cover": "bare_soil_rock",
            "tone_contrast": "bright_exposed",
            "plan_shape": "irregular_patch",
            "boundary_clarity": "partially_blurred",
            "micro_features": [],
            "confusion_risk": "none_obvious",
            "optical_visibility": "clear_landslide_signature",
            "visual_summary": "目标区可见浅灰褐色不规则裸露斑块，与周边深绿色植被对比度明显。",
        }
        payload = {
            "choices": [
                {"message": {"content": json.dumps(visual, ensure_ascii=False)}}
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 90, "total_tokens": 290},
        }
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    db.init()
    first = llm.draft(synthetic, f, provider)
    assert not first["cached"]
    second = llm.draft(synthetic, f, provider)
    assert second["cached"] and len(calls) == 2
    if provider == "bailian_qwen4_max":
        assert calls[-1][1].get("enable_thinking") is False
        assert calls[-1][1].get("temperature") == 0.0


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


def test_v5_dropout_hidden_conflict_and_renderer_polishes():
    """回归验证：隐蔽冲突反事实遮挡零越权、无重复词、常规地貌混淆不误入软告警。"""
    from backend.core import benchmark_exporter, quality_gates, text_renderer
    from backend.core.evidence_schema import AtomicEvidence, VisualEvidence
    from backend.schemas import AtomicFacts

    full_facts = AtomicFacts(
        sample_id="s-hidden",
        revision=0,
        mask_pixels=120,
        geo={"relationships": {}, "osm_status": "skipped_no_crs"},
        available_modalities=["RGB", "DEM", "InSAR"],
        calibration_modes={
            "DEM": "calibrated_physical",
            "InSAR": "uncalibrated_signed_float",
        },
        abstention_manifest=[
            "insar_uncalibrated_no_absolute_rate",
            "no_vector_context",
            "low_res_no_micro_landform",
        ],
        spatial={
            "instance_count": 1,
            "primary_grid_position": "中心",
            "covered_grid_positions": ["中心"],
            "area_grade": "small",
            "area_grade_label": "局部小范围",
            "area_ratio": 0.04,
            "resolution_tier": "mid_low_res",
            "policy_role": "dev_and_train",
            "touches_border": False,
        },
        physical={
            "DEM": {
                "count": 120,
                "relief_m": 150.0,
                "slope_deg": {
                    "count": 120,
                    "mean": 28.0,
                    "p90": 35.0,
                    "steep_ratio_gt25": 0.68,
                    "slope_grade": "较陡坡",
                },
            },
            "InSAR": {
                "count": 120,
                "contrast": {
                    "contrast_level": "significant_anomaly",
                    "relative_sign": "negative",
                    "anomaly_trigger": "median_shift",
                },
            },
        },
        instances=[{"id": 1, "pixels": 120, "grid_position": "中心"}],
    )
    hidden_visual = VisualEvidence(
        surface_cover="mixed_cover",
        tone_contrast="moderate_contrast",
        plan_shape="irregular_patch",
        boundary_clarity="partially_blurred",
        micro_features=[],
        confusion_risk="road_cut_or_quarry",
        optical_visibility="weak_or_subtle_signature",
        visual_summary="目标区呈灰褐与浅绿交杂色调，边界与周边林地渐变过渡。",
    )
    hidden_ev = AtomicEvidence(
        visual=hidden_visual,
        scene_hint="hidden_conflict",
    )
    for subset in (["RGB"], ["RGB", "DEM"]):
        sub_facts = benchmark_exporter.filtered(full_facts, subset)
        rendered = text_renderer.render_v5(facts=sub_facts, evidence=hidden_ev)
        assert quality_gates.validate_rendered_answers(
            dict(rendered["answers"]), sub_facts
        ) == []
        assert "隐蔽活动性" not in str(rendered["answers"]["T1"])
        assert "光学—形变特征冲突" not in str(rendered["report_3layer"])

    clear_visual = VisualEvidence(
        surface_cover="bare_soil_rock",
        tone_contrast="bright_exposed",
        plan_shape="irregular_patch",
        boundary_clarity="sharp",
        micro_features=[],
        confusion_risk="road_cut_or_quarry",
        optical_visibility="clear_landslide_signature",
        visual_summary="浅灰白色裸露斑块与周边深绿植被形成明显色调反差。",
    )
    clear_ev = AtomicEvidence(
        visual=clear_visual,
        scene_hint="regular",
    )
    clear_rendered = text_renderer.render_v5(facts=full_facts, evidence=clear_ev)
    assert "光学光学" not in str(clear_rendered["report_3layer"])

    gate_routine = quality_gates.evaluate_gate4(clear_visual, full_facts, [], 1)
    assert gate_routine["review_queue"] == "auto_pass_spotcheck"
    assert "confusion_road_cut_or_quarry" in gate_routine["diagnostic_tags"]

    cloud_visual = clear_visual.model_copy(update={"confusion_risk": "shadow_or_cloud"})
    gate_cloud = quality_gates.evaluate_gate4(cloud_visual, full_facts, [], 1)
    assert gate_cloud["review_queue"] == "soft_flagged"
    assert "confusion_shadow_or_cloud" in gate_cloud["soft_flags"]


def test_db_page_readiness_counts_and_attention_filter(synthetic):
    """验证样本库增量就绪计数与需关注（冲突/告警）筛选不破坏原有 counts 契约。"""
    db.init()
    synthetic.id = "attn-sample-001"
    synthetic.key = "attn_unique_key_001"
    db.save(synthetic, "import", {})
    synthetic = db.get("attn-sample-001")
    synthetic.triage_status = "active"
    synthetic.text_pipeline_mode = "v5_slot_fill"
    synthetic.derived = {}
    synthetic.review.answers = {"T1": "a", "T2": "b", "T3": "", "T4": "d", "T5": "e"}
    synthetic.gate_report = {"passed": True, "review_queue": "high_value_conflict"}
    synthetic.mask_confirmation = {"revision": synthetic.revision, "decision": "keep"}
    db.save(synthetic, "draft", {})
    res = db.page(1, 20, q="attn_unique_key_001")
    assert res["counts"]["total"] == 1
    assert res["counts"]["ready"] == 1
    assert res["counts"]["attention"] == 1
    assert res["counts"]["mask_confirmed"] == 1
    assert res["counts"]["pending"] == 1
    filtered = db.page(1, 20, drafting="attention")
    assert any(item["id"] == synthetic.id for item in filtered["items"])
