"""v5 文本标注管线全链路回归测试：统一客户端、对称形变、4-Gate、反事实遮挡与人工保护。"""

import json
import zipfile

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mask_helpers import confirm_pool
from test_studio_v4 import sample_pool

from backend import db
from backend.core import (
    annotations,
    assessment,
    evidence_schema,
    model_requests,
    osm_gis_engine,
    provider_profiles,
    quality_gates,
    rag_workshop,
    raster_engine,
)
from backend.core import batch_runner as batch
from backend.core import benchmark_exporter as exporter
from backend.core import cohort_planner as cp
from backend.core.instance_engine import variants
from backend.main import app
from backend.schemas import Edit, Review
from backend.settings import WORK


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    assert WORK.parent.name == "checks"
    monkeypatch.setattr(db, "DB", tmp_path / "unit.sqlite")
    monkeypatch.setattr(rag_workshop, "FOLDER", tmp_path)
    monkeypatch.setattr(
        rag_workshop,
        "reference",
        lambda _: {
            "samples": [
                {
                    "id": "outside",
                    "source_sample_id": "outside",
                    "footprint": [30, 30, 31, 31],
                }
            ]
        },
    )
    for key in ("TRAIN_MANIFEST", "SUPPLEMENT_MANIFEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STUDIO_OFFLINE", "1")
    db.init()


def recipe(**kwargs):
    return batch.Recipe(
        scope_mode="all_active",
        provider="bailian_qwen4_max",
        simulate=True,
        **kwargs,
    )


def run(spec):
    result = batch.status(batch.run(spec))
    assert result["state"] == "completed", result
    return result


def test_v5_cohort_drafting_manual_protection_and_slot_edit(tmp_path, monkeypatch):
    multi, template, human, approved = sample_pool(tmp_path, 4)
    for s in [template, human, approved]:
        annotations.refresh(s)
    answers = {**human.review.answers, "T5": "保留人工结论"}
    annotations.review(human, Review(status="Edit", answers=answers))
    annotations.review(
        approved,
        Review(status="Approved", reviewer="人工", answers=approved.review.answers),
    )
    plan = cp.Plan(name="四张", mode="full_active")
    cid = cp.create(plan, cp.select(plan)[0]["fingerprint"])["cohort_id"]
    sent_payloads = []
    orig_sim = model_requests.simulate

    def capture(request):
        body = json.loads(request.content)
        sent_payloads.append(body)
        assert body["model"] == "qwen4-max"
        assert body["temperature"] == 0.0
        assert body["enable_thinking"] is False
        parts = body["messages"][0]["content"]
        assert [p["type"] for p in parts] == ["text", "image_url"]
        assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        return orig_sim(request)

    monkeypatch.setattr(model_requests, "simulate", capture)
    spec = batch.Recipe(
        scope_mode="cohort",
        cohort_id=cid,
        provider="bailian_qwen4_max",
        simulate=True,
    )
    before = assessment.preview(batch.existing_ids(spec), spec.provider)
    assert before["counts"] == {"verified": 1, "improve": 3, "protect": 1}
    confirm_pool()
    result = run(spec)
    assert (
        result["outcomes"]["suggested"] == 1
        and result["skipped_already_completed"] == 1
    )
    assert len(sent_payloads) == 4
    assert db.get(approved.id).model_dump() == approved.model_dump()
    assert all(s.provider == "bailian_qwen4_max" for s in variants(db.get(multi.id)))
    saved_tpl = db.get(template.id)
    assert saved_tpl.text_schema_version == evidence_schema.SCHEMA_VERSION
    assert saved_tpl.atomic_evidence is not None
    assert "【感知与形态】" in saved_tpl.review.answers["T5"]
    assert "【物理事实与观测边界】" in saved_tpl.review.answers["T5"]
    assert "【跨模态综合研判】" in saved_tpl.review.answers["T5"]
    assert saved_tpl.review.answers["T3"] == ""
    assert "有效像素" not in saved_tpl.review.answers["T2"]
    assert "规范条款" not in saved_tpl.review.answers["T5"]
    # 人工修订槽位即时重渲染
    updated = annotations.update_visual_evidence(
        saved_tpl,
        version=saved_tpl.version,
        revision=saved_tpl.revision,
        visual=evidence_schema.VisualEvidence(
            surface_cover="sparse_vegetation",
            tone_contrast="moderate_contrast",
            plan_shape="tongue_or_fan",
            boundary_clarity="partially_blurred",
            micro_features=[],
            confusion_risk="bare_slope_or_riverbed",
            optical_visibility="weak_or_subtle_signature",
            visual_summary="目标区可见稀疏植被与浅褐色裸露相间分布，整体呈舌状展布，与周边林地对比度适中。",
        ),
    )
    assert updated.manual_text is True
    assert "舌状或扇状展布" in updated.review.answers["T5"]
    assert "对比度适中" in updated.review.answers["T5"]
    # 再次批跑时人工保护样本仅给建议不覆盖
    copy = db.get(human.id)
    assert copy.review.answers == answers and copy.assessment["proposal"]
    assessment.adopt(copy, copy.version)
    assert db.get(copy.id).review.answers != answers
    fresh = db.get(template.id)
    db.edit(fresh, Edit(action="clear", revision=fresh.revision))
    assert db.page(1, 10, drafting="stale")["total"] == 1


def test_cache_key_anti_stale_and_json_object_degradation(monkeypatch):
    key1 = model_requests.build_cache_key(
        profile_name="bailian_qwen4_max",
        model_id="qwen4-max",
        prompt_hash="p1",
        schema_version="v5.0",
        max_image_edge=512,
        temperature=0.0,
        extra_body={"enable_thinking": False},
        image_hashes=["img1"],
        simulated=False,
        context="ctx",
    )
    key2 = model_requests.build_cache_key(
        profile_name="bailian_qwen4_max",
        model_id="qwen4-max",
        prompt_hash="p2",
        schema_version="v5.0",
        max_image_edge=512,
        temperature=0.0,
        extra_body={"enable_thinking": False},
        image_hashes=["img1"],
        simulated=False,
        context="ctx",
    )
    key3 = model_requests.build_cache_key(
        profile_name="bailian_qwen4_max",
        model_id="qwen4-max",
        prompt_hash="p1",
        schema_version="v5.1",
        max_image_edge=512,
        temperature=0.0,
        extra_body={"enable_thinking": False},
        image_hashes=["img1"],
        simulated=False,
        context="ctx",
    )
    key4 = model_requests.build_cache_key(
        profile_name="bailian_qwen4_max",
        model_id="qwen4-max",
        prompt_hash="p1",
        schema_version="v5.0",
        max_image_edge=768,
        temperature=0.0,
        extra_body={"enable_thinking": False},
        image_hashes=["img1"],
        simulated=False,
        context="ctx",
    )
    assert len({key1, key2, key3, key4}) == 4

    monkeypatch.setenv("STUDIO_OFFLINE", "0")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "fixture")
    calls = []

    def fake_post(url, **kwargs):
        body = kwargs["json"]
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                400,
                text='{"error":"response_format json_object unsupported"}',
                request=httpx.Request("POST", url),
            )
        if len(calls) == 2:
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                text="rate limit",
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '说明文字如下：```json\n{"ok": true}\n```'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("time.sleep", lambda _: None)
    client = model_requests.OpenAICompatibleClient("bailian_qwen4_max")
    parsed, _, cached, usage = client.call_json(
        "test",
        [],
        prompt_hash="ph",
        schema_version="v5.0",
        simulated=False,
        maximum=5,
    )
    assert parsed == {"ok": True} and not cached and usage["total_tokens"] == 15
    assert "response_format" in calls[0] and "response_format" not in calls[1]
    assert len(calls) == 3


def test_insar_symmetric_contrast_noise_floor_and_local_reactivation():
    usable = np.ones((128, 128), dtype=bool)
    mask = np.zeros((128, 128), dtype=bool)
    mask[40:64, 40:64] = True

    # 1. 安静零 MAD 背景 + 微弱噪声（0.0008）不应因零 MAD 误报显著异常
    quiet = np.zeros((128, 128), dtype=np.float32)
    quiet[mask] = -0.0008
    res_quiet = raster_engine.compute_insar_contrast(
        quiet, usable, mask, mask, "uncalibrated_signed_float"
    )
    assert res_quiet["contrast_level"] == "no_significant_difference"
    assert res_quiet["relative_sign"] == "neutral"

    # 2. 正向显著形变与负向显著形变必须完全对称分级
    neg_field = np.zeros((128, 128), dtype=np.float32)
    neg_field[mask] = -0.025
    pos_field = np.zeros((128, 128), dtype=np.float32)
    pos_field[mask] = +0.025
    res_neg = raster_engine.compute_insar_contrast(
        neg_field, usable, mask, mask, "uncalibrated_signed_float"
    )
    res_pos = raster_engine.compute_insar_contrast(
        pos_field, usable, mask, mask, "uncalibrated_signed_float"
    )
    assert res_neg["contrast_level"] == "significant_anomaly"
    assert res_pos["contrast_level"] == "significant_anomaly"
    assert res_neg["relative_sign"] == "negative"
    assert res_pos["relative_sign"] == "positive"

    # 3. 局部复活（40% 面积强异常、60% 面积接近 0 -> 中位数为 0 但 p90 触发显著异常）
    local_react = np.zeros((128, 128), dtype=np.float32)
    local_react[40:50, 40:64] = +0.022  # ~41% of 24x24 mask
    res_local = raster_engine.compute_insar_contrast(
        local_react, usable, mask, mask, "uncalibrated_signed_float"
    )
    assert res_local["contrast_level"] == "significant_anomaly"
    assert res_local["anomaly_trigger"] == "local_high_percentile"
    assert res_local["relative_sign"] == "positive"

    # 4. 贴边大掩膜自动降级为 full_background
    edge_mask = np.zeros((128, 128), dtype=bool)
    edge_mask[0:80, 0:80] = True
    res_edge = raster_engine.compute_insar_contrast(
        pos_field, usable, edge_mask, edge_mask, "uncalibrated_signed_float"
    )
    assert res_edge["contrast_reference"] == "full_background"


def test_gate2_gate3_precision_regex_and_retry_self_correction(tmp_path, monkeypatch):
    # 1. 不误杀“对比度/清晰度/覆盖度”及高分图肉眼可见道路/河道
    ok_high, errs_high = quality_gates.validate_vlm_visual(
        {
            "surface_cover": "bare_soil_rock",
            "tone_contrast": "bright_exposed",
            "plan_shape": "elongated_strip",
            "boundary_clarity": "sharp",
            "micro_features": ["head_scarp"],
            "confusion_risk": "road_cut_or_quarry",
            "optical_visibility": "clear_landslide_signature",
            "visual_summary": "目标区裸土对比度与清晰度均较高，邻近山腰可见道路与沟谷，植被覆盖度低。",
        },
        "high_res",
    )
    assert ok_high is not None and not errs_high

    # 2. 精准拦截坡度/数字+度/定量距离与低清图“拉张裂缝”
    _, errs_deg = quality_gates.validate_vlm_visual(
        {
            "surface_cover": "bare_soil_rock",
            "tone_contrast": "bright_exposed",
            "plan_shape": "irregular_patch",
            "boundary_clarity": "sharp",
            "micro_features": [],
            "confusion_risk": "none_obvious",
            "optical_visibility": "clear_landslide_signature",
            "visual_summary": "目标区呈30度陡坡裸露面，距道路 50 米，边缘可见浅色斑块。",
        },
        "high_res",
    )
    assert any("Gate3_vlm_physics_overreach" in e for e in errs_deg)

    _, errs_low = quality_gates.validate_vlm_visual(
        {
            "surface_cover": "bare_soil_rock",
            "tone_contrast": "bright_exposed",
            "plan_shape": "irregular_patch",
            "boundary_clarity": "partially_blurred",
            "micro_features": ["tension_crack"],
            "confusion_risk": "low_res_ambiguity",
            "optical_visibility": "clear_landslide_signature",
            "visual_summary": "目标区浅色裸露斑块后缘可见拉张裂缝，周边植被茂密。",
        },
        "mid_low_res",
    )
    assert any("Gate1_low_res_micro" in e for e in errs_low)
    assert any("Gate2_low_res_overreach" in e for e in errs_low)

    # 3. 端到端自动重试纠偏（第 1 次触发禁词，第 2 次修正后通过）
    sample = sample_pool(tmp_path, 2)[1]
    attempt = 0
    orig_sim = model_requests.simulate

    def flaky_sim(request):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            bad = {
                "surface_cover": "bare_soil_rock",
                "tone_contrast": "bright_exposed",
                "plan_shape": "irregular_patch",
                "boundary_clarity": "partially_blurred",
                "micro_features": [],
                "confusion_risk": "none_obvious",
                "optical_visibility": "clear_landslide_signature",
                "visual_summary": "左图红框内可见拉张裂缝与明显形变，边界清晰。",
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(bad, ensure_ascii=False)}}]},
            )
        return orig_sim(request)

    monkeypatch.setattr(model_requests, "simulate", flaky_sim)
    result = assessment.single(sample, "bailian_qwen4_max", True)
    assert attempt == 2
    assert result["gate_report"]["passed"] is True
    assert result["gate_report"]["attempts"] == 2
    assert "左图" not in result["answers"]["T5"]
    assert "拉张裂缝" not in result["answers"]["T5"]


def test_modality_dropout_zero_cost_rerender_and_cross_domain_filter(synthetic, tmp_path):
    from backend.core.quality_triage import Decision

    db.save(synthetic, "import", {})
    db.decide_many(
        Decision(
            ids=[synthetic.id],
            status="active",
            reason="全幅合成测试",
            reviewer="fixture",
        )
    )
    synthetic = db.get(synthetic.id)
    annotations.refresh(synthetic, "bailian_qwen4_max", True)
    saved = db.get(synthetic.id)
    out = exporter.export_package([saved], "benchmark_v1", enable_modality_dropout=True)
    with zipfile.ZipFile(WORK / "exports" / (out["id"] + ".zip")) as z:
        rows = [json.loads(line) for line in z.read("benchmark.jsonl").splitlines()]
        sft_rows = [
            json.loads(line) for line in z.read("sft_training_views.jsonl").splitlines()
        ]
    assert len(rows) == 3 and len(sft_rows) == 3
    by_mods = {tuple(r["available_modalities"]): r for r in rows}
    rgb_row = by_mods[("RGB",)]
    dem_row = by_mods[("RGB", "DEM")]
    full_row = by_mods[("RGB", "DEM", "InSAR")]
    # 反事实遮挡视图保留了纯光学视觉描述且按模态精确重写物理与拒答
    assert "不规则裸露斑块" in rgb_row["report_3layer"] or "裸露" in rgb_row["report_3layer"]
    assert "缺少 DEM" in rgb_row["report_3layer"] and "InSAR" in rgb_row["report_3layer"]
    assert "平均坡度" in dem_row["report_3layer"] and "InSAR" in dem_row["report_3layer"]
    assert "不输出绝对年速率" in full_row["report_3layer"]
    assert all(r["group_id"] == saved.id for r in rows)
    assert rgb_row["view_type"] == "counterfactual_dropout"
    assert full_row["view_type"] == "full"
    assert rgb_row["tasks"]["T3"]["applicable"] is False and rgb_row["tasks"]["T3"]["text"] == ""
    # 跨域来源一键过滤
    l4s_copy = saved.model_copy(deep=True, update={"source": "landslide4sense"})
    assert osm_gis_engine.infer_policy_role(l4s_copy) == "cross_domain_eval_only"
    with pytest.raises(ValueError, match="没有可导出"):
        exporter.export_package([l4s_copy], "preview", exclude_cross_domain=True)


def test_cloud_requires_consent_and_preflight_no_upload(tmp_path, monkeypatch):
    s = sample_pool(tmp_path, 2)[1]
    client = TestClient(app)
    url = f"/api/samples/{s.id}/refresh?provider=bailian_qwen4_max"
    assert client.post(url).status_code == 422
    with pytest.raises(ValueError, match="确认上传"):
        batch.Recipe(scope_mode="all_active", provider="bailian_qwen4_max")
    monkeypatch.setattr(
        model_requests.httpx, "post", lambda *a, **k: pytest.fail("预检不能发送")
    )
    plan = json.dumps({"scope_mode": "all_active", "provider": "bailian_qwen4_max"})
    preview = batch.parse(plan, preview=True)
    assert batch.preview_assessment(preview)["targets"] == 3
    assert provider_profiles.default_profile_name() == "bailian_qwen4_max"
