import base64
import json
import os
import re
from typing import get_args

from backend.core import prompt_templates as prompts
from backend.core import rag_workshop as rag
from backend.core.hazard_taxonomy import require
from backend.core.model_requests import request_json
from backend.core.raster_engine import optical, png
from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, DraftProvider, SampleRecord, VisionProvider

TASKS = ["T1", "T2", "T3", "T4", "T5"]


def require_provider(provider):
    if provider not in get_args(DraftProvider):
        raise ValueError(
            "所选模型已停用或不支持，请改用本地模型或手动选择 DeepSeek 看图"
        )


def validate_answers(
    answers: dict[str, str], modalities: list[str], physical: dict
) -> None:
    for text in answers.values():
        normalized = re.sub(r"\s+", "", text.lower())
        if re.search(
            r"[-+]?\d+(?:\.\d+)?(?:mm|毫米|米|m)(?:/|每)(?:年|yr|a|year)|(?:年速率|形变速率|沉降速率).{0,6}\d",
            normalized,
        ):
            raise ValueError("报告禁止写入未经审核的年形变速率")
        if (
            "DEM" not in modalities
            or not physical.get("DEM", {}).get("slope_deg", {}).get("count")
        ) and re.search(
            r"(坡度|坡角|高差|海拔|(?<![a-z_])slope).{0,10}\d|\d+(\.\d+)?[°度]",
            normalized,
        ):
            raise ValueError("缺少可靠地形证据，不能给出精确坡度或高差")
        lacks_motion = "InSAR" not in modalities or not physical.get("InSAR", {}).get(
            "count"
        )
        if lacks_motion and re.search(
            r"(存在|显示|发现|可见|显著|明显|持续|活跃|无|未见|未发现).{0,4}(形变|沉降|抬升|位移)|(形变|沉降|抬升|位移|insar).{0,6}(明显|活跃|显著|稳定|异常|加速|[0-9])",
            normalized,
        ):
            raise ValueError("缺少有效 InSAR，不能判断形变活动性")


def questions(
    modalities: list[str], physical: dict, hazard_name: str = "滑坡"
) -> list[dict]:
    missing = []
    for layer, question in (
        ("InSAR", "能否判定滑坡形变活动性和年速率？"),
        ("DEM", "滑坡体精确坡度是多少？"),
    ):
        if layer not in modalities:
            missing.append(
                {
                    "question": question.replace("滑坡", hazard_name),
                    "answer": f"缺少 {layer} 观测，无法可靠回答。",
                    "abstention_type": "modality_overreach",
                }
            )
        elif not physical.get(layer, {}).get("count"):
            missing.append(
                {
                    "question": question.replace("滑坡", hazard_name),
                    "answer": f"{layer} 缺少有效观测，无法判定。",
                    "abstention_type": "quality_occlusion",
                }
            )
    return missing


def template(f: AtomicFacts, hazard_name: str = "滑坡") -> dict[str, str]:
    physical = f.physical
    detail = []
    if physical.get("DEM", {}).get("slope_deg", {}).get("count"):
        detail.append(f"掩码内平均坡度 {physical['DEM']['slope_deg']['mean']:.2f}°")
    if physical.get("InSAR", {}).get("count"):
        detail.append("形变图有有效观测，活动性待核验")
    refusal = " ".join(
        row["answer"] for row in questions(f.available_modalities, physical)
    )
    if physical.get("InSAR", {}).get("count") and not physical["InSAR"].get("unit"):
        refusal += " 形变单位未标定，无法给出年速率。"
    road = f.geo.get("relationships", {}).get("road")
    exposure = f"距最近道路 {road['distance_m']:.1f} 米" if road else "道路距离未核实"
    judgement = (
        "有标注区域，请核实是否为滑坡。"
        if f.mask_pixels
        else "未标出滑坡，需核对混淆地物。"
    )
    if f.quality_flags:
        judgement = "光学影像缺少可辨信息，无法可靠判别。"
    answers = {
        "T1": judgement,
        "T2": f"当前标注 {len(f.instances)} 个连通区域，共 {f.mask_pixels} 个有效像素。",
        "T3": "分割距道路 100 米以内的已标注滑坡。"
        if road
        else "缺少道路关系证据，暂不生成道路条件。",
        "T4": "，".join(detail + [exposure]) + "。" + refusal,
        "T5": f"形态特征｜见编号轮廓，待核验。\n物理证据｜{'，'.join(detail) or '不足'}。\n周边环境｜{exposure}。\n调查建议｜复核边界与现场记录。\n证据位置｜{f.sample_id} 第 {f.revision} 版，规范条款待人工核对。",
    }
    return {k: v.replace("滑坡", hazard_name) for k, v in answers.items()}


def check_grounding(answers: dict[str, str], f: AtomicFacts) -> None:
    validate_answers(answers, f.available_modalities, f.physical)
    for text in answers.values():
        for layer, word in (
            ("road", "道路|公路"),
            ("water", "水系|河流"),
            ("building", "建筑|房屋"),
            ("facility", "设施"),
        ):
            if layer not in f.geo.get("relationships", {}) and re.search(
                rf"(?:距|附近|存在|周边有|未见|没有).{{0,5}}(?:{word})|(?:{word}).{{0,6}}(?:\d+\s*米|受威胁|相交)",
                text,
            ):
                raise ValueError("缺少地图证据，禁止编造设施及距离")
        if f.geo.get("status") == "geo_context_unavailable" and re.search(
            r"(经度|纬度|东经|北纬|经纬度).{0,8}\d", text
        ):
            raise ValueError("缺少地理坐标")
        for number in re.findall(r"(?:编号|实例|#)\s*#?(\d+)", text):
            if int(number) not in {o["id"] for o in f.instances}:
                raise ValueError("文字引用了不存在的灾害实例")


def deepseek_model() -> tuple[str, str]:
    name = os.getenv("DEEPSEEK_MODEL") or "deepseek-flash"
    return name, os.getenv("DEEPSEEK_THINKING") or "disabled"


def call_model(
    kind: str,
    prompt: str,
    image: str,
    simulated: bool,
    job: str,
    maximum: int,
    context: str,
    extra_images: tuple[str, ...] = (),
) -> tuple[dict, str, bool]:
    if kind not in get_args(VisionProvider):
        raise ValueError("该模型接口已停用或不支持")
    headers = {}
    if kind == "xiaomi":
        url = os.getenv("XIAOMI_LENS_URL", "")
        body = {"prompt": prompt, "image_base64": image}
        if extra_images:
            body["additional_images"] = list(extra_images)
    else:
        prefix = "QWEN" if kind == "qwen" else "DEEPSEEK"
        url = (
            os.getenv(prefix + "_BASE_URL")
            or ("https://api.deepseek.com" if prefix == "DEEPSEEK" else "")
        ).rstrip("/") + "/chat/completions"
        name = os.getenv(prefix + "_MODEL") or ("Qwen3.5-4B" if kind == "qwen" else "")
        token = os.getenv(prefix + "_API_KEY")
        if token:
            headers["Authorization"] = "Bearer " + token
        if kind == "deepseek_vision":
            name, thinking = deepseek_model()
            if not simulated and (not token or name != "deepseek-flash"):
                raise ValueError("请配置支持看图的 deepseek-flash 和密钥")
        if not name and not simulated:
            raise ValueError("请设置模型名称")
        body = {
            "model": name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *[
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64," + v},
                            }
                            for v in (image, *extra_images)
                            if v
                        ],
                    ],
                }
            ],
        }
        if kind == "deepseek_vision":
            body.update(
                thinking={"type": thinking}, response_format={"type": "json_object"}
            )
    response, key, cached = request_json(
        kind, url, body, headers, simulated, job, maximum, context
    )
    try:
        if kind == "xiaomi":
            content = response.get("answers", response.get("text", response))
        else:
            content = response["choices"][0]["message"]["content"]
        if isinstance(content, str):
            fence = chr(96) * 3
            content = json.loads(
                content.strip()
                .removeprefix(fence + "json")
                .removeprefix(fence)
                .removesuffix(fence)
                .strip()
            )
        if not isinstance(content, dict):
            raise TypeError
        return content, key, cached
    except (IndexError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{kind} 响应无法解析，已保留原始记录") from exc


def model_recipe(provider: str) -> dict:
    result = {"provider": provider}
    if provider == "dual_local":
        result.update(vision=["Xiaomi-Lens-0", "Qwen3.5-4B"], synthesis="Qwen3.5-4B")
    elif provider == "deepseek_vision":
        result["vision"], result["thinking"] = deepseek_model()
    elif provider == "qwen":
        result["vision"] = os.getenv("QWEN_MODEL") or "Qwen3.5-4B"
    elif provider == "xiaomi":
        result["vision"] = os.getenv("XIAOMI_MODEL") or "Xiaomi-Lens-0"
    return result


def optical_image(sample):
    return base64.b64encode(png(optical(sample))).decode()


def evidence(sample, f, rule_ids=None):
    name = require(sample.hazard_type)["name"]
    selected = [
        r
        for r in rag.load("rules")
        if r.get("route_reviewed")
        and (not r.get("hazard_types") or sample.hazard_type in r["hazard_types"])
        and set(r["required_modalities"]) <= set(f.available_modalities)
        and (rule_ids is None or r["rule_id"] in rule_ids)
    ]
    selected = sorted(selected, key=lambda r: r["rule_id"])[:12]
    if rule_ids and set(rule_ids) - {r["rule_id"] for r in selected}:
        raise ValueError("所选规则尚未核验、超出 12 条或与实际观测不匹配")
    info = {
        "ids": [o["id"] for o in f.instances],
        "mask_pixels": f.mask_pixels,
        "modalities": f.available_modalities,
        "physical": f.physical,
        "geo": f.geo.get("relationships", {}),
        "refusals": [
            row["answer"] for row in questions(f.available_modalities, f.physical)
        ],
        "rules": [
            rag.usable_rule(r, sample.hazard_type, f.available_modalities)
            for r in selected
        ],
    }
    info["hazard_name"] = name
    return info, selected


def draft(
    sample: SampleRecord,
    f: AtomicFacts,
    provider: str,
    simulated: bool = False,
    job: str = "",
    maximum: int | None = None,
    rule_ids: list[str] | None = None,
) -> dict:
    require_provider(provider)
    name = require(sample.hazard_type)["name"]
    if provider == "local" or sample.triage_status in {
        "valid_negative",
        "abstain_quality",
    }:
        answers = template(f, name)
        if sample.triage_status == "valid_negative":
            answers.update(T1=f"经人工分流，未发现{name}目标。", T3="无正例分割目标。")
        if sample.triage_status == "abstain_quality":
            answers = {k: "图像质量不足，无法可靠判断。" for k in TASKS}
        return {
            **prompts.provenance(
                {"facts": 1}, [sample.unit_id, f.model_dump_json(), json.dumps(answers)]
            ),
            "answers": answers,
            "provider": "local",
            "mode": "template",
            "cached": False,
            "notice": "本地事实模板，未经模型生成或人工审核",
        }
    if maximum is None:
        maximum = int(os.getenv("STUDIO_INTERACTIVE_LIMIT") or 0)
    image = base64.b64encode(panel(sample)).decode()
    info, selected = evidence(sample, f, rule_ids)
    cloud = provider == "deepseek_vision"
    phase = "cloud_vlm_direct" if cloud else "local_visual_obs"
    prompt, components = prompts.compose(sample.hazard_type, phase, info)
    image_args = ()
    if cloud:
        prompt = "第一张为原始光学图，第二张为编号及可用辅助图层。" + prompt
        image_args = (image,)
        image = optical_image(sample)
    result, key, cached = call_model(
        provider,
        prompt,
        image,
        simulated,
        job,
        maximum,
        sample.mask_revision_hash,
        image_args,
    )
    if set(result) != set(TASKS) or not all(
        isinstance(result.get(k), str) and result[k].strip() for k in TASKS
    ):
        raise ValueError("响应缺少 T1～T5 文本，已保留原始记录")
    answers = {k: result[k] for k in TASKS}
    for refusal in info["refusals"]:
        if refusal not in answers["T4"]:
            answers["T4"] += " " + refusal
    check_grounding(answers, f)
    return {
        **prompts.provenance(components, [prompt]),
        "answers": answers,
        "cached": cached,
        "provider": provider,
        "key": key,
        "mode": "cloud" if cloud else "local",
        "simulated": simulated,
        "rules": {r["rule_id"]: rag.rule_digest(r) for r in selected},
    }
