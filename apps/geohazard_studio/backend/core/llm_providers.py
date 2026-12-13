import base64
import json
import os
import re

from backend.core import prompt_templates as prompts
from backend.core import rag_workshop as rag
from backend.core.hazard_taxonomy import require
from backend.core.model_requests import request_json
from backend.core.raster_engine import optical, png
from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, SampleRecord
from backend.settings import WORK, write_json

TASKS = ["T1", "T2", "T3", "T4", "T5"]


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
    if name in ("deepseek-chat", "deepseek-reasoner"):
        return (
            "deepseek-flash",
            "enabled" if name == "deepseek-reasoner" else "disabled",
        )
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
    headers = {}
    if kind == "xiaomi":
        url = os.getenv("XIAOMI_LENS_URL", "")
        body = {"prompt": prompt, "image_base64": image}
        if extra_images:
            body["additional_images"] = list(extra_images)
    elif kind == "gemini":
        name = os.getenv("GEMINI_MODEL", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
        headers["x-goog-api-key"] = os.getenv("GEMINI_API_KEY", "")
        if not simulated and (not name or not headers["x-goog-api-key"]):
            raise ValueError("请配置 Gemini 模型及密钥")
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": image}},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
    else:
        prefix = {
            "qwen": "QWEN",
            "openai": "OPENAI",
            "deepseek": "DEEPSEEK",
            "deepseek_vision": "DEEPSEEK",
        }[kind]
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
        if kind == "deepseek":
            name, thinking = deepseek_model()
            if not simulated and not token:
                raise ValueError("请配置 DEEPSEEK_API_KEY")
            body = {
                "model": name,
                "thinking": {"type": thinking},
                "messages": [{"role": "user", "content": prompt}],
            }
        else:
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
        if kind == "gemini":
            content = response["candidates"][0]["content"]["parts"][0]["text"]
        elif kind == "xiaomi":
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
    elif provider.startswith("qwen"):
        result["vision"] = os.getenv("QWEN_MODEL") or "Qwen3.5-4B"
    elif provider.startswith("xiaomi"):
        result["vision"] = os.getenv("XIAOMI_MODEL") or "Xiaomi-Lens-0"
    elif provider in ("openai", "gemini"):
        result["vision"] = os.getenv(provider.upper() + "_MODEL") or "unknown"
    if provider.endswith("deepseek"):
        result["synthesis"], result["thinking"] = deepseek_model()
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
    templates = prompts.library()
    components = {}
    texts = []
    context = sample.mask_revision_hash
    mode = "cloud" if provider in ("gemini", "openai", "deepseek_vision") else "local"
    vision_cached = True
    kind = provider
    if provider in ("qwen_deepseek", "xiaomi_deepseek"):
        mode = "hybrid"
        kind = "deepseek"
        prompt, components = prompts.compose(
            sample.hazard_type, "local_visual_obs", info, True, templates
        )
        texts.append(prompt)
        observation, vision_key, vision_cached = call_model(
            provider.split("_")[0], prompt, image, simulated, job, maximum, context
        )
        notes = observation.get("observations")
        ids = observation.get("instance_ids")
        if (
            set(observation) != {"observations", "instance_ids"}
            or not isinstance(notes, list)
            or not notes
            or len(notes) > 100
            or not all(
                isinstance(t, str)
                and len(t) <= 500
                and not re.search(
                    r"base64|https?:|[/\\]|[a-zA-Z0-9+]{80}", t, re.IGNORECASE
                )
                for t in notes
            )
            or not isinstance(ids, list)
            or not all(type(i) is int and i in info["ids"] for i in ids)
        ):
            raise ValueError("视觉观察格式异常或编号不符")
        info["visual"] = {"observations": notes, "instance_ids": ids}
        write_json(WORK / "cache" / f"observations-{vision_key}.json", info["visual"])
        image = ""
    phase = {
        "hybrid": "deepseek_synthesis",
        "cloud": "cloud_vlm_direct",
        "local": "local_visual_obs",
    }[mode]
    prompt, more = prompts.compose(sample.hazard_type, phase, info, templates=templates)
    texts.append(prompt)
    components.update(more)
    if kind == "deepseek_vision":
        prompt = "第一张为原始光学图，第二张为编号及可用辅助图层。" + prompt
        texts[-1] = prompt
        result, key, cached = call_model(
            kind,
            prompt,
            optical_image(sample),
            simulated,
            job,
            maximum,
            context,
            (image,),
        )
    else:
        result, key, cached = call_model(
            kind, prompt, image, simulated, job, maximum, context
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
        **prompts.provenance(components, texts),
        "answers": answers,
        "cached": cached and vision_cached,
        "provider": provider,
        "key": key,
        "mode": mode,
        "simulated": simulated,
        "rules": {r["rule_id"]: rag.rule_digest(r) for r in selected},
    }
