import base64
import json
import os
import re
import threading
import time

import httpx

from backend.core.som_renderer import panel
from backend.schemas import AtomicFacts, SampleRecord
from backend.settings import WORK, digest, write_json

LOCK = threading.Lock()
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
            r"(坡度|坡角|高差|海拔|slope).{0,10}\d|\d+(\.\d+)?[°度]", normalized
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


def questions(modalities: list[str], physical: dict) -> list[dict]:
    missing = []
    for layer, question in (
        ("InSAR", "能否判定滑坡形变活动性和年速率？"),
        ("DEM", "滑坡体精确坡度是多少？"),
    ):
        if layer not in modalities:
            missing.append(
                {
                    "question": question,
                    "answer": f"缺少 {layer} 观测，无法可靠回答。",
                    "abstention_type": "modality_overreach",
                }
            )
        elif not physical.get(layer, {}).get("count"):
            missing.append(
                {
                    "question": question,
                    "answer": f"{layer} 缺少有效观测，无法判定。",
                    "abstention_type": "quality_occlusion",
                }
            )
    return missing


def template(f: AtomicFacts) -> dict[str, str]:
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
    return {
        "T1": judgement,
        "T2": f"当前标注 {len(f.instances)} 个连通区域，共 {f.mask_pixels} 个有效像素。",
        "T3": "分割距道路 100 米以内的已标注滑坡。"
        if road
        else "缺少道路关系证据，暂不生成道路条件。",
        "T4": "，".join(detail + [exposure]) + "。" + refusal,
        "T5": f"形态特征｜见编号轮廓，待核验。\n物理证据｜{'，'.join(detail) or '不足'}。\n周边环境｜{exposure}。\n调查建议｜复核边界与现场记录。\n证据位置｜{f.sample_id} 第 {f.revision} 版，规范条款待人工核对。",
    }


def draft(sample: SampleRecord, f: AtomicFacts, provider: str) -> dict:
    image = panel(sample)
    if provider == "local":
        return {
            "answers": template(f),
            "provider": "local",
            "cached": False,
            "notice": "本地事实模板，未经模型生成或人工审核",
        }
    instructions = (
        "按实际输入，以中文返回只包含 T1、T2、T3、T4、T5 五个字符串的 JSON。分别判断存在性和拒答、描述编号掩码形态、给出条件指代、客观事实问答、编写形态特征/物理证据/周边环境/调查建议/规范条款和证据位置报告。不得虚构规范条款。无观测须说明缺失的模态，遮挡另行标注。不得推断缺失地形、形变、年速率或未观测设施。仅使用以下事实："
        + f.model_dump_json()
    )
    encoded = base64.b64encode(image).decode()
    headers = {}
    if provider == "gemini":
        token = os.getenv("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL")
        if not token or not model:
            raise ValueError("请配置 GEMINI_API_KEY 和 GEMINI_MODEL")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = token
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": instructions},
                        {"inline_data": {"mime_type": "image/png", "data": encoded}},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
    elif provider == "openai":
        model = os.getenv("OPENAI_MODEL")
        url = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
        if not url or not model:
            raise ValueError("请配置 OPENAI_BASE_URL 和 OPENAI_MODEL")
        url += "/chat/completions"
        if os.getenv("OPENAI_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        body = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instructions},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + encoded},
                        },
                    ],
                }
            ],
        }
    elif provider == "xiaomi":
        url = os.getenv("XIAOMI_LENS_URL")
        if not url:
            raise ValueError("请配置本地 HTTP 地址 XIAOMI_LENS_URL")
        body = {"prompt": instructions, "image_base64": encoded}
    else:
        raise ValueError("未知服务")
    key = digest(url + json.dumps(body, sort_keys=True))
    path = WORK / "cache" / f"draft-{key}.json"
    with LOCK:
        cached = path.exists()
        if cached:
            response = json.loads(path.read_text())
        else:
            for attempt in range(3):
                try:
                    reply = httpx.post(url, headers=headers, json=body, timeout=50)
                    reply.raise_for_status()
                    response = reply.json()
                    break
                except (httpx.HTTPError, ValueError) as exc:
                    if attempt == 2 or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code < 500
                        and exc.response.status_code != 429
                    ):
                        raise ValueError(
                            "模型请求失败，草案未更新，可改用本地事实模板"
                        ) from None
                    time.sleep(2**attempt)
            write_json(path, response)
            with (WORK / "cache" / "responses.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        {
                            "sample": sample.id,
                            "key": key,
                            "provider": provider,
                            "response": response,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    try:
        if provider == "gemini":
            answers = response["candidates"][0]["content"]["parts"][0]["text"]
        elif provider == "openai":
            answers = response["choices"][0]["message"]["content"]
        else:
            answers = response.get("answers", response.get("text", response))
        if isinstance(answers, str):
            fence = chr(96) * 3
            answers = json.loads(
                answers.strip()
                .removeprefix(fence + "json")
                .removeprefix(fence)
                .removesuffix(fence)
                .strip()
            )
        if not all(
            isinstance(answers.get(k), str) and answers[k].strip() for k in TASKS
        ):
            raise KeyError
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        raise ValueError("响应缺少 T1～T5 文本，已保留原始记录") from None
    answers = {k: answers[k] for k in TASKS}
    validate_answers(answers, sample.available_modalities, f.physical)
    return {"provider": provider, "cached": cached, "answers": answers, "key": key}
