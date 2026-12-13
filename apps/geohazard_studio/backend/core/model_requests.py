"""所有付费请求先持久化占额。发送结果未知时禁止自动重发。"""

import base64
import io
import json
import os
import time
from datetime import UTC, datetime
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image

from backend import db
from backend.core import local_runtime
from backend.core.raster_engine import optical, png
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, offline, profile, write_json


class BudgetStop(RuntimeError):
    pass


def reserve(key: str, job: str, maximum: int) -> None:
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("select 1 from calls where key=?", (key,)).fetchone():
            raise BudgetStop("已有请求发送记录但结果未知，请核对账单，未重发")
        if job:
            if not con.execute(
                "update batch_jobs set spent=spent+1 where id=? and spent<? and state='running'",
                (job, maximum),
            ).rowcount:
                raise BudgetStop("付费预算用尽或任务已暂停")
        elif (
            con.execute("select count(*) from calls where job=''").fetchone()[0]
            >= maximum
        ):
            raise BudgetStop("工作台付费调用额度已用尽")
        con.execute(
            "insert into calls values(?,?,?,?)",
            (key, job, "pending", datetime.now(UTC).isoformat()),
        )


def simulate(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    kind = request.url.path.strip("/")
    if kind == "segment":
        with Image.open(io.BytesIO(base64.b64decode(body["image_base64"]))) as im:
            width, height = im.size
            y, x = np.ogrid[:height, :width]
            left, top, right, bottom = body.get("box") or (
                width * 0.28,
                height * 0.22,
                width * 0.72,
                height * 0.78,
            )
            pixels = ((x - (left + right) / 2) / max(1, (right - left) / 2)) ** 2 + (
                (y - (top + bottom) / 2) / max(1, (bottom - top) / 2)
            ) ** 2 <= 1
            for u, v, flag in body.get("points", []):
                pixels[
                    (x - u) ** 2 + (y - v) ** 2 < (min(width, height) * 0.08) ** 2
                ] = bool(flag)
        data = {
            "mask": base64.b64encode(png(pixels.astype(np.uint8) * 255)).decode(),
            "score": 0.8,
        }
    else:
        if kind == "gemini":
            prompt = body["contents"][0]["parts"][0]["text"]
        elif kind == "xiaomi":
            prompt = body["prompt"]
        else:
            content = body["messages"][0]["content"]
            prompt = content if isinstance(content, str) else content[0]["text"]
        if kind == "deepseek" and ("image" in json.dumps(body) or "base64" in prompt):
            raise ValueError("文字服务收到图像字段")
        if prompt.startswith("转录这张表格"):
            answer = {
                "markdown_table": "| 地物 | 特征 |\n| --- | --- |\n| 坡脚 | 碎屑 |"
            }
        elif prompt.startswith("独立判读"):
            answer = {
                "判断": "疑似",
                "形态": "色调较浅，边界需要核对",
                "疑点": "纹理不清",
            }
        elif prompt.startswith("联合研判"):
            answer = {
                "判断": "疑似",
                "形态": "浅色不规则斑块",
                "建议": "复查植被破坏情况",
                "分歧": "",
            }
        elif prompt.startswith("仅观察"):
            facts = json.loads(prompt.split("\n输入资料：")[-1])
            answer = {
                "observations": ["离线模拟观察，须目视核对"],
                "instance_ids": facts["ids"],
            }
        else:
            facts = json.loads(prompt.split("\n输入资料：")[-1])
            answer = {
                "T1": "离线模拟，存在性待核验。",
                "T2": f"{facts.get('hazard_name', '滑坡')}编号 {facts['ids']}，共 {facts['mask_pixels']} 个有效像素。",
                "T3": "据已核实的条件选择实例，证据不足时拒答。",
                "T4": "观测事实需对照原图复核。" + " ".join(facts["refusals"]),
                "T5": "形态特征待核对，物理和周边信息仅以已有证据为准。调查建议为人工复核。规范条款待核实。",
            }
        text = json.dumps(answer, ensure_ascii=False)
        data = (
            {"choices": [{"message": {"content": text}}]}
            if kind not in ("xiaomi", "gemini")
            else (
                {"answers": answer}
                if kind == "xiaomi"
                else {"candidates": [{"content": {"parts": [{"text": text}]}}]}
            )
        )
    return httpx.Response(200, json=data)


def validate_payload(payload: dict, simulated: bool) -> dict:
    if not isinstance(payload, dict) or "invalid_response" in payload:
        raise ValueError("模型响应格式不正确，已保留原始记录")
    if not simulated and payload.get("studio_mock"):
        raise ValueError("目标服务为模拟服务，请在独立测试区开启模拟")
    return payload


def request_json(
    kind: str,
    url: str,
    body: dict,
    headers: dict,
    simulated: bool,
    job: str = "",
    maximum: int = 0,
    context: str = "",
) -> tuple[dict, str, bool]:
    paid = kind in ("deepseek_vision", "deepseek", "gemini", "openai")
    if simulated:
        if not profile:
            raise ValueError("请在独立测试工作区使用模拟接口")
        url = f"http://simulation.invalid/{kind}"
    elif (
        not url
        or urlparse(url).scheme not in ("http", "https")
        or not urlparse(url).hostname
    ):
        raise ValueError("请设置服务地址")
    elif not paid and urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("本地模型仅可连接本机地址")
    if kind == "deepseek_vision" and not simulated:
        if offline():
            raise ValueError("离线模式，不能上传影像")
        if url != "https://api.deepseek.com/chat/completions":
            raise ValueError("图像仅允许发送至 DeepSeek 官方地址")
        if len(json.dumps(body).encode()) > 48 * 1024**2:
            raise ValueError("DeepSeek 图片请求超过 48 MiB")
    if kind in ("qwen", "xiaomi") and not simulated:
        context += local_runtime.identity(kind)
    key = digest(json.dumps([kind, url, simulated, body, context], sort_keys=True))
    target = WORK / "cache" / f"response-{key}.json"
    if target.exists():
        return validate_payload(json.loads(target.read_text()), simulated), key, True
    if simulated:
        with httpx.Client(transport=httpx.MockTransport(simulate)) as client:
            response = client.post(url, json=body)
    else:
        if kind in ("qwen", "xiaomi"):
            local_runtime.ensure(kind)
        if paid:
            if offline():
                raise ValueError("离线模式，禁止付费服务")
            reserve(key, job, maximum)
        for attempt in range(3):
            try:
                response = httpx.post(
                    url, headers=headers, json=body, timeout=120, trust_env=False
                )
                response.raise_for_status()
                break
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                if attempt == 2:
                    if not paid and kind in ("qwen", "xiaomi"):
                        raise local_runtime.ServiceUnavailable(
                            "本机模型服务连接失败，请检查配置后继续"
                        ) from error
                    raise ValueError("连接模型服务失败") from error
                time.sleep(2**attempt)
            except httpx.HTTPError as error:
                raise ValueError("模型请求失败，请检查服务或核对调用记录") from error
    try:
        payload = response.json()
    except ValueError as exc:
        write_json(target, {"invalid_response": response.text[:100000]})
        raise ValueError("响应并非 JSON，已保存供核对") from exc
    if not simulated and isinstance(payload, dict) and payload.get("studio_mock"):
        raise ValueError("目标服务为模拟服务，请在独立测试区开启模拟")
    write_json(target, payload)
    if paid and not simulated:
        with db.connect() as con:
            con.execute("update calls set state='done' where key=?", (key,))
    return validate_payload(payload, simulated), key, False


def segment(
    s: SampleRecord,
    simulated: bool,
    points: list | None = None,
    box: list | None = None,
) -> dict:
    body = {
        "image_base64": base64.b64encode(png(optical(s))).decode(),
        "points": points or [],
        "box": box,
    }
    result, _, _ = request_json(
        "segment", os.getenv("XIAOMI_SEGMENT_URL", ""), body, {}, simulated
    )
    if not isinstance(result.get("mask"), str):
        raise TypeError("分割服务缺少 mask")
    return result
