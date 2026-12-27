"""统一 OpenAI-Compatible 视觉模型客户端：显式缓存防脏读、预算占额、限流与降级。"""

import base64
import io
import json
import logging
import random
import threading
import time
from collections import deque
from datetime import UTC, datetime

import httpx
import numpy as np
from PIL import Image

from backend import db
from backend.core import provider_profiles as profiles
from backend.core.raster_engine import optical, png
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, offline, profile, write_json

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class BudgetStop(RuntimeError):
    """付费预算用尽、任务已暂停或存在未确认请求时中断批跑。"""


class RateLimiter:
    """按配置名称隔离的滑动窗口 RPM 限流器。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.timestamps: dict[str, deque[float]] = {}

    def acquire(self, profile_name: str, rpm_limit: int) -> None:
        if rpm_limit <= 0:
            return
        else:
            pass
        while True:
            wait_seconds = 0.0
            with self.lock:
                now = time.monotonic()
                window = self.timestamps.setdefault(profile_name, deque())
                while window and now - window[0] >= 60.0:
                    window.popleft()
                if len(window) < rpm_limit:
                    window.append(now)
                    return
                else:
                    wait_seconds = max(0.05, 60.0 - (now - window[0]) + 0.02)
            time.sleep(wait_seconds)


rate_limiter = RateLimiter()


def reserve(key: str, job: str, maximum: int) -> None:
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("select 1 from calls where key=?", (key,)).fetchone():
            raise BudgetStop("已有请求发送记录但结果未知，请核对账单，未重发")
        else:
            pass
        if job:
            if not con.execute(
                "update batch_jobs set spent=spent+1 where id=? and spent<? and state='running'",
                (job, maximum),
            ).rowcount:
                raise BudgetStop("付费预算用尽或任务已暂停")
            else:
                pass
        elif (
            con.execute("select count(*) from calls where job=''").fetchone()[0]
            >= maximum
        ):
            raise BudgetStop("工作台付费调用额度已用尽")
        else:
            pass
        con.execute(
            "insert into calls values(?,?,?,?)",
            (key, job, "pending", datetime.now(UTC).isoformat()),
        )


def release_unbilled(key: str, job: str) -> None:
    """仅当服务明确在计费前拒收（连接失败或 429）时撤销本次未生效占额。"""
    with db.connect() as con:
        con.execute("BEGIN IMMEDIATE")
        removed = con.execute(
            "delete from calls where key=? and state='pending'", (key,)
        ).rowcount
        if removed and job:
            con.execute(
                "update batch_jobs set spent=max(0, spent-1) where id=?", (job,)
            )
        else:
            pass


def prepare_image_jpeg_base64(
    image_bytes: bytes, max_image_edge: int, jpeg_quality: int = 88
) -> tuple[str, str, tuple[int, int]]:
    """按最长边上限压缩为 JPEG；低清影像保持原始尺寸绝不放大。"""
    with Image.open(io.BytesIO(image_bytes)) as opened:
        rgb = opened.convert("RGB")
        if max(rgb.size) > max_image_edge:
            rgb.thumbnail((max_image_edge, max_image_edge), Image.Resampling.LANCZOS)
        else:
            pass
        final_size = rgb.size
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
        encoded_bytes = buffer.getvalue()
    return (
        base64.b64encode(encoded_bytes).decode("ascii"),
        digest(encoded_bytes),
        final_size,
    )


def build_chat_payload(
    profile_cfg: profiles.ProviderProfile,
    prompt: str,
    image_b64_list: list[str],
    *,
    use_json_object: bool | None = None,
) -> dict[str, object]:
    """纯函数构造 OpenAI Chat Completions 请求体，便于未来复用于离线 Batch JSONL。"""
    content_parts: list[dict[str, object]] = [{"type": "text", "text": prompt}]
    for encoded in image_b64_list:
        if encoded:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + encoded},
                }
            )
        else:
            pass
    payload: dict[str, object] = {
        "model": profile_cfg.model,
        "temperature": profile_cfg.temperature,
        "max_tokens": profile_cfg.max_tokens,
        "messages": [{"role": "user", "content": content_parts}],
    }
    enable_json = (
        profile_cfg.use_json_object if use_json_object is None else use_json_object
    )
    if enable_json:
        payload["response_format"] = {"type": "json_object"}
    else:
        pass
    for extra_key, extra_val in profile_cfg.extra_body.items():
        payload[extra_key] = extra_val
    return payload


def extract_json_object(raw_text: str) -> dict[str, object]:
    """从模型输出中稳健提取单个 JSON 对象（支持代码块与前后说明降级）。"""
    text = raw_text.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        lines = text.splitlines()
        if len(lines) >= 2:
            if lines[-1].strip() == fence:
                text = "\n".join(lines[1:-1]).strip()
            else:
                text = "\n".join(lines[1:]).strip()
        else:
            pass
    else:
        pass
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        else:
            pass
    except ValueError:
        pass
    start = text.find("{")
    if start == -1:
        raise ValueError("模型输出中未找到 JSON 对象")
    else:
        pass
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            else:
                pass
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                    else:
                        break
                else:
                    pass
            else:
                pass
    raise ValueError("模型响应 JSON 结构不完整")


def parse_chat_response(
    payload: dict[str, object],
) -> tuple[dict[str, object], dict[str, int]]:
    """纯函数解析 OpenAI 兼容响应，返回结构化字典与 Token 用量。"""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("模型响应缺少 choices 字段")
    else:
        pass
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("模型响应 choices[0] 格式无效")
    else:
        pass
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("模型响应缺少 message 字段")
    else:
        pass
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    else:
        pass
    if isinstance(content, dict):
        parsed = content
    elif isinstance(content, str):
        parsed = extract_json_object(content)
    else:
        raise ValueError("模型响应 content 无法解析")
    raw_usage = payload.get("usage")
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(raw_usage, dict):
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = raw_usage.get(field)
            if isinstance(val, int):
                usage[field] = val
            else:
                pass
        if usage["total_tokens"] == 0 and (
            usage["prompt_tokens"] or usage["completion_tokens"]
        ):
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        else:
            pass
    else:
        pass
    return parsed, usage


def build_cache_key(
    *,
    profile_name: str,
    model_id: str,
    prompt_hash: str,
    schema_version: str,
    max_image_edge: int,
    temperature: float,
    extra_body: dict[str, object],
    image_hashes: list[str],
    simulated: bool,
    context: str,
) -> str:
    """显式纳入配置、模型、提示词、Schema 版本与缩边上限，彻底杜绝旧缓存脏读。"""
    return digest(
        json.dumps(
            {
                "profile_name": profile_name,
                "model_id": model_id,
                "prompt_hash": prompt_hash,
                "schema_version": schema_version,
                "max_image_edge": max_image_edge,
                "temperature": temperature,
                "extra_body": extra_body,
                "image_hashes": image_hashes,
                "simulated": simulated,
                "context": context,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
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
        data: dict[str, object] = {
            "mask": base64.b64encode(png(pixels.astype(np.uint8) * 255)).decode(),
            "score": 0.8,
        }
        return httpx.Response(200, json=data)
    else:
        content = body["messages"][0]["content"]
        prompt = content if isinstance(content, str) else content[0]["text"]
        if prompt.startswith("转录这张表格"):
            answer: dict[str, object] = {
                "markdown_table": "| 地物 | 特征 |\n| --- | --- |\n| 坡脚 | 碎屑 |"
            }
        else:
            is_low_res = "mid_low_res" in prompt
            answer = {
                "surface_cover": "bare_soil_rock",
                "tone_contrast": "bright_exposed",
                "plan_shape": "elongated_strip",
                "boundary_clarity": "partially_blurred" if is_low_res else "sharp",
                "micro_features": [] if is_low_res else ["head_scarp", "lateral_flank"],
                "confusion_risk": "none_obvious",
                "optical_visibility": "clear_landslide_signature",
                "visual_summary": (
                    "轮廓内可见浅灰褐色不规则裸露斑块，与周边深绿色植被存在明显色调反差。"
                    if is_low_res
                    else "轮廓内可见条带状浅灰褐色新鲜裸露面，后缘弧形壁清晰且两侧与林地分界明确。"
                ),
            }
        text = json.dumps(answer, ensure_ascii=False)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {
                    "prompt_tokens": 320,
                    "completion_tokens": 110,
                    "total_tokens": 430,
                },
            },
        )


def validate_payload(payload: dict[str, object], simulated: bool) -> dict[str, object]:
    if not isinstance(payload, dict) or "invalid_response" in payload:
        raise ValueError("模型响应格式不正确，已保留原始记录")
    else:
        pass
    if not simulated and payload.get("studio_mock"):
        raise ValueError("目标服务为模拟服务，请在独立测试区开启模拟")
    else:
        pass
    return payload


def is_json_format_unsupported(response: httpx.Response) -> bool:
    if response.status_code not in (400, 422):
        return False
    else:
        lower = response.text.lower()
        return any(
            token in lower
            for token in ("response_format", "json_object", "unsupported", "not support")
        )


class OpenAICompatibleClient:
    """单一标准 OpenAI-Compatible 视觉与结构化 JSON 客户端。"""

    def __init__(self, profile_name: str) -> None:
        self.profile = profiles.get_profile(profile_name)

    def call_json(
        self,
        prompt: str,
        image_bytes_list: list[bytes],
        *,
        prompt_hash: str,
        schema_version: str,
        simulated: bool,
        job: str = "",
        maximum: int = 0,
        context: str = "",
    ) -> tuple[dict[str, object], str, bool, dict[str, int]]:
        encoded_images: list[str] = []
        image_hashes: list[str] = []
        for raw_bytes in image_bytes_list:
            b64_img, img_hash, _ = prepare_image_jpeg_base64(
                raw_bytes, self.profile.max_image_edge, self.profile.jpeg_quality
            )
            encoded_images.append(b64_img)
            image_hashes.append(img_hash)
        key = build_cache_key(
            profile_name=self.profile.name,
            model_id=self.profile.model,
            prompt_hash=prompt_hash,
            schema_version=schema_version,
            max_image_edge=self.profile.max_image_edge,
            temperature=self.profile.temperature,
            extra_body=self.profile.extra_body,
            image_hashes=image_hashes,
            simulated=simulated,
            context=context,
        )
        target = WORK / "cache" / f"response-{key}.json"
        if target.exists():
            cached_payload = validate_payload(
                json.loads(target.read_text(encoding="utf-8")), simulated
            )
            parsed, usage = parse_chat_response(cached_payload)
            return parsed, key, True, usage
        else:
            pass
        if simulated:
            if not profile:
                raise ValueError("请在独立测试工作区使用模拟接口")
            else:
                pass
            payload_body = build_chat_payload(self.profile, prompt, encoded_images)
            with httpx.Client(transport=httpx.MockTransport(simulate)) as client:
                response = client.post(
                    f"http://simulation.invalid/{self.profile.name}",
                    json=payload_body,
                )
        else:
            url = self.profile.chat_completions_url()
            if self.profile.is_paid and offline():
                raise ValueError("离线模式，禁止调用外部付费视觉模型")
            else:
                pass
            token = self.profile.api_key()
            if self.profile.is_paid and not token:
                raise ValueError(
                    f"缺少密钥环境变量 {self.profile.api_key_env}，请先在 .env 配置"
                )
            else:
                pass
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = "Bearer " + token
            else:
                pass
            if self.profile.is_paid:
                reserve(key, job, maximum)
            else:
                pass
            response = self._post_with_retry(
                url, headers, prompt, encoded_images, key, job
            )
        try:
            raw_payload = response.json()
        except ValueError as exc:
            write_json(target, {"invalid_response": response.text[:100000]})
            raise ValueError("响应并非 JSON，已保存供核对") from exc
        if not simulated and isinstance(raw_payload, dict) and raw_payload.get("studio_mock"):
            raise ValueError("目标服务为模拟服务，请在独立测试区开启模拟")
        else:
            pass
        write_json(target, raw_payload)
        if self.profile.is_paid and not simulated:
            with db.connect() as con:
                con.execute("update calls set state='done' where key=?", (key,))
        else:
            pass
        valid = validate_payload(raw_payload, simulated)
        parsed, usage = parse_chat_response(valid)
        return parsed, key, False, usage

    def _post_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        prompt: str,
        encoded_images: list[str],
        key: str,
        job: str,
    ) -> httpx.Response:
        use_json_format = self.profile.use_json_object
        last_error: Exception | None = None
        unbilled = True
        for attempt in range(4):
            rate_limiter.acquire(self.profile.name, self.profile.rpm_limit)
            body = build_chat_payload(
                self.profile, prompt, encoded_images, use_json_object=use_json_format
            )
            try:
                response = httpx.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=httpx.Timeout(
                        connect=15.0,
                        read=self.profile.timeout_seconds,
                        write=30.0,
                        pool=15.0,
                    ),
                    trust_env=self.profile.is_paid,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep((2**attempt) + random.uniform(0.0, 0.4))
                    continue
                else:
                    if self.profile.is_paid and unbilled:
                        release_unbilled(key, job)
                    else:
                        pass
                    raise ValueError(f"连接模型服务失败：{exc}") from exc
            except httpx.TimeoutException as exc:
                unbilled = False
                raise ValueError(
                    "模型请求超时且结果未知，已保留占额记录防重复计费"
                ) from exc
            except httpx.HTTPError as exc:
                if self.profile.is_paid and unbilled:
                    release_unbilled(key, job)
                else:
                    pass
                raise ValueError(f"模型请求异常：{exc}") from exc

            if response.is_success:
                return response
            elif use_json_format and is_json_format_unsupported(response):
                logger.warning(
                    f"模型 {self.profile.name} 不支持 json_object，自动降级为纯文本 JSON 提取"
                )
                use_json_format = False
                continue
            elif response.status_code in RETRYABLE_STATUS_CODES and attempt < 3:
                retry_after_raw = response.headers.get("Retry-After", "").strip()
                delay = (
                    float(retry_after_raw)
                    if retry_after_raw.replace(".", "", 1).isdigit()
                    else (2**attempt) + random.uniform(0.0, 0.5)
                )
                time.sleep(min(delay, 30.0))
                last_error = httpx.HTTPStatusError(
                    f"HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                continue
            else:
                if self.profile.is_paid and response.status_code in (400, 401, 403, 404, 422, 429):
                    release_unbilled(key, job)
                else:
                    pass
                detail = response.text[:300].replace("\n", " ")
                raise ValueError(
                    f"模型接口返回 HTTP {response.status_code}：{detail}"
                )
        if self.profile.is_paid and unbilled:
            release_unbilled(key, job)
        else:
            pass
        raise ValueError(f"模型服务在多次重试后仍不可用：{last_error}")


def segment(
    s: SampleRecord,
    simulated: bool,
    points: list[tuple[float, float, int]] | None = None,
    box: list[float] | None = None,
) -> dict[str, object]:
    """仅保留离线测试工作区的纯内存点框模拟桩；真实环境须使用本机 SAM-2。"""
    if not simulated:
        raise ValueError("外部 HTTP 分割接口已下线，请使用本机 SAM-2")
    else:
        pass
    if not profile:
        raise ValueError("请在独立测试工作区使用模拟接口")
    else:
        pass
    body: dict[str, object] = {
        "image_base64": base64.b64encode(png(optical(s))).decode(),
        "points": points or [],
        "box": box,
    }
    with httpx.Client(transport=httpx.MockTransport(simulate)) as client:
        response = client.post("http://simulation.invalid/segment", json=body)
    payload = validate_payload(response.json(), True)
    if not isinstance(payload.get("mask"), str):
        raise TypeError("分割模拟响应缺少 mask")
    else:
        return payload
