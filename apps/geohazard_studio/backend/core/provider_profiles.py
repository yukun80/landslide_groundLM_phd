"""OpenAI-Compatible 模型配置加载与可用性检查，支持零代码切换平台与模型。"""

import json
import os
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.settings import HOME, WORK, offline

RETIRED_PROVIDERS: frozenset[str] = frozenset(
    {
        "dual_local",
        "qwen",
        "xiaomi",
        "deepseek_vision",
        "qwen_deepseek",
        "xiaomi_deepseek",
        "gemini",
        "openai",
        "deepseek",
    }
)
LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


class ProviderProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=64, pattern="^[a-z0-9][a-z0-9_-]*$")
    label: str = Field(min_length=1, max_length=120)
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1, max_length=160)
    api_key_env: str = Field(default="", max_length=80)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=600, ge=64, le=8192)
    max_image_edge: int = Field(default=512, ge=128, le=2048)
    jpeg_quality: int = Field(default=88, ge=50, le=98)
    use_json_object: bool = True
    extra_body: dict[str, object] = Field(default_factory=dict)
    rpm_limit: int = Field(default=60, ge=1, le=6000)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    is_paid: bool = True

    @model_validator(mode="after")
    def validate_profile(self) -> "ProviderProfile":
        if self.name == "local" or self.name in RETIRED_PROVIDERS:
            raise ValueError(f"配置名称不可使用保留或停用标识：{self.name}")
        else:
            pass
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"模型服务地址无效：{self.base_url}")
        else:
            pass
        if not self.is_paid and parsed.hostname not in LOCAL_HOSTS:
            raise ValueError("非付费本机配置仅允许指向 127.0.0.1 / localhost")
        else:
            pass
        return self

    def chat_completions_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        else:
            return base + "/chat/completions"

    def api_key(self) -> str:
        if not self.api_key_env:
            return ""
        else:
            return os.getenv(self.api_key_env, "").strip()

    def is_available(self) -> bool:
        if self.is_paid:
            return (not offline()) and bool(self.api_key())
        else:
            parsed = urlparse(self.base_url)
            return bool(parsed.hostname in LOCAL_HOSTS)


class ProfileCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default_profile: str = Field(min_length=1)
    profiles: list[ProviderProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_catalog(self) -> "ProfileCatalog":
        names = [item.name for item in self.profiles]
        if len(names) != len(set(names)):
            raise ValueError("provider_profiles 配置包含重复名称")
        else:
            pass
        if self.default_profile not in names:
            raise ValueError(f"默认配置未定义：{self.default_profile}")
        else:
            pass
        return self


def config_path() -> Path:
    explicit = os.getenv("STUDIO_PROVIDER_PROFILES", "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
        else:
            raise ValueError(f"指定的模型配置文件不存在：{path}")
    else:
        pass
    for candidate in (
        WORK / "provider_profiles.json",
        HOME / "provider_profiles.json",
        HOME / "provider_profiles.example.json",
    ):
        if candidate.is_file():
            return candidate
        else:
            pass
    raise ValueError("未找到 provider_profiles.example.json 配置文件")


def load_catalog() -> ProfileCatalog:
    data = json.loads(config_path().read_text(encoding="utf-8"))
    catalog = ProfileCatalog.model_validate(data)
    override_default = os.getenv("STUDIO_DEFAULT_PROFILE", "").strip()
    if override_default:
        by_name = {item.name: item for item in catalog.profiles}
        if override_default not in by_name:
            raise ValueError(f"环境变量指定的默认模型配置不存在：{override_default}")
        else:
            catalog = catalog.model_copy(update={"default_profile": override_default})
    else:
        pass
    # 允许通过环境变量覆盖本机兼容服务地址与模型名，免改 JSON 文件。
    updated: list[ProviderProfile] = []
    for item in catalog.profiles:
        if item.name == "local_openai":
            local_url = os.getenv("LOCAL_OPENAI_BASE_URL", "").strip()
            local_model = os.getenv("LOCAL_OPENAI_MODEL", "").strip()
            patch: dict[str, object] = {}
            if local_url:
                patch["base_url"] = local_url
            else:
                pass
            if local_model:
                patch["model"] = local_model
            else:
                pass
            updated.append(item.model_copy(update=patch) if patch else item)
        else:
            updated.append(item)
    return catalog.model_copy(update={"profiles": updated})


def all_profiles() -> dict[str, ProviderProfile]:
    return {item.name: item for item in load_catalog().profiles}


def default_profile_name() -> str:
    return load_catalog().default_profile


def get_profile(name: str) -> ProviderProfile:
    if name in RETIRED_PROVIDERS:
        raise ValueError(
            f"模型通道 {name} 已停用，请改用 OpenAI-Compatible 配置（如 {default_profile_name()}）"
        )
    else:
        pass
    profiles = all_profiles()
    if name == "openai_compatible":
        return profiles[default_profile_name()]
    else:
        pass
    if name not in profiles:
        raise ValueError(f"未知模型配置：{name}，请检查 provider_profiles.json")
    else:
        return profiles[name]


def is_valid_draft_provider(name: str) -> bool:
    if name == "local":
        return True
    elif name in RETIRED_PROVIDERS:
        return False
    else:
        return name == "openai_compatible" or name in all_profiles()


def provider_labels() -> dict[str, str]:
    labels: dict[str, str] = {"local": "本地确定性模板 · 不调用视觉模型"}
    for item in load_catalog().profiles:
        labels[item.name] = item.label
    return labels


def provider_availability() -> dict[str, bool]:
    availability: dict[str, bool] = {"local": True}
    for item in load_catalog().profiles:
        availability[item.name] = item.is_available()
    return availability


def public_profile_summaries() -> list[dict[str, object]]:
    catalog = load_catalog()
    rows: list[dict[str, object]] = []
    for item in catalog.profiles:
        rows.append(
            {
                "name": item.name,
                "label": item.label,
                "model": item.model,
                "base_url": item.base_url,
                "is_paid": item.is_paid,
                "max_image_edge": item.max_image_edge,
                "available": item.is_available(),
                "is_default": item.name == catalog.default_profile,
            }
        )
    return rows
