import json
from threading import RLock

from pydantic import BaseModel, ConfigDict, Field

from backend.settings import WORK, write_json

PATH = WORK / "hazard_taxonomy.json"
LOCK = RLock()
DEFAULTS = {
    "landslide": ("滑坡", "Landslide", "#ff704f"),
    "debris_flow": ("泥石流", "Debris flow", "#ec4899"),
    "talus_slope": ("岩屑坡", "Talus slope", "#e87932"),
    "rockfall": ("崩塌", "Rockfall", "#d946ef"),
    "collapse": ("地面塌陷 / 滑塌", "Collapse", "#f43f5e"),
    "hard_negative": ("强混淆非灾害地物", "Hard negative", "#a78bfa"),
}


class Hazard(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    code: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    name: str = Field(min_length=1, max_length=60)
    english: str = Field(min_length=1, max_length=80)
    color: str = Field(pattern=r"^#[a-fA-F0-9]{6}$")
    group: str = "generic"


def catalog() -> dict[str, dict]:
    with LOCK:
        if not PATH.exists():
            write_json(
                PATH,
                {
                    code: Hazard(
                        code=code, name=n, english=en, color=color, group=code
                    ).model_dump()
                    for code, (n, en, color) in DEFAULTS.items()
                },
            )
        return json.loads(PATH.read_text())


def require(code: str) -> dict:
    row = catalog().get(code)
    if not row:
        raise ValueError(f"未登记灾种 {code}")
    return row


def save(item: Hazard, create: bool) -> dict:
    with LOCK:
        items = catalog()
        if item.code == "generic" or (item.code in items) == create:
            raise ValueError("灾种编号已占用或不存在")
        if item.group not in {*items, "generic", item.code}:
            raise ValueError("未知模板组")
        items[item.code] = item.model_dump()
        write_json(PATH, items)
        return items
