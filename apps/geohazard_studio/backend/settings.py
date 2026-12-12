import hashlib
import json
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

HOME = Path(__file__).resolve().parents[1]
load_dotenv(HOME / ".env")
WORK = HOME / "workspace"
profile = os.getenv("STUDIO_TEST_PROFILE", "")
if profile:
    if not profile.isalnum():
        raise ValueError("无效测试目录")
    WORK = WORK / "checks" / profile
for folder in (
    "logs",
    "database",
    "annotations",
    "exports",
    "cache",
    "knowledge",
    "backups",
    "jobs",
):
    (WORK / folder).mkdir(parents=True, exist_ok=True)
os.environ["GDAL_PAM_ENABLED"] = "NO"
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["PROJ_NETWORK"] = "OFF"


def root(key: str) -> Path:
    value = os.getenv(key, "").strip()
    if not value or not Path(value).is_dir():
        raise ValueError(f"请在本机 .env 配置有效的 {key}")
    return Path(value).resolve()


def within(base: Path, name: str) -> Path:
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("路径超出所选数据目录")
    return path


def digest(value: bytes | str) -> str:
    return hashlib.sha256(
        value.encode() if isinstance(value, str) else value
    ).hexdigest()


def write_bytes(path: Path, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
    Path(f.name).replace(path)


def write_json(path: Path, value: dict | list) -> None:
    write_bytes(
        path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()
    )


def offline() -> bool:
    return os.getenv("STUDIO_OFFLINE", "1") != "0"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
