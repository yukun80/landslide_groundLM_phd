"""同一批次共享本机模型，只在有新请求时加载。在显卡空闲时允许单张操作。"""

import fcntl
import os
import shlex
import shutil
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from backend.core.sam2_service import sam
from backend.settings import WORK, digest
from scripts import model_service

_session = ContextVar("vision_owner", default=None)


class ServiceUnavailable(RuntimeError):
    """本机服务不可用时暂停整批，避免对每个样本重复尝试启动。"""


def managed():
    return os.getenv("STUDIO_MANAGE_MODELS") == "1"


def available(kind: str) -> bool:
    url = os.getenv("QWEN_BASE_URL" if kind == "QWEN" else "XIAOMI_LENS_URL")
    if not managed():
        return bool(url)
    folder = Path(os.getenv(kind + "_WEIGHTS", "")).expanduser()
    try:
        command = shlex.split(os.getenv(kind + "_COMMAND", ""))
    except ValueError:
        return False
    return bool(
        url
        and command
        and shutil.which(command[0], path=os.getenv(kind + "_BIN") or None)
        and (folder / "config.json").is_file()
        and any(folder.glob("*.safetensors"))
    )


def identity(kind: str):
    prefix = kind.upper()
    if not managed():
        return os.getenv(prefix + "_MODEL", kind)
    path = Path(os.getenv(prefix + "_WEIGHTS", "")).expanduser()
    files = sorted(
        p
        for p in path.glob("*")
        if p.is_file() and p.suffix in {".json", ".safetensors", ".jinja"}
    )
    return digest(
        str([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
        + os.getenv(prefix + "_COMMAND", "")
        + os.getenv(prefix + "_MODEL", "")
    )


@contextmanager
def session():
    if _session.get() is not None or not managed():
        yield
        return
    owner = {}
    token = _session.set(owner)
    try:
        yield
    finally:
        _session.reset(token)
        if "lock" in owner:
            try:
                release(owner)
            finally:
                owner["lock"].close()


def release(owner):
    if "kind" in owner:
        kind = owner.pop("kind")
        if model_service.running(kind) == owner.pop("record"):
            try:
                model_service.stop(kind)
            except SystemExit as error:
                raise RuntimeError(str(error)) from error


def ensure(kind):
    owner = _session.get()
    if owner is None or not managed():
        return
    kind = kind.upper()
    if owner.get("kind") == kind and model_service.running(kind) == owner["record"]:
        return
    if not available(kind):
        raise ServiceUnavailable(f"{kind} 未配置本地读图程序或缺少权重")
    if "lock" not in owner:
        lock = (WORK / "jobs/services.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock.close()
            raise ServiceUnavailable("显卡正在处理其他任务，请稍后重试") from exc
        owner["lock"] = lock
        sam.release()
    release(owner)
    if model_service.running(kind):
        raise ServiceUnavailable(
            f"{kind} 已由独立脚本启动，请先关闭该服务，或关闭自动管理"
        )
    try:
        model_service.start(kind, False)
    except (SystemExit, OSError, subprocess.SubprocessError) as exc:
        raise ServiceUnavailable(str(exc)) from exc
    record = model_service.running(kind)
    if not record:
        raise ServiceUnavailable(f"{kind} 未能保持运行，请检查模型日志")
    owner.update(kind=kind, record=record)


@contextmanager
def segmentation_slot():
    if not managed() or os.getenv("SAM2_DEVICE") == "cpu":
        yield
        return
    with (WORK / "jobs/services.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("本地研判正在使用显卡，请暂停批次后再使用分割") from exc
        yield
