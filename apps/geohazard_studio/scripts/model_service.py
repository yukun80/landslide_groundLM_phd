"""只管理本工作区启动的独立服务，不导入任何模型实现。"""

import argparse
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from backend.settings import HOME, WORK, write_json


def state_file(kind: str) -> Path:
    return WORK / "jobs" / f"service-{kind}.json"


def running(kind: str) -> dict | None:
    path = state_file(kind)
    if path.exists():
        record = json.loads(path.read_text())
        stat = Path(f"/proc/{record['pid']}/stat")
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if (
                fields[0] != "Z"
                and fields[19] == record["start"]
                and os.getpgid(record["pid"]) == record["pid"]
            ):
                return record
        except (FileNotFoundError, ProcessLookupError):
            return None
    return None


def ready(url: str) -> bool:
    try:
        return httpx.get(url, timeout=1, trust_env=False).is_success
    except httpx.HTTPError:
        return False


def stop(kind: str) -> None:
    record = running(kind)
    if record:
        os.killpg(record["pid"], signal.SIGTERM)
        for _ in range(150):
            if not running(kind):
                break
            time.sleep(0.2)
        if running(kind):
            raise SystemExit("服务仍未退出，请检查日志。未尝试强制终止。")
    print(kind, "已停止")


def wait_for_memory(minimum: int, timeout: float = 20) -> None:
    # WSL 中进程退出早于显存统计刷新。等前一个模型真正释放显存。
    deadline = time.monotonic() + timeout
    while True:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        if int(output.splitlines()[0]) >= minimum:
            return
        if time.monotonic() >= deadline:
            raise SystemExit(f"空闲显存小于 {minimum} MiB，请释放显存后继续。")
        time.sleep(1)


def start(kind: str, simulate: bool) -> None:
    for model in ("QWEN", "XIAOMI"):
        if running(model):
            raise SystemExit(f"{model} 正在运行。请先停止它，再切换阶段。")
    port = int(os.getenv(kind + "_PORT") or ("8811" if kind == "QWEN" else "8812"))
    address = f"http://127.0.0.1:{port}"
    health = address + (
        "/health"
        if simulate
        else os.getenv(
            kind + "_HEALTH_PATH", "/v1/models" if kind == "QWEN" else "/health"
        )
    )
    if ready(health):
        raise SystemExit("目标端口已有服务，不接管该进程")
    if simulate:
        command = [sys.executable, "-m", "scripts.mock_http", str(port)]
    else:
        model_path = Path(os.environ[kind + "_WEIGHTS"]).expanduser().resolve()
        if not (model_path / "config.json").is_file():
            raise SystemExit("请配置真实模型目录")
        minimum = int(os.getenv(kind + "_MIN_FREE_MIB") or 12000)
        if minimum > 0:
            wait_for_memory(minimum)
        raw = os.getenv(kind + "_COMMAND", "")
        if not raw and kind == "QWEN":
            raw = "transformers serve --host 127.0.0.1 --port {port} --force-model {weights}"
        if not raw:
            raise SystemExit(
                "请填写 XIAOMI_COMMAND，指向独立的视觉与分割 HTTP 服务程序"
            )
        command = [
            v.replace("{port}", str(port)).replace("{weights}", str(model_path))
            for v in shlex.split(raw)
        ]
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    for key in list(env):
        if key.endswith("_API_KEY"):
            env.pop(key)
    if not simulate and os.getenv(kind + "_BIN"):
        env["PATH"] = os.environ[kind + "_BIN"] + os.pathsep + env["PATH"]
    log_path = WORK / "logs" / f"{kind}.log"
    with log_path.open("a") as log:
        proc = subprocess.Popen(
            command,
            cwd=HOME,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
        write_json(
            state_file(kind),
            {
                "pid": proc.pid,
                "start": fields[19],
                "health": health,
                "simulate": simulate,
            },
        )
        for _ in range(int(os.getenv("SERVICE_TIMEOUT_SECONDS", "120")) * 4):
            if proc.poll() is not None:
                raise SystemExit(f"服务启动失败，请查看 {log_path}")
            if ready(health):
                print(kind, "模拟" if simulate else "独立模型", address, proc.pid)
                return
            time.sleep(0.25)
    except (KeyboardInterrupt, OSError):
        if proc.poll() is None:
            proc.terminate()
        raise
    stop(kind)
    raise SystemExit(f"服务就绪超时，请查看 {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "stop", "status"])
    parser.add_argument("kind", choices=["QWEN", "XIAOMI"], nargs="?")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    with (WORK / "jobs/services.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "status":
            for name in ("QWEN", "XIAOMI"):
                record = running(name)
                print(
                    name,
                    "未启动"
                    if not record
                    else (record, "就绪" if ready(record["health"]) else "未就绪"),
                )
        elif not args.kind:
            parser.error("请选择模型")
        elif args.action == "stop":
            stop(args.kind)
        else:
            start(args.kind, args.mock)


if __name__ == "__main__":
    main()
