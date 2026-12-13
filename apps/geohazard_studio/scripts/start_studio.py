"""先独占本机端口和工作区，再更新页面、打开数据库。"""

import errno
import fcntl
import os
import socket
import subprocess

import uvicorn

from backend.settings import HOME, WORK


def build_frontend() -> None:
    frontend = HOME / "frontend"
    entry = frontend / "dist/index.html"
    inputs = [
        frontend / name
        for name in (
            "index.html",
            "package.json",
            "package-lock.json",
            "vite.config.ts",
        )
    ]
    inputs.extend((frontend / "src").rglob("*"))
    if entry.is_file():
        built = entry.stat().st_mtime_ns
        if all(not p.exists() or p.stat().st_mtime_ns <= built for p in inputs):
            return
    if not (frontend / "node_modules").is_dir():
        subprocess.run(
            ["npm", "ci", "--no-fund", "--no-audit"], cwd=frontend, check=True
        )
    subprocess.run(["npm", "run", "build"], cwd=frontend, check=True)


def main() -> None:
    host = "127.0.0.1"
    port = int(os.getenv("STUDIO_PORT", "8765"))
    try:
        listener = socket.create_server((host, port))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(
            f"端口 {port} 已被占用，未更新页面或数据库。"
            "若工作台已经运行，请先保存修改，等任务结束后停止旧服务再启动。"
        ) from None
    with listener, (WORK / "jobs/studio.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("此工作区已有工作台运行，请先停止旧服务。") from None
        build_frontend()
        print(
            f"GeoHazard Studio  http://{host}:{listener.getsockname()[1]}", flush=True
        )
        config = uvicorn.Config("backend.main:app", host=host, port=port)
        uvicorn.Server(config).run(sockets=[listener])


if __name__ == "__main__":
    main()
