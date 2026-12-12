import argparse
import json
from pathlib import Path

from backend import db
from backend.core import batch_runner as batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Studio 分阶段批处理")
    parser.add_argument(
        "action", choices=["start", "pause", "resume", "retry", "status"]
    )
    parser.add_argument("target", help="start 使用配方路径，其余使用任务编号")
    parser.add_argument("--items", type=int, nargs="+", help="指定失败序号，从 0 开始")
    parser.add_argument(
        "--max-paid-calls", type=int, help="续跑或重试时设置新总上限，包含已占用的次数"
    )
    args = parser.parse_args()
    if args.max_paid_calls is not None and args.action not in ("resume", "retry"):
        parser.error("只允许在 resume/retry 时更新额度")
    db.init()
    job = args.target
    if args.action == "start":
        job = batch.create_job(batch.parse(Path(args.target).read_text()))
        print(job, flush=True)
    if args.action == "pause":
        batch.change_state(job, "paused")
    elif args.action != "status":
        retry = None
        if args.action == "retry":
            retry = args.items or [r["seq"] for r in batch.status(job)["failed"]]
        batch.run(job, retry, max_paid_calls=args.max_paid_calls)
    result = batch.status(job)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["state"] in ("interrupted", "partial", "budget_stop"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
