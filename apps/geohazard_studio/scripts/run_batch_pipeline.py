import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import db
from backend.core import batch_runner as batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Studio 分阶段批处理")
    parser.add_argument(
        "action", choices=["preview", "start", "pause", "resume", "retry", "status"]
    )
    parser.add_argument(
        "target", help="preview 和 start 使用配方路径，其余使用任务编号"
    )
    parser.add_argument("--items", type=int, nargs="+", help="指定失败序号，从 0 开始")
    parser.add_argument(
        "--max-paid-calls", type=int, help="续跑或重试时设置新总上限，包含已占用的次数"
    )
    parser.add_argument("--scope-mode", choices=["cohort", "all_active"])
    parser.add_argument("--cohort-id")
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args()
    if args.max_paid_calls is not None and args.action not in ("resume", "retry"):
        parser.error("只允许在 resume/retry 时更新额度")
    db.init()
    job = args.target
    if args.action in ("start", "preview"):
        text = Path(args.target).read_text()
        if args.scope_mode or args.cohort_id or args.catalog_only:
            import yaml

            spec = yaml.safe_load(text)
            if args.scope_mode or args.cohort_id:
                spec.update(
                    scope_mode=args.scope_mode or "cohort",
                    cohort_id=args.cohort_id or "",
                )
                spec.pop("datasets", None)
            if args.catalog_only:
                spec.update(catalog_only=True)
            text = json.dumps(spec)
        recipe = batch.parse(text, preview=args.action == "preview")
        if args.action == "preview":
            print(
                json.dumps(
                    batch.preview_assessment(recipe), ensure_ascii=False, indent=2
                )
            )
            return
        job = batch.create_job(recipe)
        print(job, flush=True)
    if args.action == "pause":
        batch.change_state(job, "paused")
    elif args.action != "status":
        retry = None
        if args.action == "retry":
            retry = args.items or batch.failures(job)
        batch.run(job, retry, max_paid_calls=args.max_paid_calls)
    result = batch.status(job)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["state"] in ("interrupted", "partial", "budget_stop"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
