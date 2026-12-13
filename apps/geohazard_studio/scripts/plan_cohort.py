"""预演、冻结工作集或导出指定范围，支持 JSON 与 YAML。"""

import argparse
import json
import sys
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import db
from backend.core import cohort_planner as cohorts
from backend.core.benchmark_exporter import ScopedExport, scoped


def main():
    cli = argparse.ArgumentParser(description="工作集计划与导出")
    cli.add_argument(
        "action", choices=["preview", "create", "list", "members", "export"]
    )
    cli.add_argument("target", nargs="?", help="配方文件或成员查询编号")
    cli.add_argument("--fingerprint", help="预演结果中的 fingerprint")
    args = cli.parse_args()
    db.init()
    if args.action == "list":
        result = cohorts.plans()
    elif not args.target:
        cli.error("请指定配方或编号")
    elif args.action == "members":
        result = cohorts.member_ids(args.target)
    else:
        data = yaml.safe_load(Path(args.target).read_text())
        if args.action == "export":
            result = scoped(ScopedExport.model_validate(data))
        else:
            plan = cohorts.Plan.model_validate(data)
            if args.action == "preview":
                result = cohorts.select(plan)[0]
            elif not args.fingerprint:
                cli.error("请先预演并通过 --fingerprint 提交预演摘要")
            else:
                result = cohorts.create(plan, args.fingerprint)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
