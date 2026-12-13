import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import db
from backend.core.benchmark_merger import Merge, merge


def main():
    parser = argparse.ArgumentParser(description="只读检查并合并本地基准")
    parser.add_argument("base")
    parser.add_argument("incoming", nargs="?", default="")
    parser.add_argument("--job", default="")
    parser.add_argument("--parent", default="")
    parser.add_argument(
        "--strategy",
        default="quarantine_conflict",
        choices=["skip_existing", "prefer_newer", "quarantine_conflict"],
    )
    parser.add_argument("--base-mapping", type=json.loads, default={})
    parser.add_argument("--incoming-mapping", type=json.loads, default={})
    parser.add_argument("--downgrade", action="store_true")
    parser.add_argument("--preview", action="store_true")
    request = Merge(**vars(parser.parse_args()))
    if request.job:
        db.init()
    print(json.dumps(merge(request), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
