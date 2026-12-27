"""Legacy compatibility entry delegating to tools/check_docs.py.

Historical evidence JSON files in .learning-work/ remain untouched.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_DOCS_SCRIPT = REPO_ROOT / "tools/check_docs.py"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified repository documentation and baseline checks.")
    parser.add_argument("--allow-backup", action="store_true", help="Accepted for backward CLI compatibility.")
    parser.parse_args()
    completed = subprocess.run([sys.executable, str(CHECK_DOCS_SCRIPT)], cwd=REPO_ROOT)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
