"""确认应用源码、说明和本机启动均不依赖算法仓库。"""

import ast
import re
import sys
from urllib.parse import unquote

from backend.main import app
from backend.settings import HOME

forbidden = {"src", "xiaomi_lens"}
paths = [
    p for part in ("backend", "tests", "scripts") for p in (HOME / part).rglob("*.py")
]
for file in paths:
    tree = ast.parse(file.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] not in forbidden for alias in node.names
            ), file
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in forbidden, file
for file in (HOME / "frontend/src").rglob("*"):
    if file.suffix in {".ts", ".tsx"}:
        assert not re.search(
            r"""from\s+['"](?:\.\./|/|xiaomi_lens)""", file.read_text()
        ), file
assert not any(m.split(".")[0] in forbidden for m in sys.modules)
assert "/api/sam2/predict" in app.openapi()["paths"]
print("Independent imports and API registration passed", len(paths), "Python files")
pages = [HOME / "README.md", *sorted((HOME / "docs").glob("*.md"))]
for page in pages:
    text = page.read_text()
    assert len(text.splitlines()) <= (60 if page.name == "README.md" else 120)
    if page.name != "README.md":
        assert "[返回" in text
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("https:", "http:")):
            continue
        assert (page.parent / unquote(target)).is_file(), (page, target)
print("Application pages and local links passed", len(pages))
