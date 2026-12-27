"""全仓文档结构、本地链接、可达性、防回流与受保护基线哈希统一校验脚本。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_SOURCE_ROOT = REPO_ROOT / "Xiaomi-Lens-0-raw"
BASELINE_DOCS_ROOT = REPO_ROOT / "docs/xiaomi-lens-0"
WIKI_ROOT = REPO_ROOT / "docs/wiki"
ARCHIVE_ROOT = REPO_ROOT / "docs/archive"
STUDIO_ROOT = REPO_ROOT / "apps/geohazard_studio"

EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "file://")

REQUIRED_FILES = (
    "README.md",
    "AGENTS.md",
    "SPEC.md",
    "docs/README.md",
    "docs/wiki/README.md",
    "docs/archive/README.md",
    "docs/xiaomi-lens-0/README.md",
)

REQUIRED_SPEC_SECTIONS = (
    "## 1.",
    "## 2.",
    "## 3.",
    "## 4.",
    "## 5.",
    "## 6.",
    "## 7.",
)

REQUIRED_ROOT_LINKS = (
    "SPEC.md",
    "AGENTS.md",
    "docs/wiki/README.md",
    "docs/archive/README.md",
    "apps/geohazard_studio/README.md",
)

DELETED_LEGACY_PATHS = (
    "docs/project-context",
    "docs/multi_agent_roadmap.md",
    "docs/multisource-rag",
    "docs/agent_prompts",
    "docs/maintenance.md",
    "docs/domain-finetuning",
    "docs/description-v2",
    "docs/local-inference",
    "docs/anymod-demo.md",
    "docs/anymod-code.md",
    "docs/anymod-checks.md",
    "docs/large-scale-usage.md",
    "docs/model_backbone_usage.md",
    "docs/rag_framework_usage.md",
)

FORBIDDEN_ACTIVE_PHRASES = (
    "本地双模型联合研判",
)

MAX_README_LINES = 60
MAX_AGENTS_LINES = 80
MAX_SPEC_LINES = 260
MAX_SPEC_CODE_BLOCK_LINES = 25
EXPECTED_RAG_PDF_COUNT = 12


def sha256_bytes(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def strip_fenced_code_blocks(markdown_text: str) -> str:
    kept_lines: list[str] = []
    in_fence = False
    for line in markdown_text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept_lines.append(line)
    return "\n".join(kept_lines)


def heading_slugs(markdown_text: str) -> set[str]:
    clean_text = strip_fenced_code_blocks(markdown_text)
    slugs: set[str] = set()
    for heading in re.findall(r"^#+\s+(.+)$", clean_text, re.MULTILINE):
        normalized = re.sub(r"[^\w\-\s]", "", heading.strip().lower()).replace(" ", "-")
        slugs.add(normalized)
    return slugs


def collect_python_symbols(source_root: Path) -> list[tuple[str, str]]:
    symbols: list[tuple[str, str]] = []

    def walk_node(node: ast.AST, relative_path: str, parent_class: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qualified_name = f"{parent_class}.{child.name}" if parent_class else child.name
                symbols.append((relative_path, qualified_name))
                next_parent = child.name if isinstance(child, ast.ClassDef) else parent_class
                walk_node(child, relative_path, next_parent)
            else:
                walk_node(child, relative_path, parent_class)

    for python_file in sorted(source_root.rglob("*.py")):
        if "__pycache__" in python_file.parts:
            continue
        tree = ast.parse(python_file.read_text(encoding="utf-8"))
        walk_node(tree, python_file.relative_to(source_root).as_posix(), "")
    return symbols


def check_baseline_integrity(errors: list[str]) -> dict[str, int]:
    hashes_path = REPO_ROOT / "outputs/original_code_hashes.json"
    if not hashes_path.is_file():
        errors.append("缺少基线哈希文件 outputs/original_code_hashes.json")
        return {"baseline_hashes": 0, "baseline_map_files": 0, "baseline_symbols": 0}

    expected_hashes: dict[str, str] = json.loads(hashes_path.read_text(encoding="utf-8"))
    for relative_path, expected_digest in expected_hashes.items():
        target = REPO_ROOT / relative_path
        if not target.is_file():
            errors.append(f"受保护基线文件缺失: {relative_path}")
        elif sha256_bytes(target) != expected_digest:
            errors.append(f"受保护基线文件内容被修改: {relative_path}")

    upstream_readmes = (
        BASELINE_SOURCE_ROOT / "README.md",
        BASELINE_SOURCE_ROOT / "README_CN.md",
        BASELINE_SOURCE_ROOT / "examples/train/README.md",
        BASELINE_SOURCE_ROOT / "examples/train/README_CN.md",
    )
    for readme_path in upstream_readmes:
        if not readme_path.is_file():
            errors.append(f"基线 README 缺失: {readme_path.relative_to(REPO_ROOT)}")
            continue
        first_paragraph = readme_path.read_text(encoding="utf-8").split("\n\n", 1)[0]
        for target_link in re.findall(r"\]\(([^)]+)\)", first_paragraph):
            if target_link.startswith(EXTERNAL_SCHEMES):
                continue
            resolved = (readme_path.parent / unquote(target_link.split("#", 1)[0])).resolve()
            if not resolved.exists():
                errors.append(f"基线首段断链: {readme_path.relative_to(REPO_ROOT)} -> {target_link}")

    coverage_path = REPO_ROOT / ".learning-work/docs-coverage-expected.json"
    if not coverage_path.is_file():
        errors.append("缺少基线教程覆盖清单 .learning-work/docs-coverage-expected.json")
        return {"baseline_hashes": len(expected_hashes), "baseline_map_files": 0, "baseline_symbols": 0}

    expected_coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    documented_files: list[str] = []
    for map_page in sorted((BASELINE_DOCS_ROOT / "map").glob("*.md")):
        documented_files.extend(
            re.findall(r"^\| \[([^\]]+)\]\([^)]*\) \| [1-7] \|", map_page.read_text(encoding="utf-8"), re.MULTILINE)
        )
    if Counter(documented_files) != Counter(expected_coverage["files"]):
        errors.append("docs/xiaomi-lens-0/map 文件覆盖与基线清单不一致")

    documented_symbols: list[tuple[str, str]] = []
    for func_page in sorted((BASELINE_DOCS_ROOT / "functions").glob("*.md")):
        if func_page.name == "README.md":
            continue
        page_text = func_page.read_text(encoding="utf-8")
        source_match = re.search(r"对应源码：\[([^\]]+)\]", page_text)
        if source_match is None:
            errors.append(f"基线函数页缺少源码标记: {func_page.relative_to(REPO_ROOT)}")
            continue
        names = re.findall(r"^- `([^`]+)`：", page_text, re.MULTILINE)
        documented_symbols.extend((source_match.group(1), name) for name in names)

    expected_symbols = [tuple(item) for item in expected_coverage["symbols"]]
    actual_symbols = collect_python_symbols(BASELINE_SOURCE_ROOT)
    if Counter(documented_symbols) != Counter(expected_symbols):
        errors.append("docs/xiaomi-lens-0/functions 符号清单与基线覆盖清单不一致")
    if Counter(actual_symbols) != Counter(documented_symbols):
        errors.append("Xiaomi-Lens-0-raw 实际源码符号与 docs/xiaomi-lens-0/functions 不一致")

    return {
        "baseline_hashes": len(expected_hashes),
        "baseline_map_files": len(documented_files),
        "baseline_symbols": len(documented_symbols),
    }


def check_core_structure_and_size(errors: list[str]) -> dict[str, int]:
    for relative_path in REQUIRED_FILES:
        if not (REPO_ROOT / relative_path).is_file():
            errors.append(f"缺少核心文档: {relative_path}")

    rag_pdf_dir = REPO_ROOT / "docs/RAG_knowledge"
    pdf_files = sorted(rag_pdf_dir.glob("*.pdf")) if rag_pdf_dir.is_dir() else []
    if len(pdf_files) != EXPECTED_RAG_PDF_COUNT:
        errors.append(f"docs/RAG_knowledge PDF 数量异常: 实测 {len(pdf_files)}，预期 {EXPECTED_RAG_PDF_COUNT}")

    readme_lines = len((REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines())
    agents_lines = len((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines())
    spec_text = (REPO_ROOT / "SPEC.md").read_text(encoding="utf-8")
    spec_lines = len(spec_text.splitlines())

    if readme_lines > MAX_README_LINES:
        errors.append(f"README.md 超出 {MAX_README_LINES} 行上限: 实测 {readme_lines}")
    if agents_lines > MAX_AGENTS_LINES:
        errors.append(f"AGENTS.md 超出 {MAX_AGENTS_LINES} 行上限: 实测 {agents_lines}")
    if spec_lines > MAX_SPEC_LINES:
        errors.append(f"SPEC.md 超出 {MAX_SPEC_LINES} 行上限: 实测 {spec_lines}")

    for section_prefix in REQUIRED_SPEC_SECTIONS:
        if section_prefix not in spec_text:
            errors.append(f"SPEC.md 缺少必要章节: {section_prefix}")

    in_fence = False
    fence_line_count = 0
    for line in spec_text.splitlines():
        if line.lstrip().startswith("```"):
            if in_fence:
                if fence_line_count > MAX_SPEC_CODE_BLOCK_LINES:
                    errors.append(f"SPEC.md 出现超长代码块 ({fence_line_count} 行 > {MAX_SPEC_CODE_BLOCK_LINES} 行)")
                in_fence = False
                fence_line_count = 0
            else:
                in_fence = True
                fence_line_count = 0
        elif in_fence:
            fence_line_count += 1

    return {
        "readme_lines": readme_lines,
        "agents_lines": agents_lines,
        "spec_lines": spec_lines,
        "rag_pdfs": len(pdf_files),
    }


def check_links_and_reachability(errors: list[str]) -> dict[str, int]:
    pages = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "SPEC.md",
        REPO_ROOT / "docs/README.md",
        *sorted(WIKI_ROOT.rglob("*.md")),
        *sorted(BASELINE_DOCS_ROOT.rglob("*.md")),
        *sorted(ARCHIVE_ROOT.rglob("*.md")),
    ]
    resolved_pages = [page.resolve() for page in pages]
    graph: dict[Path, list[Path]] = {page: [] for page in resolved_pages}
    slug_cache: dict[Path, set[str]] = {}
    checked_links = 0

    for page in pages:
        clean_text = strip_fenced_code_blocks(page.read_text(encoding="utf-8"))
        for raw_target in re.findall(r"\]\(([^)]+)\)", clean_text):
            target = raw_target.strip()
            if not target or target.startswith(EXTERNAL_SCHEMES):
                continue
            path_part, _, anchor_part = target.partition("#")
            destination = (page.parent / unquote(path_part)).resolve() if path_part else page.resolve()
            if not destination.exists():
                errors.append(f"断链: {page.relative_to(REPO_ROOT)} -> {raw_target}")
                continue
            if destination in graph:
                graph[page.resolve()].append(destination)
            if anchor_part and destination.suffix == ".md":
                if destination not in slug_cache:
                    slug_cache[destination] = heading_slugs(destination.read_text(encoding="utf-8"))
                decoded_anchor = unquote(anchor_part).lower()
                if decoded_anchor not in slug_cache[destination]:
                    errors.append(f"失效锚点: {page.relative_to(REPO_ROOT)} -> {raw_target}")
            checked_links += 1

    def reachable_from(start_page: Path) -> set[Path]:
        visited: set[Path] = set()
        stack = [start_page.resolve()]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            stack.extend(graph.get(current, []))
        return visited

    wiki_reachable = reachable_from(WIKI_ROOT / "README.md")
    for wiki_page in sorted(WIKI_ROOT.rglob("*.md")):
        if wiki_page.resolve() not in wiki_reachable:
            errors.append(f"Wiki 孤岛页面（从 docs/wiki/README.md 不可达）: {wiki_page.relative_to(REPO_ROOT)}")

    archive_reachable = reachable_from(ARCHIVE_ROOT / "README.md")
    for archive_page in sorted(ARCHIVE_ROOT.rglob("*.md")):
        if archive_page.resolve() not in archive_reachable:
            errors.append(f"Archive 孤岛页面（从 docs/archive/README.md 不可达）: {archive_page.relative_to(REPO_ROOT)}")

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for required_link in REQUIRED_ROOT_LINKS:
        if required_link not in readme_text:
            errors.append(f"根 README.md 缺少入口链接: {required_link}")

    return {
        "checked_pages": len(pages),
        "checked_links": checked_links,
        "wiki_pages": len(list(WIKI_ROOT.rglob("*.md"))),
        "archive_pages": len(list(ARCHIVE_ROOT.rglob("*.md"))),
        "baseline_pages": len(list(BASELINE_DOCS_ROOT.rglob("*.md"))),
    }


def check_anti_regression(errors: list[str]) -> None:
    for legacy_path in DELETED_LEGACY_PATHS:
        if (REPO_ROOT / legacy_path).exists():
            errors.append(f"已废弃旧路径仍然存在: {legacy_path}")

    active_docs = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "SPEC.md",
        REPO_ROOT / "docs/README.md",
        *sorted(WIKI_ROOT.rglob("*.md")),
        STUDIO_ROOT / "README.md",
        *sorted((STUDIO_ROOT / "docs").glob("*.md")),
    ]
    for doc_path in active_docs:
        if not doc_path.is_file():
            continue
        text = doc_path.read_text(encoding="utf-8")
        relative = doc_path.relative_to(REPO_ROOT)
        for legacy_path in DELETED_LEGACY_PATHS:
            if legacy_path in text:
                errors.append(f"现行文档残留旧路径引用 ({legacy_path}): {relative}")
        for phrase in FORBIDDEN_ACTIVE_PHRASES:
            if phrase in text:
                errors.append(f"现行文档残留过期表述 ({phrase}): {relative}")


def run_all_checks() -> tuple[int, dict[str, object]]:
    errors: list[str] = []
    baseline_stats = check_baseline_integrity(errors)
    size_stats = check_core_structure_and_size(errors)
    link_stats = check_links_and_reachability(errors)
    check_anti_regression(errors)

    summary: dict[str, object] = {
        "status": "passed" if not errors else "failed",
        **baseline_stats,
        **size_stats,
        **link_stats,
        "error_count": len(errors),
    }
    if errors:
        summary["errors"] = errors
        return 1, summary
    return 0, summary


def main() -> int:
    exit_code, summary = run_all_checks()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
