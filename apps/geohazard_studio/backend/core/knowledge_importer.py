"""从离线 Markdown 建立候选卡片。只归档解码过的图片，不加载远程资源。"""

import csv
import io
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from PIL import Image, ImageOps

from backend.core.hazard_taxonomy import require
from backend.schemas import RuleCard
from backend.settings import WORK, digest, file_hash, within, write_bytes

LIMIT = 20_000_000
MARKDOWN = MarkdownIt("commonmark").enable("table")


def archive(data: bytes, kind: str) -> str:
    if kind not in ("figures", "tables") or len(data) > LIMIT:
        raise ValueError("图片类别错误或大于 20 MB")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if (
                image.format not in ("JPEG", "PNG", "WEBP")
                or image.width * image.height > 16_777_216
            ):
                raise ValueError("请使用不超过 1600 万像素的 PNG、JPEG 或 WebP")
            buf = io.BytesIO()
            ImageOps.exif_transpose(image).convert(
                "RGBA"
                if "A" in image.getbands() or "transparency" in image.info
                else "RGB"
            ).save(buf, "PNG")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取图片") from exc
    content = buf.getvalue()
    name = f"knowledge_assets/{kind}/{digest(content)}.png"
    path = within(WORK, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        write_bytes(path, content)
    return name


def asset(name: str, kind: str) -> Path:
    if kind not in ("figures", "tables") or not re.fullmatch(
        rf"knowledge_assets/{kind}/[a-f0-9]{{64}}\.png", name
    ):
        raise ValueError("图片必须先归档")
    path = within(WORK, name)
    if not path.is_file() or file_hash(path) != Path(name).stem:
        raise ValueError(f"附件缺失或已变化 {name}")
    return path


def parse_table(text: str, fmt: str = "auto") -> dict:
    text = text.strip().lstrip("\ufeff")
    if not text or len(text) > 500_000:
        raise ValueError("表格为空或超过 50 万字符")
    lines = text.splitlines()
    if fmt == "auto":
        fmt = (
            "markdown"
            if "|" in lines[0]
            and len(lines) > 1
            and re.fullmatch(r"[\s|:-]+", lines[1])
            else "csv"
        )
    if fmt == "markdown":

        def cells(line):
            raw = line.strip().removeprefix("|")
            raw = re.sub(r"(?<!\\)\|$", "", raw)
            return [
                c.strip().replace(r"\|", "|").replace("<br>", "\n")
                for c in re.split(r"(?<!\\)\|", raw)
            ]

        rows = [cells(line) for line in lines if line.strip()]
        if (
            len(rows) < 3
            or len(rows[0]) != len(rows[1])
            or not all(re.fullmatch(":?-+:?", v) for v in rows[1])
        ):
            raise ValueError("Markdown 表格须有表头和分隔行")
        rows.pop(1)
    else:
        try:
            rows = [
                [c.strip() for c in row]
                for row in csv.reader(
                    io.StringIO(text),
                    delimiter="\t" if "\t" in lines[0] else ",",
                    strict=True,
                )
                if row
            ]
        except csv.Error as exc:
            raise ValueError("CSV 引号不匹配") from exc
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("表格至少需要两列和一条数据")
    headers = rows[0]
    if (
        not all(headers)
        or len(set(headers)) != len(headers)
        or any(len(r) != len(headers) for r in rows)
    ):
        raise ValueError("表头为空、重复或列数不一致，请核对合并单元格")
    if re.search(r"<(?:table|td|th|tr)\b|(?:row|col)span\s*=", text, re.IGNORECASE):
        raise ValueError("请先展开跨页表或合并单元格")
    records = [dict(zip(headers, row)) for row in rows[1:]]
    linear = "\n".join(
        "，".join(f"{k}为{v or '未填写'}" for k, v in r.items()) + "。" for r in records
    )
    markdown = "\n".join(
        "| "
        + " | ".join(c.replace("\n", "<br>").replace("|", r"\|") for c in row)
        + " |"
        for row in [headers, ["---"] * len(headers), *rows[1:]]
    )
    return {
        "headers": headers,
        "rows_json": records,
        "markdown_table": markdown,
        "linearized_text": linear,
    }


def normalized(card: dict) -> dict:
    rule = RuleCard.model_validate(card)
    for code in rule.hazard_types:
        require(code)
    ids = set()
    for f in rule.figure_examples:
        require(f.hazard_type)
        asset(f.asset_rel_path, "figures")
        if f.verified and not all(
            (f.caption, f.source_ref, f.source_page, f.visual_cues)
        ):
            raise ValueError("核验图片须补全图注、判读要点、来源与页码或条款")
        if f.verified and rule.hazard_types and f.hazard_type not in rule.hazard_types:
            raise ValueError("图片灾种不在规则的适用范围内")
        ids.add(f.figure_id)
    for t in rule.structured_tables:
        if t.table_image_rel_path:
            asset(t.table_image_rel_path, "tables")
        if t.verified and not all((t.title, t.source_ref, t.source_page)):
            raise ValueError("核验表格须填写标题、来源与页码或条款")
        for k, v in parse_table(t.markdown_table, "markdown").items():
            setattr(t, k, v)
        ids.add(t.table_id)
    if len(ids) != len(rule.figure_examples) + len(rule.structured_tables):
        raise ValueError("同卡附件编号不能重复")
    return rule.model_dump()


def image_link(root: Path, folder: Path, link: str) -> str:
    parts = urlsplit(link)
    local = Path(unquote(parts.path))
    if (
        parts.scheme
        or parts.netloc
        or local.is_absolute()
        or ".." in local.parts
        or "\\" in link
    ):
        raise ValueError("仅接受所选目录中的本地图片")
    path = within(root, str(folder.relative_to(root) / local))
    if not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("图片缺失或大于 20 MB")
    return archive(path.read_bytes(), "figures")


def preview(
    directory: str, source_pdf: str = "", hazard_type: str = "landslide"
) -> list[dict]:
    root = Path(directory).expanduser().resolve()
    require(hazard_type)
    if not directory.strip() or not root.is_dir():
        raise ValueError("请选择有效的离线 Markdown 目录")
    drafts = []
    for file in sorted(root.rglob("*.md")):
        relative = str(file.relative_to(root))
        path = within(root, relative)
        if not path.is_file() or path.stat().st_size > 10_000_000:
            raise ValueError("单份 Markdown 不得超过 10 MB")
        raw = path.read_text(encoding="utf-8-sig")
        lines = raw.splitlines()
        tokens = MARKDOWN.parse(raw)
        source = source_pdf.strip() or file.with_suffix(".pdf").name
        current = None

        def section(title, start, relative=relative, source=source, file=file):
            return {
                "rule_id": "R-"
                + digest(relative + ":" + str(start) + ":" + source)[:16],
                "title": title or file.stem,
                "rule_text": "",
                "source_pdf": source,
                "source_section_or_page": title,
                "required_modalities": ["RGB"],
                "hazard_types": [hazard_type],
                "figure_examples": [],
                "structured_tables": [],
                "route_reviewed": False,
                "import_source": relative,
                "issues": [],
            }

        for i, token in enumerate(tokens):
            if token.type == "heading_open":
                current = section(tokens[i + 1].content, token.map[0])
                drafts.append(current)
                continue
            if current is None:
                current = section("", -1)
                drafts.append(current)
            if token.type == "table_open":
                first, last = token.map
                try:
                    data = parse_table("\n".join(lines[first:last]), "markdown")
                    current["structured_tables"].append(
                        dict(
                            table_id=f"T{first}",
                            title=current["title"],
                            source_ref=source,
                            source_page=current["source_section_or_page"],
                            verified=False,
                            **data,
                        )
                    )
                except ValueError as e:
                    current["issues"].append(f"第 {first + 1} 行 {e}")
            if token.type == "html_block":
                current["issues"].append("含 HTML、跨页或复杂版式，请对照原文手动整理")
                continue
            if token.type != "inline" or tokens[i - 1].type in (
                "heading_open",
                "th_open",
                "td_open",
            ):
                continue
            for child in token.children or []:
                if child.type == "image":
                    try:
                        link = image_link(root, file.parent, child.attrGet("src"))
                        current["figure_examples"].append(
                            {
                                "figure_id": "F"
                                + str(len(current["figure_examples"]) + 1),
                                "asset_rel_path": link,
                                "caption": child.content,
                                "visual_cues": "",
                                "modality": "RGB",
                                "hazard_type": hazard_type,
                                "source_ref": source,
                                "source_page": current["source_section_or_page"],
                                "verified": False,
                            }
                        )
                    except (OSError, ValueError) as e:
                        current["issues"].append(str(e))
                elif child.type in ("text", "code_inline"):
                    current["rule_text"] += child.content
                elif child.type in ("softbreak", "hardbreak"):
                    current["rule_text"] += "\n"
            current["rule_text"] = current["rule_text"].strip() + "\n"
    return [
        d
        for d in drafts
        if d["rule_text"].strip()
        or d["figure_examples"]
        or d["structured_tables"]
        or d["issues"]
    ]
