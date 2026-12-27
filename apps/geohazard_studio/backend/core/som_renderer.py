import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.core import numbering
from backend.core.hazard_taxonomy import require
from backend.core.instance_engine import extract
from backend.core.raster_engine import diverging, mask, optical, render
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, write_bytes


def clean_optical_overlay(sample: SampleRecord) -> bytes:
    """VLM 专用干净单张光学图：仅叠加极细半透明轮廓线，严禁拼图、网格、编号或图例。"""
    key = digest(
        f"clean-v5:{sample.unit_id}:{sample.mask_revision_hash}:{sample.basis_revision}:{sample.optical_sha256}"
    )
    file = WORK / "cache" / f"clean-opt-{key}.png"
    if file.exists():
        return file.read_bytes()
    else:
        pass
    base = Image.fromarray(optical(sample)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    instances = (
        numbering.targets(sample)
        if sample.mask_revision_hash
        else extract(mask(sample), "raw")
    )
    line_width = 2 if max(base.size) >= 512 else 1
    outline_rgba = (0, 230, 255, 165)
    for obj in instances:
        for part in obj.polygon:
            for ring in part:
                coords = [(float(p[0]), float(p[1])) for p in ring]
                if len(coords) >= 2:
                    draw.line(coords, fill=outline_rgba, width=line_width)
                else:
                    pass
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    stream = io.BytesIO()
    composed.save(stream, "PNG")
    raw_bytes = stream.getvalue()
    write_bytes(file, raw_bytes)
    return raw_bytes


def panel(sample: SampleRecord, scale: int = 0, *, rebuild: bool = False) -> bytes:
    color = require(sample.hazard_type)["color"]
    # 旧图沿用原缓存。断号修复后，即便掩膜不变也不能复用旧图。
    mapping = numbering.mapping(sample)
    version = "v3" if all(i == n for i, n in mapping.items()) else "v4"
    key = digest(
        f"{version}:{color}:{sample.unit_id}:{sample.mask_revision_hash}:{sample.basis_revision}:{sample.layers}:{scale}"
    )
    file = WORK / "cache" / f"som-{key}.png"
    if not rebuild and file.exists():
        return file.read_bytes()
    views = ["RGB"] + [m for m in sample.available_modalities if m != "RGB"]
    tile = 512
    cols = min(2, len(views))
    canvas = Image.new(
        "RGB", (cols * tile, ((len(views) + cols - 1) // cols) * 580), "#101c28"
    )
    try:
        label = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        label = ImageFont.load_default(size=15)
    instances = (
        numbering.targets(sample)
        if sample.mask_revision_hash
        else extract(mask(sample), "raw")
    )
    for i, view in enumerate(views):
        src = Image.open(render(sample, view, scale if view == "InSAR" else 0)).convert(
            "RGBA"
        )
        src.thumbnail((tile, tile))
        ratio = tile / max(src.size)
        size = tuple(round(k * ratio) for k in src.size)
        src = src.resize(size)
        x, y = i % cols * tile, i // cols * 580
        canvas.paste(src, (x, y), src)
        draw = ImageDraw.Draw(canvas)
        for j in range(1, 4):
            draw.line(
                (x + size[0] * j / 4, y, x + size[0] * j / 4, y + size[1]),
                fill="#88aaba",
            )
            draw.line(
                (x, y + size[1] * j / 4, x + size[0], y + size[1] * j / 4),
                fill="#88aaba",
            )

        def project(point, x=x, y=y, size=size):
            return (
                x + (point[0] + 0.5) * size[0] / sample.width,
                y + (point[1] + 0.5) * size[1] / sample.height,
            )

        for obj in instances:
            for part in obj.polygon:
                for ring in part:
                    draw.line(
                        [project((p[0] - 0.5, p[1] - 0.5)) for p in ring],
                        fill=color,
                        width=2,
                    )
            ax, ay = numbering.anchor(obj)
            draw.text(
                project((ax - 0.5, ay - 0.5)),
                str(obj.instance_id),
                font=label,
                anchor="mm",
                fill="white",
                stroke_width=2,
                stroke_fill="#0F2942",
            )
        info = sample.layers[view]
        text = view
        if info["is_quantitative"] and view == "InSAR":
            limit = scale or info["p98"]
            unit = "mm/yr" if scale else info["unit"] or "raw (unit unknown)"
            ramp = np.linspace(-1, 1, 460)[None, :].repeat(13, 0)
            canvas.paste(
                Image.fromarray(diverging(ramp, np.ones_like(ramp, bool), 1)),
                (x + 20, y + 542),
            )
            text += f"  -{limit:.4g}   /   0   /   +{limit:.4g}  {unit}"
        elif view == "DEM" and info["is_quantitative"]:
            text += "  hillshade + relative elevation"
        elif view in ("DEM", "InSAR"):
            text += "  display only"
        draw.text((x + 18, y + 518), text, font=label, fill="white")
    stream = io.BytesIO()
    canvas.save(stream, "PNG")
    write_bytes(file, stream.getvalue())
    return stream.getvalue()
