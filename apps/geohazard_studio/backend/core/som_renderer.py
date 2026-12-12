import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

from backend.core.instance_engine import extract
from backend.core.raster_engine import diverging, mask, render
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, write_bytes


def panel(sample: SampleRecord, scale: int = 0) -> bytes:
    key = digest(
        f"v2:{sample.id}:{sample.mask_revision_hash}:{sample.revision}:{sample.layers}:{scale}"
    )
    file = WORK / "cache" / f"som-{key}.png"
    if file.exists():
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
        sample.working_instances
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
                        fill={
                            "landslide": "#ff704f",
                            "debris_flow": "#ec4899",
                            "hard_negative": "#a78bfa",
                        }[obj.label],
                        width=2,
                    )
            main = max(
                (Polygon(poly[0], poly[1:]) for poly in obj.polygon),
                key=lambda p: p.area,
            )
            anchor = main.representative_point()
            draw.text(
                project((anchor.x - 0.5, anchor.y - 0.5)),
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
