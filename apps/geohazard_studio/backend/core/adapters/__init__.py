import json
from itertools import islice
from pathlib import Path

import numpy as np
from affine import Affine
from PIL import Image, ImageDraw
from rasterio.errors import RasterioError
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from backend.core.quality_triage import unreadable
from backend.core.raster_engine import describe, mask, mask_path, observed, png
from backend.schemas import ImportRequest, Review, SampleRecord
from backend.settings import digest, profile, root, within, write_bytes

SCENES = {
    "Enshi_China": (3200, 1920),
    "Longchuan_China": (4992, 3968),
    "Saint_Sebastian_Brazil": (4736, 3200),
    "TeHaroto_NewZealand": (6016, 5760),
}


def decode_runs(runs: dict, shape: tuple[int, int]) -> np.ndarray:
    """按 COCO 列优先顺序还原压缩或非压缩的二值区间。"""
    if tuple(runs["size"]) != shape:
        raise ValueError("COCO 掩码尺寸与影像不符")
    encoded = runs["counts"]
    counts = []
    if isinstance(encoded, str):
        value = shift = 0
        for char in encoded:
            code = ord(char) - 48
            if not 0 <= code <= 63 or shift > 30:
                raise ValueError("COCO 压缩长度无效")
            value |= (code & 31) << shift
            shift += 5
            if not code & 32:
                if code & 16:
                    value -= 1 << shift
                counts.append(value + (counts[-2] if len(counts) >= 3 else 0))
                value = shift = 0
        if shift:
            raise ValueError("COCO 长度截断")
    else:
        counts = encoded
    if (
        any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != shape[0] * shape[1]
    ):
        raise ValueError("COCO 区间总长度不匹配")
    return (
        np.repeat(np.arange(len(counts)) % 2, counts).reshape(shape, order="F") * 255
    ).astype(np.uint8)


def create(
    source: str,
    key: str,
    split: str,
    base: Path,
    paths: dict,
    window: tuple | None = None,
    polygons: list | None = None,
    geojson: dict | None = None,
    encoded_masks: list[dict] | None = None,
) -> SampleRecord:
    files = {layer: str(within(base, path)) for layer, path in paths.items()}
    if not all(Path(p).is_file() for p in files.values()):
        raise ValueError(f"{key} 文件不完整")
    signature = [(p, Path(p).stat().st_mtime_ns) for p in files.values()]
    if encoded_masks:
        signature.append(digest(json.dumps(encoded_masks)))
    sample = SampleRecord(
        id=digest(str((source, key, window, signature, polygons, geojson)))[:20],
        key=key,
        source=source,
        split=split,
        paths=files,
        original_missing="mask" not in files
        and polygons is None
        and not encoded_masks
        and geojson is None,
        window=window,
    )
    try:
        describe(sample)
    except (RasterioError, OSError) as exc:
        return unreadable(sample, str(exc))
    except ValueError as exc:
        if "有效区为空" in str(exc) or "无有效像素" in str(exc):
            return unreadable(sample, str(exc))
        raise
    if "mask" not in files:
        im = Image.new("L", (sample.width, sample.height))
        draw = ImageDraw.Draw(im)
        for polygon in polygons or []:
            draw.polygon([tuple(point) for point in polygon], fill=255)
        pixels = np.asarray(im)
        for runs in encoded_masks or []:
            pixels = np.maximum(pixels, decode_runs(runs, pixels.shape))
        if geojson:
            if not sample.crs:
                raise ValueError("地理矢量需要带坐标的 RGB")
            geoms = [
                transform_geom("EPSG:4326", sample.crs, feature["geometry"])
                for feature in geojson["features"]
            ]
            if geoms:
                pixels = rasterize(
                    geoms,
                    out_shape=pixels.shape,
                    transform=Affine(*sample.affine),
                    default_value=255,
                    dtype="uint8",
                )
        elif sample.flip_y:
            pixels = pixels[::-1]
        write_bytes(
            mask_path(sample),
            png(np.where(observed(sample), pixels, 0).astype(np.uint8)),
        )
    try:
        sample.fraction = float(mask(sample).sum() / max(1, observed(sample).sum()))
    except (RasterioError, OSError) as exc:
        return unreadable(sample, str(exc))
    if "光学图无对比度，需核验遮挡" in sample.warnings:
        sample.review = Review(scene="evidence_insufficient")
    elif sample.fraction == 0:
        sample.review = Review(scene="negative_confusion")
    return sample


def from_list(
    source: str, split: str, positions: list[int], base: Path | None = None
) -> list[SampleRecord]:
    multi = source == "mm-dataset"
    base = base or root("MULTI_ROOT" if multi else "GDCLD_ROOT")
    index = base / (
        f"list_06/{split}.txt" if multi else f"jsonl/sample_index_{split}.jsonl"
    )
    results = []
    with index.open() as lines:
        for i, line in enumerate(islice(lines, max(positions) + 1)):
            if i not in positions:
                continue
            results.append(from_line(source, split, line, base))
    return results


def from_line(
    source: str, split: str, line: str, base: Path, allow_missing: bool = False
) -> SampleRecord:
    if source == "mm-dataset":
        key = Path(line.strip()).stem
        paths = {
            m: f"{folder}/{key}.tif"
            for m, folder in {
                "RGB": "rgb",
                "DEM": "dem",
                "InSAR": "insar_vel",
                "mask": "label",
            }.items()
        }
    else:
        row = json.loads(line)
        key = row["sample_key"]
        paths = {
            "RGB": row["cleaned_image"],
            "mask": row.get("cleaned_mask", ""),
            "valid": row["cleaned_valid_mask"],
        }
    if allow_missing and (
        not paths.get("mask") or not within(base, paths["mask"]).is_file()
    ):
        paths.pop("mask", None)
    return create(source, key, split, base, paths)


def scene(name: str, window: tuple, base: Path | None = None) -> SampleRecord:
    paths = {
        "RGB": f"{name}/img2_HR.tif",
        "Before": f"{name}/img1_HR.tif",
        "mask": f"{name}/label.tif",
    }
    return create("GVLM", name, "test", base or root("GVLM_ROOT"), paths, window)


def ingest(request: ImportRequest, base: Path | None = None) -> list[SampleRecord]:
    source = request.source
    section = slice(request.offset, request.offset + request.count)
    if source == "demo":
        if not profile:
            raise ValueError("示例仅可导入独立测试工作区")
        return (
            from_list("GDCLD", "train", [0, 1, 2])
            + from_list("GDCLD", "test", [0])
            + from_list("mm-dataset", "train", [0, 2])
            + from_list("mm-dataset", "val", [0, 1])
            + [scene(name, (*xy, 1024, 1024)) for name, xy in SCENES.items()]
        )
    if source in ("GDCLD", "mm-dataset"):
        return from_list(
            source, request.split, list(range(section.start, section.stop)), base
        )
    if source == "GVLM" and not request.index:
        return [
            scene(n, (*p, 1024, 1024), base) for n, p in list(SCENES.items())[section]
        ]
    base = base or root("IMPORT_ROOT")
    index = within(base, request.index)
    if index.suffix.lower() != ".json":
        raise ValueError("请输入导入目录内的 JSON 文件名")
    content = json.loads(index.read_text())
    folder = index.parent
    result = []
    if source == "LabelMe":
        polygons = []
        for item in content["shapes"]:
            points = item["points"]
            if item.get("shape_type") == "rectangle":
                (x, y), (u, v) = points
                points = [(x, y), (u, y), (u, v), (x, v)]
            elif item.get("shape_type", "polygon") != "polygon":
                raise ValueError("LabelMe 仅接收多边形或矩形")
            polygons.append(points)
        return [
            create(
                source,
                index.stem,
                request.split,
                folder,
                {"RGB": content["imagePath"]},
                polygons=polygons,
            )
        ]
    if source == "COCO":
        for item in content["images"][section]:
            polygons = []
            encoded_masks = []
            for ann in content["annotations"]:
                if ann["image_id"] != item["id"]:
                    continue
                if isinstance(ann["segmentation"], dict):
                    encoded_masks.append(ann["segmentation"])
                    continue
                for points in ann["segmentation"]:
                    polygons.append(list(zip(points[::2], points[1::2])))
            result.append(
                create(
                    source,
                    str(item["id"]),
                    request.split,
                    folder,
                    {"RGB": item["file_name"]},
                    polygons=polygons,
                    encoded_masks=encoded_masks,
                )
            )
    else:
        for row in content["samples"][section]:
            window = tuple(row["window"]) if "window" in row else None
            if source == "GVLM":
                result.append(scene(row["id"], window))
                continue
            geo = (
                json.loads(within(folder, row["geojson"]).read_text())
                if "geojson" in row
                else None
            )
            result.append(
                create(
                    source,
                    row["id"],
                    request.split,
                    folder,
                    row["paths"],
                    window,
                    geojson=geo,
                )
            )
    return result
