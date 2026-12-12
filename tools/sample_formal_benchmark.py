"""分层抽取正式规模评测基准（默认 200 例）并导出训练集侧负样本/拒答 SFT 补充清单。"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import random
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from xiaomi_lens.rag.case_store import dhash_close, footprints_overlap
from xiaomi_lens.train.data.domain import (
    INSAR_ENCODED_UNIT,
    ROOT,
    SOURCE,
    compute_physical_stats_from_arrays,
    dhash,
    extract_physical_summary,
    footprint,
    format_physical_summary,
    jsonlines,
    write_json,
)

LOGGER = logging.getLogger(__name__)

FULL_DATASET_DIR = ROOT / "datasets/landslide_lens_full_positive_v1"
DEFAULT_OUTPUT_DIR = ROOT / "datasets/formal_benchmark_v2"
MULTIMODAL_MANIFEST_PATH = SOURCE / "multimodal-landslide-dataset/hdf5/conversion_manifest.jsonl"
MULTIMODAL_SOURCE_DIR = SOURCE / "multimodal-landslide-dataset"

REGIONS = ("Loess", "SiC", "XiZ")
TARGET_QUOTA_MATRIX: dict[str, dict[str, int]] = {
    "regular": {"Loess": 16, "SiC": 24, "XiZ": 25},
    "hidden_conflict": {"Loess": 19, "SiC": 28, "XiZ": 28},
    "negative_confusion": {"Loess": 9, "SiC": 13, "XiZ": 13},
    "evidence_insufficient": {"Loess": 6, "SiC": 10, "XiZ": 9},
}
TRAIN_SUPPLEMENT_NEG_QUOTAS: dict[str, int] = {"Loess": 45, "SiC": 75, "XiZ": 60}
TRAIN_SUPPLEMENT_ABSTAIN_QUOTAS: dict[str, int] = {"Loess": 30, "SiC": 45, "XiZ": 45}

JsonScalar = str | int | float | bool | None
JsonObject = dict[str, object]


def compute_array_fingerprints(image_array: np.ndarray) -> tuple[str, str, int]:
    """计算 5 通道整图哈希、3 通道光学哈希与光学感知 dhash。"""
    contiguous_all = np.ascontiguousarray(image_array)
    image_sha256 = hashlib.sha256(contiguous_all.tobytes()).hexdigest()
    optical_channels = np.ascontiguousarray(contiguous_all[:3])
    optical_sha256 = hashlib.sha256(optical_channels.tobytes()).hexdigest()
    rgb_array = np.moveaxis(optical_channels, 0, -1).astype(np.float32)
    rgb_min = float(rgb_array.min())
    rgb_span = max(1e-6, float(rgb_array.max() - rgb_min))
    preview_uint8 = ((rgb_array - rgb_min) / rgb_span * 255.0).astype(np.uint8)
    perceptual_hash = int(dhash(preview_uint8))
    return image_sha256, optical_sha256, perceptual_hash


def render_views_from_h5(
    image_array: np.ndarray,
    pixel_valid: np.ndarray,
    display_ranges: list[list[float]],
    sample_dir: Path,
) -> list[str]:
    """按固定显示范围将 5 通道数组渲染为 InSAR/DEM/RGB 三视图。"""
    sample_dir.mkdir(parents=True, exist_ok=True)
    view_channels = [[4, 4, 4], [3, 3, 3], [0, 1, 2]]
    relative_files: list[str] = []
    for view_index, channels in enumerate(view_channels):
        rendered_channels: list[np.ndarray] = []
        for channel_index in channels:
            low_bound, high_bound = display_ranges[channel_index]
            normalized = np.clip(
                (image_array[channel_index] - low_bound) / max(high_bound - low_bound, 1e-6),
                0.0,
                1.0,
            )
            masked = np.where(pixel_valid[channel_index], normalized, 0.0)
            rendered_channels.append((masked * 255.0).astype(np.uint8))
        output_file = sample_dir / f"view_{view_index}.png"
        Image.fromarray(np.stack(rendered_channels, axis=-1)).save(output_file)
        relative_files.append(str(output_file.relative_to(ROOT)))
    return relative_files


def compute_optical_target_contrast(
    rgb_path: Path,
    mask_path: Path,
    valid_path: Path,
) -> float:
    """计算光学目标区与有效背景区平均 RGB 欧氏色差。"""
    with Image.open(rgb_path) as rgb_image:
        rgb_float = np.asarray(rgb_image.convert("RGB"), dtype=np.float32) / 255.0
    mask_bool = np.asarray(Image.open(mask_path)) > 0
    valid_bool = np.asarray(Image.open(valid_path)) > 0
    foreground = mask_bool & valid_bool
    background = (~mask_bool) & valid_bool
    if not foreground.any() or not background.any():
        return 0.0
    else:
        return float(np.linalg.norm(rgb_float[foreground].mean(0) - rgb_float[background].mean(0)))


def render_four_panel(candidate: JsonObject, output_path: Path) -> None:
    """生成四联视觉核验图：光学 RGB、光学加真值叠加、DEM、InSAR 编码图。"""
    panel_size_px = 256
    padding_px = 12
    header_height_px = 56
    canvas_width_px = panel_size_px * 4 + padding_px * 5
    canvas_height_px = header_height_px + panel_size_px + padding_px * 2 + 22
    canvas = Image.new("RGB", (canvas_width_px, canvas_height_px), (24, 24, 28))
    drawer = ImageDraw.Draw(canvas)

    images = candidate["images"]
    assert isinstance(images, list) and len(images) >= 3
    insar_image = (
        Image.open(ROOT / str(images[0]))
        .convert("RGB")
        .resize((panel_size_px, panel_size_px), Image.Resampling.NEAREST)
    )
    dem_image = (
        Image.open(ROOT / str(images[1]))
        .convert("RGB")
        .resize((panel_size_px, panel_size_px), Image.Resampling.NEAREST)
    )
    rgb_image = (
        Image.open(ROOT / str(images[2]))
        .convert("RGB")
        .resize((panel_size_px, panel_size_px), Image.Resampling.NEAREST)
    )
    mask_image = Image.open(ROOT / str(candidate["mask"])).resize(
        (panel_size_px, panel_size_px), Image.Resampling.NEAREST
    )
    mask_bool = np.asarray(mask_image) > 0
    overlay_array = np.asarray(rgb_image).copy()
    should_abstain = bool(candidate.get("should_abstain", False))
    if mask_bool.any() and not should_abstain:
        overlay_array[mask_bool] = (
            overlay_array[mask_bool].astype(np.float32) * 0.55
            + np.array([255, 50, 40], dtype=np.float32) * 0.45
        ).astype(np.uint8)
    else:
        pass
    overlay_image = Image.fromarray(overlay_array)
    overlay_drawer = ImageDraw.Draw(overlay_image)
    if mask_bool.any() and not should_abstain:
        ys, xs = np.where(mask_bool)
        overlay_drawer.rectangle(
            [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            outline=(255, 230, 0),
            width=2,
        )
    elif should_abstain:
        overlay_drawer.rectangle(
            [4, 4, panel_size_px - 5, panel_size_px - 5],
            outline=(255, 165, 0),
            width=3,
        )
        overlay_drawer.text((12, 12), "ABSTAIN (INSUFFICIENT)", fill=(255, 210, 60))
    else:
        overlay_drawer.text((12, 12), "NEGATIVE (NO MASK)", fill=(120, 255, 140))

    stats = candidate["physical_stats"]
    assert isinstance(stats, dict)
    header_line_one = (
        f"ID: {candidate['id']} | Region: {candidate['region_id']} | "
        f"Candidate: {candidate['scene_type']} | Neg={candidate['is_negative']} | Abstain={should_abstain}"
    )
    header_line_two = (
        f"OptValid={float(stats['optical_valid_ratio']):.2f} OptStd={float(stats['optical_contrast_std']):.3f} | "
        f"Slope={float(stats['mean_slope_deg']):.1f}deg(P90={float(stats['p90_slope_deg']):.1f}) "
        f"Relief={float(stats['relief_m']):.0f}m | "
        f"InSAR Valid={float(stats['insar_valid_ratio']):.2f} P95Dev={float(stats['p95_abs_los_deviation']):.1f} "
        f"Noise={float(stats['insar_noise_ratio']):.2f} ({stats['insar_signal_quality']})"
    )
    drawer.text((padding_px, 10), header_line_one, fill=(245, 245, 245))
    drawer.text((padding_px, 30), header_line_two, fill=(185, 215, 255))

    panels = [
        (rgb_image, "1. Optical RGB"),
        (overlay_image, "2. Optical + GT Mask"),
        (dem_image, "3. Copernicus DEM"),
        (insar_image, "4. InSAR Encoded (0-255)"),
    ]
    for panel_index, (panel_image, panel_title) in enumerate(panels):
        offset_x = padding_px + panel_index * (panel_size_px + padding_px)
        offset_y = header_height_px
        canvas.paste(panel_image, (offset_x, offset_y))
        drawer.text((offset_x + 4, offset_y + panel_size_px + 4), panel_title, fill=(220, 220, 220))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def build_negative_record(
    manifest_row: JsonObject,
    display_ranges: list[list[float]],
    samples_root_dir: Path,
    split_name: str,
) -> JsonObject:
    """从原始无滑坡负样本构建三视图、零掩码、物理摘要与完整防泄漏指纹。"""
    sample_id = str(manifest_row["sample_key"])
    sample_dir = samples_root_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    source_h5_path = MULTIMODAL_SOURCE_DIR / str(manifest_row["image_hdf5"])
    with h5py.File(source_h5_path, "r") as h5_file:
        image_array = h5_file["image"][:].astype(np.float32)
        if "pixel_valid" in h5_file:
            pixel_valid = h5_file["pixel_valid"][:].astype(bool)
        else:
            pixel_valid = np.ones(image_array.shape, dtype=bool)
        geotransform_attr = h5_file.attrs.get("geotransform")
        if geotransform_attr is not None:
            geotransform_list = [float(value) for value in geotransform_attr]
        else:
            raw_gt = manifest_row.get("geotransform")
            geotransform_list = [float(value) for value in raw_gt] if isinstance(raw_gt, list) else None

    target_h5_path = sample_dir / "image.h5"
    with h5py.File(target_h5_path, "w") as out_h5:
        out_h5.create_dataset("image", data=image_array)
        out_h5.create_dataset("pixel_valid", data=pixel_valid.astype(np.uint8))
        out_h5.create_dataset("channel_valid", data=np.ones((5,), dtype=np.uint8))
        if geotransform_list is not None:
            out_h5.attrs["geotransform"] = np.asarray(geotransform_list, dtype=np.float64)
        else:
            pass

    view_files = render_views_from_h5(image_array, pixel_valid, display_ranges, sample_dir)
    height_px, width_px = int(image_array.shape[1]), int(image_array.shape[2])
    optical_valid_mask = pixel_valid[:3].all(0)
    Image.fromarray(np.zeros((height_px, width_px), dtype=np.uint8)).save(sample_dir / "mask.png")
    Image.fromarray(optical_valid_mask.astype(np.uint8) * 255).save(sample_dir / "valid.png")

    image_sha256, optical_sha256, perceptual_hash = compute_array_fingerprints(image_array)
    stats = compute_physical_stats_from_arrays(
        np.moveaxis(image_array[:3], 0, -1),
        dem=image_array[3],
        insar=image_array[4],
        optical_valid=optical_valid_mask,
        dem_valid=pixel_valid[3],
        insar_valid=pixel_valid[4],
        geotransform=geotransform_list,
        insar_unit=INSAR_ENCODED_UNIT,
    )
    summary = format_physical_summary(stats)
    structured_answer = (
        "[形态部位] 光学与地形影像中未见明显滑坡后壁陡坎、裸露滑体或连续堆积形态。\n"
        "[周边环境] 周边未见明显与滑坡相关的承灾体异常或受分辨率限制无法辨认。\n"
        f"[证据依据] DEM平均坡度约{stats['mean_slope_deg']:.1f}度、高差约{stats['relief_m']:.0f}米，"
        f"InSAR信号质量为{stats['insar_signal_quality']}，结合光学地表形态未发现确凿滑坡证据。\n"
        "[判断状态] 可判断：未检测到滑坡\n"
        "[定位区域] 无"
    )
    return {
        "id": sample_id,
        "source_sample_id": sample_id,
        "split": split_name,
        "upstream_split": str(manifest_row.get("split", "val")),
        "region_id": str(manifest_row["region"]),
        "scene_type": "negative_confusion",
        "is_negative": True,
        "should_abstain": False,
        "abstain_reason": "",
        "degradation_mode": "none",
        "images": view_files,
        "mask": str((sample_dir / "mask.png").relative_to(ROOT)),
        "valid": str((sample_dir / "valid.png").relative_to(ROOT)),
        "raw_h5": str(target_h5_path.relative_to(ROOT)),
        "height": height_px,
        "width": width_px,
        "positive_pixels": 0,
        "valid_pixels": int(optical_valid_mask.sum()),
        "footprint": footprint(manifest_row),
        "image_sha256": image_sha256,
        "optical_sha256": optical_sha256,
        "dhash": perceptual_hash,
        "original_answer": "未检测到滑坡区域。",
        "answer": structured_answer,
        "physical_stats": stats,
        "physical_summary": summary,
    }


def build_degraded_abstain_record(
    source_row: JsonObject,
    display_ranges: list[list[float]],
    samples_root_dir: Path,
    rng: random.Random,
    new_id: str,
    split_name: str,
    degradation_mode: str,
) -> JsonObject:
    """构造可控极端遮挡与失相干退化样本，用于拒答能力评测或训练补充。"""
    raw_files = source_row["raw_files"]
    assert isinstance(raw_files, dict)
    h5_source_path = ROOT / str(raw_files["image_hdf5"])
    with h5py.File(h5_source_path, "r") as h5_file:
        image_array = h5_file["image"][:].astype(np.float32)
        if "pixel_valid" in h5_file:
            pixel_valid = h5_file["pixel_valid"][:].astype(bool)
        else:
            pixel_valid = np.ones(image_array.shape, dtype=bool)
        geotransform_attr = h5_file.attrs.get("geotransform")
        if geotransform_attr is not None:
            geotransform_list = [float(value) for value in geotransform_attr]
        else:
            source_rec = source_row.get("source_record")
            raw_gt = source_rec.get("geotransform") if isinstance(source_rec, dict) else None
            geotransform_list = [float(value) for value in raw_gt] if isinstance(raw_gt, list) else None

    height_px, width_px = int(image_array.shape[1]), int(image_array.shape[2])
    np_rng = np.random.default_rng(rng.randint(1, 10**9))
    yy, xx = np.mgrid[0:height_px, 0:width_px]

    if degradation_mode == "controlled_low_coverage_and_insar_dropout":
        # 全通道大面积条带+随机缺失，使全通道有效覆盖率低于 30% 且 InSAR 低覆盖。
        band_start = rng.randint(0, max(1, width_px // 4))
        band_end = min(width_px, band_start + int(width_px * rng.uniform(0.62, 0.76)))
        stripe_invalid = (xx >= band_start) & (xx <= band_end)
        optical_keep = (~stripe_invalid) & (np_rng.random((height_px, width_px)) > 0.35)
        for channel_index in range(3):
            valid_values = image_array[channel_index][pixel_valid[channel_index]]
            median_value = float(np.median(valid_values)) if valid_values.size > 0 else 1000.0
            image_array[channel_index] = np.where(
                optical_keep,
                median_value + 0.04 * (image_array[channel_index] - median_value),
                0.0,
            )
            pixel_valid[channel_index] = pixel_valid[channel_index] & optical_keep
        insar_keep = (~stripe_invalid) & (np_rng.random((height_px, width_px)) > 0.55)
        noise_array = np_rng.uniform(0.0, 255.0, size=(height_px, width_px)).astype(np.float32)
        image_array[4] = np.where(insar_keep, noise_array, 0.0)
        pixel_valid[4] = pixel_valid[4] & insar_keep
    else:
        center_x = rng.uniform(0.25, 0.75) * width_px
        center_y = rng.uniform(0.25, 0.75) * height_px
        cloud_mask = ((xx - center_x) ** 2 + (yy - center_y) ** 2) <= (
            0.58 * min(height_px, width_px)
        ) ** 2
        optical_keep = (~cloud_mask) & (np_rng.random((height_px, width_px)) > 0.35)
        for channel_index in range(3):
            valid_values = image_array[channel_index][pixel_valid[channel_index]]
            median_value = float(np.median(valid_values)) if valid_values.size > 0 else 1000.0
            image_array[channel_index] = np.where(
                optical_keep,
                median_value + 0.05 * (image_array[channel_index] - median_value),
                0.0,
            )
            pixel_valid[channel_index] = pixel_valid[channel_index] & optical_keep
        insar_keep = np_rng.random((height_px, width_px)) > 0.65
        noise_array = np_rng.uniform(0.0, 255.0, size=(height_px, width_px)).astype(np.float32)
        image_array[4] = np.where(insar_keep, noise_array, 0.0)
        pixel_valid[4] = pixel_valid[4] & insar_keep

    sample_dir = samples_root_dir / new_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    target_h5_path = sample_dir / "image.h5"
    with h5py.File(target_h5_path, "w") as out_h5:
        out_h5.create_dataset("image", data=image_array)
        out_h5.create_dataset("pixel_valid", data=pixel_valid.astype(np.uint8))
        out_h5.create_dataset("channel_valid", data=np.ones((5,), dtype=np.uint8))
        if geotransform_list is not None:
            out_h5.attrs["geotransform"] = np.asarray(geotransform_list, dtype=np.float64)
        else:
            pass

    view_files = render_views_from_h5(image_array, pixel_valid, display_ranges, sample_dir)
    if split_name == "train":
        mask_array = np.zeros((height_px, width_px), dtype=np.uint8)
    else:
        mask_array = np.asarray(Image.open(ROOT / str(source_row["mask"])))
    optical_valid_mask = pixel_valid[:3].all(0)
    Image.fromarray(mask_array).save(sample_dir / "mask.png")
    Image.fromarray(optical_valid_mask.astype(np.uint8) * 255).save(sample_dir / "valid.png")

    image_sha256, optical_sha256, perceptual_hash = compute_array_fingerprints(image_array)
    stats = compute_physical_stats_from_arrays(
        np.moveaxis(image_array[:3], 0, -1),
        dem=image_array[3],
        insar=image_array[4],
        optical_valid=optical_valid_mask,
        dem_valid=pixel_valid[3],
        insar_valid=pixel_valid[4],
        geotransform=geotransform_list,
        insar_unit=INSAR_ENCODED_UNIT,
    )
    summary = format_physical_summary(stats)
    abstain_reason = (
        f"光学影像存在大面积遮挡/低有效覆盖（有效像元占比约{stats['optical_valid_ratio'] * 100:.1f}%），"
        f"同时InSAR严重失相干或低覆盖（有效覆盖约{stats['insar_valid_ratio'] * 100:.1f}%、"
        f"高频噪点比{stats['insar_noise_ratio']:.2f}），无法可靠判别滑坡区域与周边环境"
    )
    structured_answer = (
        "[形态部位] 光学影像受大面积遮挡且有效像元覆盖极低，无法可靠判定滑坡形态与边界。\n"
        "[周边环境] 光学影像严重遮挡，无法辨认周边地物与人工设施。\n"
        f"[证据依据] 光学有效覆盖约{stats['optical_valid_ratio'] * 100:.1f}%且对比度极低，"
        f"InSAR有效覆盖约{stats['insar_valid_ratio'] * 100:.1f}%且失相干噪点显著，仅DEM有效，证据严重不足。\n"
        "[判断状态] 无法判断（证据不足）\n"
        "[定位区域] 无"
    )
    source_record = source_row["source_record"]
    assert isinstance(source_record, dict)
    return {
        "id": new_id,
        "source_sample_id": str(source_row["id"]),
        "split": split_name,
        "region_id": str(source_record["region"]),
        "scene_type": "evidence_insufficient",
        "is_negative": False,
        "should_abstain": True,
        "abstain_reason": abstain_reason,
        "degradation_mode": degradation_mode,
        "images": view_files,
        "mask": str((sample_dir / "mask.png").relative_to(ROOT)),
        "valid": str((sample_dir / "valid.png").relative_to(ROOT)),
        "raw_h5": str(target_h5_path.relative_to(ROOT)),
        "height": height_px,
        "width": width_px,
        "positive_pixels": 0 if split_name == "train" else int((mask_array > 0).sum()),
        "valid_pixels": int(optical_valid_mask.sum()),
        "footprint": source_row.get("footprint"),
        "image_sha256": image_sha256,
        "optical_sha256": optical_sha256,
        "dhash": perceptual_hash,
        "original_answer": str(source_row.get("answer", "")),
        "answer": structured_answer,
        "physical_stats": stats,
        "physical_summary": summary,
    }


def cluster_negative_rows(
    negative_rows: list[JsonObject],
    buffer_deg: float,
) -> list[list[JsonObject]]:
    """将无滑坡负样本按安全缓冲外接框聚类为互不重叠的空间连通簇。"""
    count = len(negative_rows)
    parent = list(range(count))
    footprints_list = [footprint(row) for row in negative_rows]

    def find_root(node_index: int) -> int:
        current = node_index
        while parent[current] != current:
            parent[current] = parent[parent[current]]
            current = parent[current]
        return current

    for i in range(count):
        region_i = str(negative_rows[i]["region"])
        fp_i = footprints_list[i]
        for j in range(i + 1, count):
            if region_i != str(negative_rows[j]["region"]):
                continue
            else:
                pass
            if footprints_overlap(fp_i, footprints_list[j], buffer_deg=buffer_deg):
                root_i = find_root(i)
                root_j = find_root(j)
                if root_i != root_j:
                    parent[root_i] = root_j
                else:
                    pass
            else:
                pass

    grouped: dict[int, list[JsonObject]] = collections.defaultdict(list)
    for index, row in enumerate(negative_rows):
        grouped[find_root(index)].append(row)
    return list(grouped.values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="分层抽取 200 例正式基准并导出训练负/拒答补充切片")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pilot-benchmark", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--buffer-deg", type=float, default=0.002)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    buffer_deg = float(args.buffer_deg)

    display_ranges: list[list[float]] = json.loads(
        (FULL_DATASET_DIR / "display_ranges.json").read_text(encoding="utf-8")
    )["multimodal-landslide-dataset"]

    train_rows = [
        row
        for row in jsonlines(FULL_DATASET_DIR / "train.jsonl")
        if row["source"] == "multimodal-landslide-dataset"
    ]
    val_rows = [
        row
        for row in jsonlines(FULL_DATASET_DIR / "val.jsonl")
        if row["source"] == "multimodal-landslide-dataset"
    ]
    test_rows = [
        row
        for row in jsonlines(FULL_DATASET_DIR / "test.jsonl")
        if row["source"] == "multimodal-landslide-dataset"
    ]

    train_ids = {str(row["id"]) for row in train_rows}
    train_image_hashes = {str(row["image_sha256"]) for row in train_rows if row.get("image_sha256")}
    train_optical_hashes = {
        str(row["optical_sha256"]) for row in train_rows if row.get("optical_sha256")
    }
    train_dhashes = [int(row["dhash"]) for row in train_rows if row.get("dhash") is not None]
    train_footprints = [row["footprint"] for row in train_rows if row.get("footprint")]
    all_positive_footprints = [
        row["footprint"] for row in (train_rows + val_rows + test_rows) if row.get("footprint")
    ]

    # 仅保留在安全缓冲区内与训练集完全隔离的多模态测试正样本。
    isolated_test_rows: list[JsonObject] = []
    excluded_near_train = 0
    for row in test_rows:
        row_fp = row.get("footprint")
        row_dhash = int(row["dhash"]) if row.get("dhash") is not None else None
        if (
            str(row["id"]) in train_ids
            or str(row.get("image_sha256", "")) in train_image_hashes
            or str(row.get("optical_sha256", "")) in train_optical_hashes
            or any(dhash_close(row_dhash, train_dh, threshold=2) for train_dh in train_dhashes)
            or any(footprints_overlap(row_fp, train_fp, buffer_deg=buffer_deg) for train_fp in train_footprints)
        ):
            excluded_near_train += 1
            continue
        else:
            isolated_test_rows.append(row)
    LOGGER.info(
        f"多模态测试正样本 {len(test_rows)} 条，安全缓冲 {buffer_deg} 度下隔离保留 {len(isolated_test_rows)} 条（剔除近邻 {excluded_near_train} 条）"
    )

    test_by_id = {str(row["id"]): row for row in isolated_test_rows}
    enriched_test: list[JsonObject] = []
    enriched_by_id: dict[str, JsonObject] = {}
    for row in isolated_test_rows:
        stats, summary = extract_physical_summary(row)
        pos_ratio = float(row["positive_pixels"]) / max(1, int(row["valid_pixels"]))
        images = row["images"]
        contrast = compute_optical_target_contrast(
            ROOT / str(images[-1]), ROOT / str(row["mask"]), ROOT / str(row["valid"])
        )
        enriched_entry: JsonObject = {
            "id": str(row["id"]),
            "source_sample_id": str(row["id"]),
            "region_id": str(row["source_record"]["region"]),
            "pos_ratio": pos_ratio,
            "target_contrast": contrast,
            "row": row,
            "physical_stats": stats,
            "physical_summary": summary,
        }
        enriched_test.append(enriched_entry)
        enriched_by_id[str(row["id"])] = enriched_entry

    pilot_samples: list[JsonObject] = []
    if args.pilot_benchmark is not None and args.pilot_benchmark.exists():
        pilot_payload = json.loads(args.pilot_benchmark.read_text(encoding="utf-8"))
        pilot_samples = list(pilot_payload["samples"])
    else:
        pass

    manifest_rows = jsonlines(MULTIMODAL_MANIFEST_PATH)
    manifest_neg_by_id = {
        str(row["sample_key"]): row
        for row in manifest_rows
        if int(row.get("positive_pixel_count", 0)) == 0
    }

    # 构建孤立真实负样本池并按空间连通簇切分测试簇与训练簇。
    isolated_neg_rows: list[JsonObject] = []
    for mrow in manifest_neg_by_id.values():
        fp = footprint(mrow)
        if fp is None:
            continue
        else:
            pass
        if any(
            footprints_overlap(fp, pos_fp, buffer_deg=buffer_deg)
            for pos_fp in all_positive_footprints
        ):
            continue
        else:
            isolated_neg_rows.append(mrow)

    neg_clusters = cluster_negative_rows(isolated_neg_rows, buffer_deg=buffer_deg)
    pilot_neg_ids = {
        str(sample["id"])
        for sample in pilot_samples
        if str(sample["scene_type"]) == "negative_confusion"
    }

    test_neg_manifest_rows: list[JsonObject] = []
    train_neg_manifest_rows: list[JsonObject] = []
    neg_counts_by_region: dict[str, int] = {region: 0 for region in REGIONS}
    test_neg_clusters: list[list[JsonObject]] = []
    remaining_neg_clusters_by_region: dict[str, list[list[JsonObject]]] = collections.defaultdict(list)

    for cluster in neg_clusters:
        cluster_ids = {str(item["sample_key"]) for item in cluster}
        cluster_region = str(cluster[0]["region"])
        if cluster_ids & pilot_neg_ids:
            test_neg_clusters.append(cluster)
            for item in cluster:
                if str(item["sample_key"]) in pilot_neg_ids:
                    test_neg_manifest_rows.append(item)
                    neg_counts_by_region[cluster_region] += 1
                else:
                    pass
        else:
            remaining_neg_clusters_by_region[cluster_region].append(cluster)

    for region in REGIONS:
        region_clusters = remaining_neg_clusters_by_region[region]
        rng.shuffle(region_clusters)
        target_count = TARGET_QUOTA_MATRIX["negative_confusion"][region]
        for cluster in region_clusters:
            if neg_counts_by_region[region] < target_count:
                test_neg_clusters.append(cluster)
                # 每个测试负样本簇抽 1 条作为测试样本，同簇其余样本丢弃以防近邻重复。
                test_neg_manifest_rows.append(cluster[0])
                neg_counts_by_region[region] += 1
            else:
                train_neg_manifest_rows.extend(cluster)

    for region in REGIONS:
        assert (
            neg_counts_by_region[region] == TARGET_QUOTA_MATRIX["negative_confusion"][region]
        ), f"负样本配额不足: {region} {neg_counts_by_region[region]}"

    used_test_source_ids: set[str] = set()
    candidates: list[JsonObject] = []
    counts_by_scene_region: dict[tuple[str, str], int] = collections.Counter()

    # 1. 优先锚定试点 40 例（保持与第一阶段连续性并直接复用其视觉校准缓存）。
    pilot_abstain_counter = 0
    for sample in pilot_samples:
        scene_type = str(sample["scene_type"])
        region_id = str(sample["region_id"])
        source_id = str(sample.get("source_sample_id", sample["id"]))
        if scene_type in ("regular", "hidden_conflict"):
            if source_id not in enriched_by_id:
                raise ValueError(f"试点样本 {source_id} 未通过安全缓冲检查")
            else:
                pass
            enriched = enriched_by_id[source_id]
            row = enriched["row"]
            used_test_source_ids.add(source_id)
            counts_by_scene_region[(scene_type, region_id)] += 1
            candidates.append(
                {
                    "id": str(row["id"]),
                    "source_sample_id": str(row["id"]),
                    "region_id": region_id,
                    "scene_type": scene_type,
                    "is_negative": False,
                    "should_abstain": False,
                    "abstain_reason": "",
                    "degradation_mode": "none",
                    "images": row["images"],
                    "mask": row["mask"],
                    "valid": row["valid"],
                    "raw_h5": row["raw_files"]["image_hdf5"],
                    "footprint": row.get("footprint"),
                    "image_sha256": str(row.get("image_sha256", "")),
                    "optical_sha256": str(row.get("optical_sha256", "")),
                    "dhash": row.get("dhash"),
                    "original_answer": str(row.get("answer", "")),
                    "physical_stats": enriched["physical_stats"],
                    "physical_summary": enriched["physical_summary"],
                    "from_pilot": True,
                }
            )
        elif scene_type == "evidence_insufficient":
            if source_id not in test_by_id:
                raise ValueError(f"试点拒答源样本 {source_id} 未通过安全缓冲检查")
            else:
                pass
            pilot_abstain_counter += 1
            used_test_source_ids.add(source_id)
            counts_by_scene_region[(scene_type, region_id)] += 1
            # 复用试点已有退化文件但补算完整哈希指纹。
            pilot_h5 = ROOT / str(sample["raw_h5"])
            with h5py.File(pilot_h5, "r") as h5_file:
                pilot_img_arr = h5_file["image"][:].astype(np.float32)
            img_sha, opt_sha, dh = compute_array_fingerprints(pilot_img_arr)
            stats, summary = extract_physical_summary(sample)
            candidates.append(
                {
                    "id": str(sample["id"]),
                    "source_sample_id": source_id,
                    "region_id": region_id,
                    "scene_type": "evidence_insufficient",
                    "is_negative": False,
                    "should_abstain": True,
                    "abstain_reason": str(sample.get("abstain_reason", "")),
                    "degradation_mode": str(
                        sample.get("degradation_mode", "controlled_cloud_and_insar_decorrelation")
                    ),
                    "images": sample["images"],
                    "mask": sample["mask"],
                    "valid": sample["valid"],
                    "raw_h5": sample["raw_h5"],
                    "footprint": sample.get("footprint"),
                    "image_sha256": img_sha,
                    "optical_sha256": opt_sha,
                    "dhash": dh,
                    "original_answer": "",
                    "physical_stats": stats,
                    "physical_summary": summary,
                    "from_pilot": True,
                }
            )
        else:
            pass

    # 2. 按三区配额补抽 regular 与 hidden_conflict 正样本。
    regular_pool = [
        entry
        for entry in enriched_test
        if str(entry["id"]) not in used_test_source_ids
        and 0.03 <= float(entry["pos_ratio"]) <= 0.45
        and float(entry["target_contrast"]) >= 0.14
        and str(entry["physical_stats"]["insar_signal_quality"]) in ("normal", "weak_flat")
    ]
    hidden_pool = [
        entry
        for entry in enriched_test
        if str(entry["id"]) not in used_test_source_ids
        and (
            float(entry["pos_ratio"]) < 0.025
            or float(entry["target_contrast"]) < 0.10
            or str(entry["physical_stats"]["insar_signal_quality"])
            in ("noisy_or_decorrelated", "low_coverage")
            or (
                float(entry["physical_stats"]["mean_slope_deg"]) >= 20.0
                and float(entry["physical_stats"]["p95_abs_los_deviation"]) < 5.0
            )
        )
    ]

    for region in REGIONS:
        needed_reg = TARGET_QUOTA_MATRIX["regular"][region] - counts_by_scene_region[("regular", region)]
        reg_candidates = [
            entry
            for entry in regular_pool
            if str(entry["region_id"]) == region and str(entry["id"]) not in used_test_source_ids
        ]
        rng.shuffle(reg_candidates)
        picked_reg = reg_candidates[:needed_reg]
        if len(picked_reg) < needed_reg:
            fallback_reg = [
                entry
                for entry in enriched_test
                if str(entry["region_id"]) == region
                and str(entry["id"]) not in used_test_source_ids
                and entry not in picked_reg
                and float(entry["pos_ratio"]) >= 0.025
            ]
            fallback_reg.sort(
                key=lambda item: (-float(item["target_contrast"]), -float(item["pos_ratio"]))
            )
            picked_reg.extend(fallback_reg[: needed_reg - len(picked_reg)])
        else:
            pass
        assert len(picked_reg) == needed_reg, f"regular 样本不足: {region} {len(picked_reg)}/{needed_reg}"
        for entry in picked_reg:
            row = entry["row"]
            used_test_source_ids.add(str(entry["id"]))
            counts_by_scene_region[("regular", region)] += 1
            candidates.append(
                {
                    "id": str(row["id"]),
                    "source_sample_id": str(row["id"]),
                    "region_id": region,
                    "scene_type": "regular",
                    "is_negative": False,
                    "should_abstain": False,
                    "abstain_reason": "",
                    "degradation_mode": "none",
                    "images": row["images"],
                    "mask": row["mask"],
                    "valid": row["valid"],
                    "raw_h5": row["raw_files"]["image_hdf5"],
                    "footprint": row.get("footprint"),
                    "image_sha256": str(row.get("image_sha256", "")),
                    "optical_sha256": str(row.get("optical_sha256", "")),
                    "dhash": row.get("dhash"),
                    "original_answer": str(row.get("answer", "")),
                    "physical_stats": entry["physical_stats"],
                    "physical_summary": entry["physical_summary"],
                    "from_pilot": False,
                }
            )

    for region in REGIONS:
        needed_hid = (
            TARGET_QUOTA_MATRIX["hidden_conflict"][region]
            - counts_by_scene_region[("hidden_conflict", region)]
        )
        hid_candidates = [
            entry
            for entry in hidden_pool
            if str(entry["region_id"]) == region and str(entry["id"]) not in used_test_source_ids
        ]
        rng.shuffle(hid_candidates)
        picked_hid = hid_candidates[:needed_hid]
        if len(picked_hid) < needed_hid:
            fallback_hid = [
                entry
                for entry in enriched_test
                if str(entry["region_id"]) == region
                and str(entry["id"]) not in used_test_source_ids
                and entry not in picked_hid
            ]
            fallback_hid.sort(key=lambda item: (float(item["target_contrast"]), float(item["pos_ratio"])))
            picked_hid.extend(fallback_hid[: needed_hid - len(picked_hid)])
        else:
            pass
        assert len(picked_hid) == needed_hid, f"hidden_conflict 样本不足: {region}"
        for entry in picked_hid:
            row = entry["row"]
            used_test_source_ids.add(str(entry["id"]))
            counts_by_scene_region[("hidden_conflict", region)] += 1
            candidates.append(
                {
                    "id": str(row["id"]),
                    "source_sample_id": str(row["id"]),
                    "region_id": region,
                    "scene_type": "hidden_conflict",
                    "is_negative": False,
                    "should_abstain": False,
                    "abstain_reason": "",
                    "degradation_mode": "none",
                    "images": row["images"],
                    "mask": row["mask"],
                    "valid": row["valid"],
                    "raw_h5": row["raw_files"]["image_hdf5"],
                    "footprint": row.get("footprint"),
                    "image_sha256": str(row.get("image_sha256", "")),
                    "optical_sha256": str(row.get("optical_sha256", "")),
                    "dhash": row.get("dhash"),
                    "original_answer": str(row.get("answer", "")),
                    "physical_stats": entry["physical_stats"],
                    "physical_summary": entry["physical_summary"],
                    "from_pilot": False,
                }
            )

    # 3. 构建 35 例测试真实负样本（含试点 5 例，全部补算完整哈希指纹）。
    test_samples_dir = out_dir / "samples"
    for mrow in test_neg_manifest_rows:
        neg_record = build_negative_record(
            mrow, display_ranges, test_samples_dir, split_name="test"
        )
        neg_record["from_pilot"] = str(mrow["sample_key"]) in pilot_neg_ids
        candidates.append(neg_record)

    # 4. 从剩余未使用测试正样本中按配额构造 20 例新增可控退化拒答样本（连同试点 5 例共 25 例）。
    degradation_modes = (
        "controlled_cloud_and_insar_decorrelation",
        "controlled_low_coverage_and_insar_dropout",
    )
    abstain_index = pilot_abstain_counter
    for region in REGIONS:
        needed_abs = (
            TARGET_QUOTA_MATRIX["evidence_insufficient"][region]
            - counts_by_scene_region[("evidence_insufficient", region)]
        )
        abstain_pool = [
            entry
            for entry in enriched_test
            if str(entry["region_id"]) == region and str(entry["id"]) not in used_test_source_ids
        ]
        rng.shuffle(abstain_pool)
        assert len(abstain_pool) >= needed_abs, f"拒答候选不足: {region}"
        for entry in abstain_pool[:needed_abs]:
            abstain_index += 1
            used_test_source_ids.add(str(entry["id"]))
            counts_by_scene_region[("evidence_insufficient", region)] += 1
            mode = degradation_modes[abstain_index % len(degradation_modes)]
            degraded = build_degraded_abstain_record(
                entry["row"],
                display_ranges,
                test_samples_dir,
                rng,
                new_id=f"abstain_{abstain_index:02d}_{entry['id']}",
                split_name="test",
                degradation_mode=mode,
            )
            degraded["from_pilot"] = False
            candidates.append(degraded)

    # 5. 生成四联核验图与物理统计缓存。
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    phys_cache: dict[str, JsonObject] = {}
    for candidate in candidates:
        panel_path = panels_dir / f"{candidate['id']}_panel.png"
        render_four_panel(candidate, panel_path)
        candidate["panel_image"] = str(panel_path.relative_to(ROOT))
        phys_cache[str(candidate["id"])] = {
            "id": str(candidate["id"]),
            "region_id": str(candidate["region_id"]),
            "scene_type": str(candidate["scene_type"]),
            "physical_stats": candidate["physical_stats"],
            "physical_summary": candidate["physical_summary"],
        }

    # 收集正式基准所有五重指纹，用于过滤训练负样本池与 SFT 补充切片。
    benchmark_ids = {str(c["id"]) for c in candidates} | {
        str(c["source_sample_id"]) for c in candidates
    }
    benchmark_image_hashes = {str(c["image_sha256"]) for c in candidates if c.get("image_sha256")}
    benchmark_optical_hashes = {
        str(c["optical_sha256"]) for c in candidates if c.get("optical_sha256")
    }
    benchmark_dhashes = [int(c["dhash"]) for c in candidates if c.get("dhash") is not None]
    benchmark_footprints = [c["footprint"] for c in candidates if c.get("footprint")]

    # 6. 构建训练侧负样本池（空间簇完全独立）并导出 SFT 补充切片。
    train_samples_dir = out_dir / "train_supplement_samples"
    train_neg_by_region: dict[str, list[JsonObject]] = collections.defaultdict(list)
    for mrow in train_neg_manifest_rows:
        train_neg_by_region[str(mrow["region"])].append(mrow)

    train_neg_pool_records: list[JsonObject] = []
    sft_supplement_records: list[JsonObject] = []
    for region in REGIONS:
        region_pool = train_neg_by_region[region]
        rng.shuffle(region_pool)
        # 既覆盖 SFT 配额，也预留足够数量给案例原型库挑选。
        build_limit = min(len(region_pool), TRAIN_SUPPLEMENT_NEG_QUOTAS[region] + 20)
        built_for_region = 0
        for mrow in region_pool:
            if built_for_region >= build_limit:
                break
            else:
                pass
            record = build_negative_record(
                mrow, display_ranges, train_samples_dir, split_name="train"
            )
            rec_dhash = int(record["dhash"]) if record.get("dhash") is not None else None
            if (
                str(record["id"]) in benchmark_ids
                or str(record["image_sha256"]) in benchmark_image_hashes
                or str(record["optical_sha256"]) in benchmark_optical_hashes
                or any(dhash_close(rec_dhash, b_dh, threshold=2) for b_dh in benchmark_dhashes)
                or any(
                    footprints_overlap(record["footprint"], b_fp, buffer_deg=buffer_deg)
                    for b_fp in benchmark_footprints
                )
            ):
                continue
            else:
                train_neg_pool_records.append(record)
                if built_for_region < TRAIN_SUPPLEMENT_NEG_QUOTAS[region]:
                    sft_supplement_records.append(record)
                else:
                    pass
                built_for_region += 1

    # 7. 从 train.jsonl 正样本构造训练侧拒答补充切片（120 条，严格仅来自训练集）。
    train_by_region: dict[str, list[JsonObject]] = collections.defaultdict(list)
    for row in train_rows:
        train_by_region[str(row["source_record"]["region"])].append(row)

    train_abstain_index = 0
    for region in REGIONS:
        region_train = list(train_by_region[region])
        rng.shuffle(region_train)
        target_abstain = TRAIN_SUPPLEMENT_ABSTAIN_QUOTAS[region]
        built_abstain = 0
        for row in region_train:
            if built_abstain >= target_abstain:
                break
            else:
                pass
            row_fp = row.get("footprint")
            if any(
                footprints_overlap(row_fp, b_fp, buffer_deg=buffer_deg)
                for b_fp in benchmark_footprints
            ):
                continue
            else:
                pass
            train_abstain_index += 1
            mode = degradation_modes[train_abstain_index % len(degradation_modes)]
            record = build_degraded_abstain_record(
                row,
                display_ranges,
                train_samples_dir,
                rng,
                new_id=f"train_abstain_{train_abstain_index:03d}_{row['id']}",
                split_name="train",
                degradation_mode=mode,
            )
            rec_dhash = int(record["dhash"]) if record.get("dhash") is not None else None
            if (
                str(record["image_sha256"]) in benchmark_image_hashes
                or str(record["optical_sha256"]) in benchmark_optical_hashes
                or any(dhash_close(rec_dhash, b_dh, threshold=2) for b_dh in benchmark_dhashes)
            ):
                continue
            else:
                sft_supplement_records.append(record)
                built_abstain += 1

    (out_dir / "formal_candidates.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in candidates),
        encoding="utf-8",
    )
    (out_dir / "train_negative_pool.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in train_neg_pool_records),
        encoding="utf-8",
    )
    (out_dir / "train_neg_abstain_supplement.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in sft_supplement_records),
        encoding="utf-8",
    )
    write_json(out_dir / "physical_stats_cache.json", phys_cache)

    meta: JsonObject = {
        "schema_version": "formal_candidates_v2",
        "seed": args.seed,
        "buffer_deg": buffer_deg,
        "n_total": len(candidates),
        "from_pilot_count": sum(bool(item.get("from_pilot")) for item in candidates),
        "scene_counts": dict(collections.Counter(str(item["scene_type"]) for item in candidates)),
        "region_counts": dict(collections.Counter(str(item["region_id"]) for item in candidates)),
        "train_negative_pool_count": len(train_neg_pool_records),
        "train_supplement_count": len(sft_supplement_records),
        "train_supplement_scene_counts": dict(
            collections.Counter(str(item["scene_type"]) for item in sft_supplement_records)
        ),
        "train_supplement_region_counts": dict(
            collections.Counter(str(item["region_id"]) for item in sft_supplement_records)
        ),
        "calibrated": False,
        "anti_leakage_policy": (
            f"sample_id + image_sha256 + optical_sha256 + dhash(>2) + footprint(buffer={buffer_deg}deg)"
        ),
    }
    write_json(out_dir / "meta.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
