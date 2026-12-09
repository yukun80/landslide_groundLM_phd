"""分层抽取 40 例多源遥感滑坡试点候选样本，预计算物理统计并生成四联看图拼板。"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image, ImageDraw

from xiaomi_lens.train.data.domain import (
    INSAR_ENCODED_UNIT,
    ROOT,
    SOURCE,
    compute_physical_stats_from_arrays,
    extract_physical_summary,
    footprint,
    format_physical_summary,
    jsonlines,
    overlaps,
    write_json,
)

FULL_DATASET = ROOT / "datasets/landslide_lens_full_positive_v1"
DEFAULT_OUT = ROOT / "datasets/pilot_benchmark_gemini4"
REGIONS = ("Loess", "SiC", "XiZ")


def _render_views_from_h5(
    x: np.ndarray,
    pv: np.ndarray,
    ranges: list[list[float]],
    folder: Path,
) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    views = [[4, 4, 4], [3, 3, 3], [0, 1, 2]]
    files: list[str] = []
    for i, channels in enumerate(views):
        out = []
        for c in channels:
            lo, hi = ranges[c]
            arr = np.clip((x[c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            arr = np.where(pv[c], arr, 0.0)
            out.append((arr * 255.0).astype(np.uint8))
        file_path = folder / f"view_{i}.png"
        Image.fromarray(np.stack(out, -1)).save(file_path)
        files.append(str(file_path.relative_to(ROOT)))
    return files


def _optical_target_contrast(rgb_path: Path, mask_path: Path, valid_path: Path) -> float:
    with Image.open(rgb_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    mask = np.asarray(Image.open(mask_path)) > 0
    valid = np.asarray(Image.open(valid_path)) > 0
    fg = mask & valid
    bg = (~mask) & valid
    if not fg.any() or not bg.any():
        return 0.0
    return float(np.linalg.norm(rgb[fg].mean(0) - rgb[bg].mean(0)))


def _make_degraded_sample(
    src_row: dict[str, Any],
    ranges: list[list[float]],
    out_dir: Path,
    rng: random.Random,
    new_id: str,
) -> dict[str, Any]:
    """构造可复现的极端光学云雾遮挡 + InSAR 严重失相干退化样本（用于拒答能力评测）。"""
    h5_src = ROOT / src_row["raw_files"]["image_hdf5"]
    with h5py.File(h5_src, "r") as f:
        x = f["image"][:].astype(np.float32)
        pv = (
            f["pixel_valid"][:].astype(bool)
            if "pixel_valid" in f
            else np.ones(x.shape, dtype=bool)
        )
        gt = f.attrs.get("geotransform")
        gt_list = [float(v) for v in gt] if gt is not None else src_row.get("source_record", {}).get("geotransform")

    h, w = x.shape[1], x.shape[2]
    np_rng = np.random.default_rng(rng.randint(1, 10**9))

    # 1. 光学严重遮挡：约 65% 区域置为无效黑洞/厚云，且剩余区域极低对比度雾化
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    cloud_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.58 * min(h, w)) ** 2
    # 保证光学有效覆盖降到 ~35%，且对比度极低
    opt_keep = (~cloud_mask) & (np_rng.random((h, w)) > 0.35)
    for c in range(3):
        med = float(np.median(x[c][pv[c]])) if pv[c].any() else 1000.0
        x[c] = np.where(opt_keep, med + 0.05 * (x[c] - med), 0.0)
        pv[c] = pv[c] & opt_keep

    # 2. InSAR 严重失相干：约 65% 区域无效 + 剩余区域叠加高频白噪声
    insar_keep = np_rng.random((h, w)) > 0.65
    noise = np_rng.uniform(0.0, 255.0, size=(h, w)).astype(np.float32)
    x[4] = np.where(insar_keep, noise, 0.0)
    pv[4] = pv[4] & insar_keep

    sample_dir = out_dir / "samples" / new_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    h5_dst = sample_dir / "image.h5"
    with h5py.File(h5_dst, "w") as f:
        f.create_dataset("image", data=x)
        f.create_dataset("pixel_valid", data=pv.astype(np.uint8))
        f.create_dataset("channel_valid", data=np.ones((5,), dtype=np.uint8))
        if gt_list is not None:
            f.attrs["geotransform"] = np.asarray(gt_list, dtype=np.float64)

    view_files = _render_views_from_h5(x, pv, ranges, sample_dir)
    # 保留原始 mask/valid 副本，但标记为 should_abstain=True
    mask_arr = np.asarray(Image.open(ROOT / src_row["mask"]))
    valid_arr = (pv[:3].all(0)).astype(np.uint8) * 255
    Image.fromarray(mask_arr).save(sample_dir / "mask.png")
    Image.fromarray(valid_arr).save(sample_dir / "valid.png")

    stats = compute_physical_stats_from_arrays(
        np.moveaxis(x[:3], 0, -1),
        dem=x[3],
        insar=x[4],
        optical_valid=pv[:3].all(0),
        dem_valid=pv[3],
        insar_valid=pv[4],
        geotransform=gt_list,
        insar_unit=INSAR_ENCODED_UNIT,
    )
    summary = format_physical_summary(stats)
    return {
        "id": new_id,
        "source_sample_id": src_row["id"],
        "region_id": src_row["source_record"]["region"],
        "scene_type": "evidence_insufficient",
        "is_negative": False,
        "should_abstain": True,
        "abstain_reason": "光学影像存在大面积遮挡/低有效覆盖，同时InSAR严重失相干，无法可靠判别滑坡区域与周边环境",
        "degradation_mode": "controlled_cloud_and_insar_decorrelation",
        "images": view_files,
        "mask": str((sample_dir / "mask.png").relative_to(ROOT)),
        "valid": str((sample_dir / "valid.png").relative_to(ROOT)),
        "raw_h5": str(h5_dst.relative_to(ROOT)),
        "footprint": src_row.get("footprint"),
        "image_sha256": src_row.get("image_sha256", ""),
        "optical_sha256": src_row.get("optical_sha256", ""),
        "dhash": src_row.get("dhash"),
        "original_answer": src_row.get("answer", ""),
        "physical_stats": stats,
        "physical_summary": summary,
    }


def _build_negative_sample(
    manifest_row: dict[str, Any],
    ranges: list[list[float]],
    out_dir: Path,
) -> dict[str, Any]:
    base = SOURCE / "multimodal-landslide-dataset"
    sample_id = manifest_row["sample_key"]
    sample_dir = out_dir / "samples" / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(base / manifest_row["image_hdf5"], "r") as f:
        x = f["image"][:].astype(np.float32)
        pv = (
            f["pixel_valid"][:].astype(bool)
            if "pixel_valid" in f
            else np.ones(x.shape, dtype=bool)
        )
        gt = f.attrs.get("geotransform")
        gt_list = [float(v) for v in gt] if gt is not None else manifest_row.get("geotransform")

    h5_dst = sample_dir / "image.h5"
    with h5py.File(h5_dst, "w") as f:
        f.create_dataset("image", data=x)
        f.create_dataset("pixel_valid", data=pv.astype(np.uint8))
        f.create_dataset("channel_valid", data=np.ones((5,), dtype=np.uint8))
        if gt_list is not None:
            f.attrs["geotransform"] = np.asarray(gt_list, dtype=np.float64)

    view_files = _render_views_from_h5(x, pv, ranges, sample_dir)
    h, w = x.shape[1], x.shape[2]
    Image.fromarray(np.zeros((h, w), dtype=np.uint8)).save(sample_dir / "mask.png")
    Image.fromarray((pv[:3].all(0)).astype(np.uint8) * 255).save(sample_dir / "valid.png")

    stats = compute_physical_stats_from_arrays(
        np.moveaxis(x[:3], 0, -1),
        dem=x[3],
        insar=x[4],
        optical_valid=pv[:3].all(0),
        dem_valid=pv[3],
        insar_valid=pv[4],
        geotransform=gt_list,
        insar_unit=INSAR_ENCODED_UNIT,
    )
    summary = format_physical_summary(stats)
    return {
        "id": sample_id,
        "source_sample_id": sample_id,
        "region_id": manifest_row["region"],
        "scene_type": "negative_confusion",
        "is_negative": True,
        "should_abstain": False,
        "abstain_reason": "",
        "degradation_mode": "none",
        "images": view_files,
        "mask": str((sample_dir / "mask.png").relative_to(ROOT)),
        "valid": str((sample_dir / "valid.png").relative_to(ROOT)),
        "raw_h5": str(h5_dst.relative_to(ROOT)),
        "footprint": footprint(manifest_row),
        "image_sha256": "",
        "optical_sha256": "",
        "dhash": None,
        "original_answer": "未检测到滑坡区域。",
        "physical_stats": stats,
        "physical_summary": summary,
    }


def render_four_panel(item: dict[str, Any], out_path: Path) -> None:
    """生成四联视觉核验图：光学RGB / 光学+真值叠加 / DEM / InSAR编码图。"""
    size = 256
    pad = 12
    header_h = 56
    canvas_w = size * 4 + pad * 5
    canvas_h = header_h + size + pad * 2 + 22
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    insar_im = Image.open(ROOT / item["images"][0]).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
    dem_im = Image.open(ROOT / item["images"][1]).convert("RGB").resize((size, size), Image.Resampling.NEAREST)
    rgb_im = Image.open(ROOT / item["images"][2]).convert("RGB").resize((size, size), Image.Resampling.NEAREST)

    mask_im = Image.open(ROOT / item["mask"]).resize((size, size), Image.Resampling.NEAREST)
    mask_arr = np.asarray(mask_im) > 0
    overlay_arr = np.asarray(rgb_im).copy()
    if mask_arr.any() and not item.get("should_abstain"):
        overlay_arr[mask_arr] = (
            overlay_arr[mask_arr].astype(np.float32) * 0.55 + np.array([255, 50, 40], dtype=np.float32) * 0.45
        ).astype(np.uint8)
    overlay_im = Image.fromarray(overlay_arr)
    odraw = ImageDraw.Draw(overlay_im)
    if mask_arr.any() and not item.get("should_abstain"):
        yy, xx = np.where(mask_arr)
        odraw.rectangle([int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())], outline=(255, 230, 0), width=2)
    elif item.get("should_abstain"):
        odraw.rectangle([4, 4, size - 5, size - 5], outline=(255, 165, 0), width=3)
        odraw.text((12, 12), "ABSTAIN (INSUFFICIENT)", fill=(255, 210, 60))
    else:
        odraw.text((12, 12), "NEGATIVE (NO MASK)", fill=(120, 255, 140))

    st = item["physical_stats"]
    line1 = (
        f"ID: {item['id']} | Region: {item['region_id']} | "
        f"Candidate: {item['scene_type']} | Neg={item['is_negative']} | Abstain={item['should_abstain']}"
    )
    line2 = (
        f"OptValid={st['optical_valid_ratio']:.2f} OptStd={st['optical_contrast_std']:.3f} | "
        f"Slope={st['mean_slope_deg']:.1f}deg(P90={st['p90_slope_deg']:.1f}) Relief={st['relief_m']:.0f}m | "
        f"InSAR Valid={st['insar_valid_ratio']:.2f} P95Dev={st['p95_abs_los_deviation']:.1f} "
        f"Noise={st['insar_noise_ratio']:.2f} ({st['insar_signal_quality']})"
    )
    draw.text((pad, 10), line1, fill=(245, 245, 245))
    draw.text((pad, 30), line2, fill=(185, 215, 255))

    panels = [
        (rgb_im, "1. Optical RGB"),
        (overlay_im, "2. Optical + GT Mask"),
        (dem_im, "3. Copernicus DEM"),
        (insar_im, "4. InSAR Encoded (0-255)"),
    ]
    for idx, (img, title) in enumerate(panels):
        x0 = pad + idx * (size + pad)
        y0 = header_h
        canvas.paste(img, (x0, y0))
        draw.text((x0 + 4, y0 + size + 4), title, fill=(220, 220, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _pick_by_region(
    pool: list[dict[str, Any]],
    quotas: dict[str, int],
    used_ids: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for region, q in quotas.items():
        cands = [r for r in pool if r["region_id"] == region and r["id"] not in used_ids]
        rng.shuffle(cands)
        picked = cands[:q]
        for item in picked:
            used_ids.add(item["id"])
        chosen.extend(picked)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="分层抽取 40 例试点候选样本并生成四联核验图")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--n-regular", type=int, default=16)
    parser.add_argument("--n-hidden", type=int, default=14)
    parser.add_argument("--n-negative", type=int, default=5)
    parser.add_argument("--n-abstain", type=int, default=5)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ranges = json.loads((FULL_DATASET / "display_ranges.json").read_text())["multimodal-landslide-dataset"]
    train_rows = [
        r for r in jsonlines(FULL_DATASET / "train.jsonl") if r["source"] == "multimodal-landslide-dataset"
    ]
    test_rows = [
        r for r in jsonlines(FULL_DATASET / "test.jsonl") if r["source"] == "multimodal-landslide-dataset"
    ]
    train_ids = {r["id"] for r in train_rows}
    train_footprints = [r.get("footprint") for r in train_rows if r.get("footprint")]

    # 计算 748 条多模态测试集的物理统计与视觉难度特征
    enriched_test: list[dict[str, Any]] = []
    for row in test_rows:
        stats, summary = extract_physical_summary(row)
        pos_ratio = row["positive_pixels"] / max(1, row["valid_pixels"])
        contrast = _optical_target_contrast(
            ROOT / row["images"][-1], ROOT / row["mask"], ROOT / row["valid"]
        )
        enriched_test.append(
            {
                "id": row["id"],
                "source_sample_id": row["id"],
                "region_id": row["source_record"]["region"],
                "pos_ratio": pos_ratio,
                "target_contrast": contrast,
                "row": row,
                "physical_stats": stats,
                "physical_summary": summary,
            }
        )

    regular_pool = [
        e
        for e in enriched_test
        if 0.03 <= e["pos_ratio"] <= 0.45
        and e["target_contrast"] >= 0.14
        and e["physical_stats"]["insar_signal_quality"] in ("normal", "weak_flat")
    ]
    hidden_pool = [
        e
        for e in enriched_test
        if (
            e["pos_ratio"] < 0.025
            or e["target_contrast"] < 0.10
            or e["physical_stats"]["insar_signal_quality"] in ("noisy_or_decorrelated", "low_coverage")
            or (
                e["physical_stats"]["mean_slope_deg"] >= 20.0
                and e["physical_stats"]["p95_abs_los_deviation"] < 5.0
            )
        )
    ]

    def _split_quotas(total: int) -> dict[str, int]:
        # Loess / SiC / XiZ 大致按 25% / 37.5% / 37.5% 分配
        n_loess = max(1, round(total * 0.25))
        rem = total - n_loess
        n_sic = rem // 2
        n_xiz = rem - n_sic
        return {"Loess": n_loess, "SiC": n_sic, "XiZ": n_xiz}

    used_ids: set[str] = set()
    chosen_reg = _pick_by_region(regular_pool, _split_quotas(args.n_regular), used_ids, rng)
    chosen_hid = _pick_by_region(hidden_pool, _split_quotas(args.n_hidden), used_ids, rng)

    # 若隐蔽池在某区域略不足，从剩余样本按低对比度/小面积补齐
    if len(chosen_hid) < args.n_hidden:
        remaining = [e for e in enriched_test if e["id"] not in used_ids]
        remaining.sort(key=lambda x: (x["target_contrast"], x["pos_ratio"]))
        for e in remaining[: args.n_hidden - len(chosen_hid)]:
            used_ids.add(e["id"])
            chosen_hid.append(e)

    # 负样本：从原始 manifest 的零正像元 val 样本抽取，并确保不与训练集 id 或 footprint 重叠
    manifest_rows = jsonlines(SOURCE / "multimodal-landslide-dataset/hdf5/conversion_manifest.jsonl")
    neg_pool = []
    for mrow in manifest_rows:
        if mrow.get("positive_pixel_count", 0) != 0 or mrow.get("split") != "val":
            continue
        if mrow["sample_key"] in train_ids:
            continue
        fp = footprint(mrow)
        if fp and any(overlaps(fp, tfp) for tfp in train_footprints):
            continue
        neg_pool.append({"id": mrow["sample_key"], "region_id": mrow["region"], "mrow": mrow})
    chosen_neg_raw = _pick_by_region(neg_pool, _split_quotas(args.n_negative), used_ids, rng)

    # 拒答样本：从剩余未选中的测试集中按三区均衡抽取，构造可控遮挡+失相干退化副本
    abstain_pool = [e for e in enriched_test if e["id"] not in used_ids]
    chosen_abs_src = _pick_by_region(abstain_pool, _split_quotas(args.n_abstain), used_ids, rng)

    candidates: list[dict[str, Any]] = []
    for scene_name, group in [("regular", chosen_reg), ("hidden_conflict", chosen_hid)]:
        for e in group:
            row = e["row"]
            candidates.append(
                {
                    "id": row["id"],
                    "source_sample_id": row["id"],
                    "region_id": e["region_id"],
                    "scene_type": scene_name,
                    "is_negative": False,
                    "should_abstain": False,
                    "abstain_reason": "",
                    "degradation_mode": "none",
                    "images": row["images"],
                    "mask": row["mask"],
                    "valid": row["valid"],
                    "raw_h5": row["raw_files"]["image_hdf5"],
                    "footprint": row.get("footprint"),
                    "image_sha256": row.get("image_sha256", ""),
                    "optical_sha256": row.get("optical_sha256", ""),
                    "dhash": row.get("dhash"),
                    "original_answer": row.get("answer", ""),
                    "physical_stats": e["physical_stats"],
                    "physical_summary": e["physical_summary"],
                }
            )

    for item in chosen_neg_raw:
        candidates.append(_build_negative_sample(item["mrow"], ranges, out_dir))

    for idx, e in enumerate(chosen_abs_src, 1):
        new_id = f"abstain_{idx:02d}_{e['id']}"
        candidates.append(_make_degraded_sample(e["row"], ranges, out_dir, rng, new_id))

    # 生成四联图与缓存
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    phys_cache: dict[str, dict[str, Any]] = {}
    for item in candidates:
        panel_path = panels_dir / f"{item['id']}_panel.png"
        render_four_panel(item, panel_path)
        item["panel_image"] = str(panel_path.relative_to(ROOT))
        phys_cache[item["id"]] = {
            "id": item["id"],
            "region_id": item["region_id"],
            "scene_type": item["scene_type"],
            "physical_stats": item["physical_stats"],
            "physical_summary": item["physical_summary"],
        }

    (out_dir / "pilot_candidates.jsonl").write_text(
        "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in candidates),
        encoding="utf-8",
    )
    write_json(out_dir / "physical_stats_cache.json", phys_cache)
    meta = {
        "schema_version": "pilot_candidates_v1",
        "seed": args.seed,
        "n_total": len(candidates),
        "scene_counts": dict(collections.Counter(c["scene_type"] for c in candidates)),
        "region_counts": dict(collections.Counter(c["region_id"] for c in candidates)),
        "calibrated": False,
        "anti_leakage_policy": "sample_id + sha256 + dhash(>2) + non_overlapping_footprint vs train split",
    }
    write_json(out_dir / "meta.json", meta)
    print("Prepared pilot candidates:", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
