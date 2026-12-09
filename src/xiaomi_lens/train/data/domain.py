"""滑坡样本准备：源文件只读、先划分后拟合显示范围、逐像素检查目标。"""

from pathlib import Path
import hashlib, json, random
import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import label as connected_labels

ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path("/home/yukun80/codes/datasets")
DEST = ROOT / "datasets/landslide_lens_positive_v1"
NAMES = ["GDCLD", "landslide4sense", "multimodal-landslide-dataset"]


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )


def jsonlines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def read_source(name, row, image=True):
    """返回原始波段、有效像素、二值标签和标签有效区；非法标签立即拒绝。"""
    base = SOURCE / name / ("hdf5" if name == "landslide4sense" else "")
    with h5py.File(base / row["mask_hdf5"], "r") as f:
        mask = f["mask"][:]
        valid = (
            f["valid_mask"][:].astype(bool)
            if "valid_mask" in f
            else np.ones(mask.shape, bool)
        )
    if not set(np.unique(mask[valid])).issubset({0, 1}):
        raise ValueError("unknown_label")
    mask = (mask == 1) & valid
    if not image:
        return None, None, mask, valid
    with h5py.File(base / row["image_hdf5"], "r") as f:
        x = f["image"][:]
        pv = (
            f["pixel_valid"][:].astype(bool)
            if "pixel_valid" in f
            else np.ones(x.shape, bool)
        )
        if "channel_valid" in f:
            pv &= f["channel_valid"][:].astype(bool)[:, None, None]
    pv &= np.isfinite(x)
    rgb = [3, 2, 1] if name == "landslide4sense" else [0, 1, 2]
    valid &= pv[rgb].all(0)
    return x, pv, mask & valid, valid


def describe(mask, valid=None):
    """只说明由区域直接计算的位置、有效面积比例，不猜测灾害原因。"""
    if valid is None:
        valid = np.ones(mask.shape, bool)
    mask = mask.astype(bool) & valid
    if not mask.any():
        return "未检测到滑坡区域。"
    yy, xx = np.where(mask)
    h, w = mask.shape
    vertical = ["上", "中", "下"][min(2, int(yy.mean() / h * 3))]
    horizontal = ["左", "中", "右"][min(2, int(xx.mean() / w * 3))]
    position = (
        "中央" if vertical == horizontal == "中" else horizontal + vertical + "部"
    )
    fraction = mask.sum() / max(1, valid.sum()) * 100
    area = "小于0.1%" if fraction < 0.05 else f"约{fraction:.1f}%"
    _, blocks = connected_labels(mask, structure=np.ones((3, 3), dtype=np.uint8))
    pattern = "呈多块分布" if blocks > 1 else "呈连续分布"
    return f"检测到滑坡区域，区域整体中心位于图像{position}，{pattern}，占有效图像面积{area}。"


def training_answer(mask, valid):
    """生成官方格式答案；坐标上边界向外取整，防止极小区域变成零宽框。"""
    answer = describe(mask, valid)
    target = mask.astype(bool) & valid.astype(bool)
    if target.any():
        yy, xx = np.where(target)
        h, w = target.shape
        box = [
            int(xx.min() / w * 1000),
            int(yy.min() / h * 1000),
            int(np.ceil((xx.max() + 1) / w * 1000)),
            int(np.ceil((yy.max() + 1) / h * 1000)),
        ]
        answer += " <bbox>" + json.dumps(box) + "</bbox><|mask|>"
    return answer


def dhash(rgb):
    a = np.asarray(Image.fromarray(rgb).convert("L").resize((9, 8)))
    return int.from_bytes(np.packbits(a[:, 1:] > a[:, :-1]).tobytes(), "big")


def footprint(row):
    g = row.get("geotransform")
    if not g:
        return None
    # 转换清单采用 Affine 顺序 a,b,c,d,e,f，不是 GDAL 顺序。
    a, b, c, d, e, f = g
    h = w = 128
    xs = [c, c + a * w + b * h]
    ys = [f, f + d * w + e * h]
    return [min(xs), min(ys), max(xs), max(ys)]


def overlaps(a, b):
    return (
        a
        and b
        and min(a[2], b[2]) > max(a[0], b[0])
        and min(a[3], b[3]) > max(a[1], b[1])
    )


def prepare():
    if (DEST / "summary.json").exists():
        raise RuntimeError("已存在完成的数据集，避免覆盖；请先运行检查工具。")
    DEST.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261107)
    audit = []
    selected = []
    used = {}
    hashes = []
    for name in NAMES:
        rows = jsonlines(SOURCE / name / "hdf5/conversion_manifest.jsonl")
        rng.shuffle(rows)
        if name == NAMES[2]:
            pool = []
            for r in rows:
                try:
                    _, _, m, v = read_source(name, r, False)
                    reason = "candidate" if m.any() else "no_target_in_valid_label"
                except Exception as e:
                    reason = str(e)
                audit.append({"source": name, "id": r["sample_key"], "screen": reason})
                if reason == "candidate":
                    pool.append(r)
            rows = pool
        for split, total, negative in [
            ("train", 320 if name == NAMES[0] else 240, 0),
            ("val", 40 if name == NAMES[0] else 30, 0),
            ("test", 40 if name == NAMES[0] else 30, 0),
        ]:
            count = 0
            neg = 0
            for r in rows:
                key = r["sample_key"]
                if any(z["id"] == key and z["source"] == name for z in selected):
                    continue
                native = r.get("split")
                if name == NAMES[0] and native != split:
                    continue
                if name == NAMES[2] and native != (
                    "train" if split == "train" else "val"
                ):
                    continue
                group = (
                    name,
                    str(r.get("source_origin", "")) + ":" + str(r.get("scene") or key),
                )
                if group in used and used[group] != split:
                    continue
                declared = r.get("positive_pixel_count", 0) > 0
                if name == NAMES[1] and not declared:
                    audit.append(
                        {
                            "source": name,
                            "id": key,
                            "screen": "metadata_zero_not_sampled",
                        }
                    )
                    continue
                try:
                    x, pv, m, v = read_source(name, r)
                    if not v.any():
                        raise ValueError("all_invalid")
                    if not m.any():
                        raise ValueError("no_target_after_image_validity")
                    if name == NAMES[1] and bool(m.any()) != declared:
                        raise ValueError("presence_mismatch")
                    rgb = np.moveaxis(
                        x[[3, 2, 1] if name == NAMES[1] else [0, 1, 2]], 0, -1
                    )
                    preview = (
                        (rgb - rgb.min())
                        / max(1e-6, float(rgb.max() - rgb.min()))
                        * 255
                    ).astype("uint8")
                    image_hash = hashlib.sha256(x.tobytes()).hexdigest()
                    perceptual = dhash(preview)
                    box = footprint(r)
                    for old in selected:
                        if image_hash == old["image_sha256"]:
                            raise ValueError("exact_duplicate")
                        if old["split"] != split and (
                            (perceptual ^ old["dhash"]).bit_count() <= 2
                            or (
                                old["source"] == name
                                and overlaps(box, old["footprint"])
                            )
                        ):
                            raise ValueError("cross_split_near_duplicate_or_overlap")
                    selected.append(
                        {
                            "id": key,
                            "source": name,
                            "split": split,
                            "group": group[1],
                            "image_sha256": image_hash,
                            "dhash": perceptual,
                            "footprint": box,
                            "positive_pixels": int(m.sum()),
                            "valid_pixels": int(v.sum()),
                            "source_record": r,
                        }
                    )
                    used[group] = split
                    count += 1
                    neg += not m.any()
                except Exception as e:
                    audit.append({"source": name, "id": key, "screen": str(e)})
                    continue
                if count >= total:
                    break
            print(name, split, count, "negative", neg, flush=True)
            if count < total:
                raise RuntimeError(
                    f"分组后候选不足: {name}/{split} {count}/{total}; inspect before changing quotas"
                )
    # 仅训练图片贡献显示范围；每通道确定性采样，避免大图支配统计。
    ranges = {}
    for name in NAMES:
        chunks = []
        for r in selected:
            if r["source"] != name or r["split"] != "train":
                continue
            x, pv, _, _ = read_source(name, r["source_record"])
            chunks.append(
                [
                    x[c][pv[c]][:: max(1, int(pv[c].sum()) // 2048)]
                    for c in range(len(x))
                ]
            )
        ranges[name] = [
            np.percentile(np.concatenate([a[c] for a in chunks]), [2, 98]).tolist()
            for c in range(len(chunks[0]))
        ]
    write_json(DEST / "display_ranges.json", ranges)
    for r in selected:
        name = r["source"]
        x, pv, m, v = read_source(name, r["source_record"])
        folder = DEST / "samples" / r["id"]
        folder.mkdir(parents=True, exist_ok=True)
        views = (
            [[7, 10, 11], [3, 2, 1]]
            if name == NAMES[1]
            else [[4, 4, 4], [3, 3, 3], [0, 1, 2]] if name == NAMES[2] else [[0, 1, 2]]
        )
        files = []
        for i, channels in enumerate(views):
            out = []
            for c in channels:
                lo, hi = ranges[name][c]
                a = np.clip((x[c] - lo) / max(hi - lo, 1e-6), 0, 1)
                a = np.where(pv[c], a, 0)
                out.append((a * 255).astype("uint8"))
            file = folder / f"view_{i}.png"
            Image.fromarray(np.stack(out, -1)).save(file)
            files.append(str(file.relative_to(ROOT)))
        Image.fromarray(m.astype("uint8") * 255).save(folder / "mask.png")
        Image.fromarray(v.astype("uint8") * 255).save(folder / "valid.png")
        r.update(
            images=files,
            mask=str((folder / "mask.png").relative_to(ROOT)),
            valid=str((folder / "valid.png").relative_to(ROOT)),
            answer=training_answer(m, v),
            height=m.shape[0],
            width=m.shape[1],
        )
    for split in ["train", "val", "test"]:
        (DEST / f"{split}.jsonl").write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n"
                for r in selected
                if r["split"] == split
            )
        )
    (DEST / "screening.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in audit)
    )
    write_json(
        DEST / "summary.json",
        {
            "total": len(selected),
            "answer_format": "official_square_bbox_center_blocks_v2",
            "seed": 20261107,
            "counts": {
                s: sum(r["split"] == s for r in selected)
                for s in ["train", "val", "test"]
            },
            "positive_only": True,
            "empty_samples": sum(not r["positive_pixels"] for r in selected),
            "multimodal_empty": sum(
                r["source"] == NAMES[2] and not r["positive_pixels"] for r in selected
            ),
            "limitations": [
                "Landslide4Sense无地点信息，近似图筛查不证明地理独立",
                "全部来源只含正样本，无法评估无目标图片的误报",
            ],
            "manifest_sha256": {
                s: hashlib.sha256((DEST / f"{s}.jsonl").read_bytes()).hexdigest()
                for s in ["train", "val", "test"]
            },
        },
    )
    print("Prepared", len(selected), flush=True)


INSAR_ENCODED_UNIT = "0-255编码相对值（无绝对mm/yr标定）"


def _pixel_resolution_meters(geotransform):
    """根据 Affine 六参数估算像元地面分辨率（米），缺省按 10m 处理。"""
    if not geotransform or len(geotransform) < 6:
        return 10.0, 10.0
    a, _b, _c, _d, e, f = [float(v) for v in geotransform[:6]]
    if abs(a) > 0.1 or abs(e) > 0.1:
        return max(abs(a), 1e-3), max(abs(e), 1e-3)
    lat_rad = np.deg2rad(np.clip(f, -85.0, 85.0))
    dx = max(abs(a) * 111320.0 * max(float(np.cos(lat_rad)), 0.1), 1.0)
    dy = max(abs(e) * 111320.0, 1.0)
    return dx, dy


def _box_mean_3x3(arr):
    """纯 numpy 3x3 均值滤波，用于估算 InSAR 局地高频噪点代理指标。"""
    padded = np.pad(arr.astype(np.float32), 1, mode="edge")
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0


def compute_physical_stats_from_arrays(
    rgb,
    dem=None,
    insar=None,
    optical_valid=None,
    dem_valid=None,
    insar_valid=None,
    geotransform=None,
    insar_unit=INSAR_ENCODED_UNIT,
    coherence=None,
):
    """从原始多源数组提取结构化物理统计摘要；纯 CPU 计算且不编造未标定物理单位。"""
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    if rgb_arr.ndim == 3 and rgb_arr.shape[0] == 3 and rgb_arr.shape[-1] != 3:
        rgb_arr = np.moveaxis(rgb_arr, 0, -1)
    h, w = rgb_arr.shape[:2]
    if optical_valid is None:
        opt_v = np.isfinite(rgb_arr).all(-1) & (rgb_arr.max(-1) > 0)
    else:
        opt_v = np.asarray(optical_valid, dtype=bool) & np.isfinite(rgb_arr).all(-1)
    optical_valid_ratio = float(opt_v.mean())
    if opt_v.any():
        gray = rgb_arr.mean(-1)[opt_v]
        g_hi = float(np.percentile(gray, 99.5))
        scale = 255.0 if g_hi <= 255.5 else max(g_hi, 1.0)
        norm_gray = np.clip(gray / scale, 0.0, 1.0)
        optical_brightness_mean = float(norm_gray.mean())
        optical_contrast_std = float(norm_gray.std())
    else:
        optical_brightness_mean = 0.0
        optical_contrast_std = 0.0
    optical_occluded = bool(optical_valid_ratio < 0.55 or optical_contrast_std < 0.03)

    valid_masks = [opt_v]

    if dem is not None:
        dem_arr = np.asarray(dem, dtype=np.float32)
        d_v = (
            np.isfinite(dem_arr)
            if dem_valid is None
            else (np.asarray(dem_valid, dtype=bool) & np.isfinite(dem_arr))
        )
        valid_masks.append(d_v)
        dem_valid_ratio = float(d_v.mean())
        if d_v.any():
            dv_vals = dem_arr[d_v]
            mean_elevation_m = float(dv_vals.mean())
            relief_m = float(dv_vals.max() - dv_vals.min())
            filled = np.where(d_v, dem_arr, mean_elevation_m)
            dx_m, dy_m = _pixel_resolution_meters(geotransform)
            gy, gx = np.gradient(filled, dy_m, dx_m)
            slope_deg = np.rad2deg(np.arctan(np.hypot(gx, gy)))
            s_vals = slope_deg[d_v]
            mean_slope_deg = float(s_vals.mean())
            p90_slope_deg = float(np.percentile(s_vals, 90))
            steep_ratio_gt25 = float((s_vals > 25.0).mean())
        else:
            mean_elevation_m = 0.0
            relief_m = 0.0
            mean_slope_deg = 0.0
            p90_slope_deg = 0.0
            steep_ratio_gt25 = 0.0
    else:
        dem_valid_ratio = 0.0
        mean_elevation_m = 0.0
        relief_m = 0.0
        mean_slope_deg = 0.0
        p90_slope_deg = 0.0
        steep_ratio_gt25 = 0.0

    if insar is not None:
        ins_arr = np.asarray(insar, dtype=np.float32)
        i_v = (
            np.isfinite(ins_arr)
            if insar_valid is None
            else (np.asarray(insar_valid, dtype=bool) & np.isfinite(ins_arr))
        )
        valid_masks.append(i_v)
        insar_valid_ratio = float(i_v.mean())
        if i_v.any():
            iv_vals = ins_arr[i_v]
            insar_median = float(np.median(iv_vals))
            q25, q75 = np.percentile(iv_vals, [25, 75])
            insar_iqr = float(q75 - q25)
            insar_std = float(iv_vals.std())
            abs_dev = np.abs(iv_vals - insar_median)
            p95_abs_los_deviation = float(np.percentile(abs_dev, 95))
            max_abs_los_deviation = float(abs_dev.max())
            if insar_std < 1.0:
                insar_noise_ratio = 0.0
            else:
                filled_ins = np.where(i_v, ins_arr, insar_median)
                hf = np.abs(filled_ins - _box_mean_3x3(filled_ins))[i_v]
                insar_noise_ratio = float(np.clip(hf.mean() / max(insar_std, 1.0), 0.0, 1.0))
        else:
            insar_median = 0.0
            insar_iqr = 0.0
            insar_std = 0.0
            p95_abs_los_deviation = 0.0
            max_abs_los_deviation = 0.0
            insar_noise_ratio = 1.0
        if coherence is not None:
            coh = np.asarray(coherence, dtype=np.float32)
            c_v = i_v & np.isfinite(coh)
            mean_coh = float(coh[c_v].mean()) if c_v.any() else 0.0
            insar_decorrelated = bool(insar_valid_ratio < 0.55 or mean_coh < 0.35)
        else:
            insar_decorrelated = bool(insar_valid_ratio < 0.55 or insar_noise_ratio >= 0.62)
        if insar_valid_ratio < 0.55:
            insar_signal_quality = "low_coverage"
        elif insar_decorrelated:
            insar_signal_quality = "noisy_or_decorrelated"
        elif p95_abs_los_deviation < 5.0:
            insar_signal_quality = "weak_flat"
        else:
            insar_signal_quality = "normal"
    else:
        insar_valid_ratio = 0.0
        insar_median = 0.0
        insar_iqr = 0.0
        insar_std = 0.0
        p95_abs_los_deviation = 0.0
        max_abs_los_deviation = 0.0
        insar_noise_ratio = 1.0
        insar_decorrelated = True
        insar_signal_quality = "low_coverage"

    combined_valid = valid_masks[0].copy()
    for m in valid_masks[1:]:
        if m.shape == combined_valid.shape:
            combined_valid &= m
    valid_pixel_ratio = float(combined_valid.mean())

    return {
        "valid_pixel_ratio": round(valid_pixel_ratio, 4),
        "optical_valid_ratio": round(optical_valid_ratio, 4),
        "optical_brightness_mean": round(optical_brightness_mean, 4),
        "optical_contrast_std": round(optical_contrast_std, 4),
        "optical_occluded": optical_occluded,
        "dem_valid_ratio": round(dem_valid_ratio, 4),
        "mean_elevation_m": round(mean_elevation_m, 1),
        "relief_m": round(relief_m, 1),
        "mean_slope_deg": round(mean_slope_deg, 1),
        "p90_slope_deg": round(p90_slope_deg, 1),
        "steep_ratio_gt25": round(steep_ratio_gt25, 4),
        "insar_valid_ratio": round(insar_valid_ratio, 4),
        "insar_unit": insar_unit,
        "insar_median": round(insar_median, 2),
        "insar_iqr": round(insar_iqr, 2),
        "insar_std": round(insar_std, 2),
        "p95_abs_los_deviation": round(p95_abs_los_deviation, 2),
        "max_abs_los_deviation": round(max_abs_los_deviation, 2),
        "insar_noise_ratio": round(insar_noise_ratio, 4),
        "insar_signal_quality": insar_signal_quality,
        "insar_decorrelated": insar_decorrelated,
    }


def format_physical_summary(stats):
    """将结构化物理统计字典转为固定格式的简明中文摘要文本。"""
    opt_state = "存在严重遮挡/低有效覆盖" if stats.get("optical_occluded") else "成像有效覆盖正常"
    opt_part = (
        f"光学影像：有效像元占比{stats.get('optical_valid_ratio', 0.0) * 100:.1f}%，"
        f"对比度标准差{stats.get('optical_contrast_std', 0.0):.3f}（{opt_state}）。"
    )
    if stats.get("dem_valid_ratio", 0.0) > 0:
        dem_part = (
            f"地形DEM：有效占比{stats['dem_valid_ratio'] * 100:.1f}%，"
            f"平均坡度约{stats['mean_slope_deg']:.1f}度（P90约{stats['p90_slope_deg']:.1f}度），"
            f"局地高差约{stats['relief_m']:.1f}米，陡坡(>25度)占比{stats['steep_ratio_gt25'] * 100:.1f}%。"
        )
    else:
        dem_part = "地形DEM：当前输入未提供有效DEM数据。"
    quality_map = {
        "normal": "信号覆盖与空间连续性正常",
        "weak_flat": "整体平缓、局部相对偏移较弱",
        "noisy_or_decorrelated": "高频噪点显著，疑似失相干干扰",
        "low_coverage": "有效像元覆盖不足，存在大面积失相干/缺失",
    }
    q_desc = quality_map.get(stats.get("insar_signal_quality", ""), "状态未知")
    if stats.get("insar_valid_ratio", 0.0) > 0:
        insar_part = (
            f"InSAR特征：有效占比{stats['insar_valid_ratio'] * 100:.1f}%，"
            f"相对中值P95偏移{stats['p95_abs_los_deviation']:.1f}"
            f"（最大偏移{stats['max_abs_los_deviation']:.1f}，"
            f"单位口径：{stats.get('insar_unit', INSAR_ENCODED_UNIT)}），"
            f"高频噪点代理比{stats['insar_noise_ratio']:.2f}（{q_desc}）。"
        )
    else:
        insar_part = "InSAR特征：当前输入未提供有效InSAR数据（无形变观测依据）。"
    return f"{opt_part}{dem_part}{insar_part}"


def _resolve_repo_path(path_like):
    p = Path(path_like)
    return p if p.is_absolute() else (ROOT / p)


def extract_physical_summary(row, cache=None):
    """按优先级（缓存 -> 原始HDF5 -> 外置TIF -> 显示PNG降级）提取物理统计与中文摘要。"""
    sample_id = row.get("id")
    if cache is not None and sample_id in cache:
        cached = cache[sample_id]
        stats = cached["physical_stats"]
        return stats, cached.get("physical_summary") or format_physical_summary(stats)

    if row.get("physical_stats"):
        stats = dict(row["physical_stats"])
        return stats, row.get("physical_summary") or format_physical_summary(stats)

    raw_h5 = row.get("raw_h5") or (row.get("raw_files") or {}).get("image_hdf5")
    if raw_h5 and _resolve_repo_path(raw_h5).exists():
        h5_path = _resolve_repo_path(raw_h5)
        with h5py.File(h5_path, "r") as f:
            x = f["image"][:]
            pv = (
                f["pixel_valid"][:].astype(bool)
                if "pixel_valid" in f
                else np.ones(x.shape, dtype=bool)
            )
            if "channel_valid" in f:
                pv &= f["channel_valid"][:].astype(bool)[:, None, None]
            gt = f.attrs.get("geotransform")
            if gt is None:
                gt = (row.get("source_record") or {}).get("geotransform")
            else:
                gt = [float(v) for v in gt]
        rgb = np.moveaxis(x[:3], 0, -1)
        opt_v = pv[:3].all(0)
        dem = x[3] if x.shape[0] > 3 else None
        dem_v = pv[3] if x.shape[0] > 3 else None
        insar = x[4] if x.shape[0] > 4 else None
        insar_v = pv[4] if x.shape[0] > 4 else None
        stats = compute_physical_stats_from_arrays(
            rgb,
            dem=dem,
            insar=insar,
            optical_valid=opt_v,
            dem_valid=dem_v,
            insar_valid=insar_v,
            geotransform=gt,
            insar_unit=INSAR_ENCODED_UNIT,
        )
        return stats, format_physical_summary(stats)

    dem_tif = row.get("dem_tif")
    insar_tif = row.get("insar_tif")
    coherence_tif = row.get("coherence_tif")
    images = row.get("images") or []
    if not images:
        raise ValueError("缺少光学图像路径，无法提取物理统计摘要")

    with Image.open(_resolve_repo_path(images[-1])) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    opt_v = rgb.max(-1) > 0
    dem, dem_v, gt = None, None, None
    insar, insar_v, coh = None, None, None
    insar_unit = INSAR_ENCODED_UNIT

    if dem_tif or insar_tif or coherence_tif:
        from ..local_demo.geoio import read_single_band

        if dem_tif:
            dem, dem_v, gt = read_single_band(_resolve_repo_path(dem_tif))
        if insar_tif:
            insar, insar_v, ins_gt = read_single_band(_resolve_repo_path(insar_tif))
            gt = gt or ins_gt
            insar_unit = "外置InSAR栅格原始值（以输入文件单位为准）"
        if coherence_tif:
            coh, _, _ = read_single_band(_resolve_repo_path(coherence_tif))
    elif len(images) >= 3:
        # 多视角 PNG 降级模式：按 [InSAR, DEM, RGB] 顺序读取显示灰度
        with Image.open(_resolve_repo_path(images[0])) as im_ins:
            insar = np.asarray(im_ins.convert("L"), dtype=np.float32)
            insar_v = insar > 0
        with Image.open(_resolve_repo_path(images[1])) as im_dem:
            dem = np.asarray(im_dem.convert("L"), dtype=np.float32)
            dem_v = dem > 0
        insar_unit = "显示图0-255灰度相对值（无原始高程/形标定）"

    stats = compute_physical_stats_from_arrays(
        rgb,
        dem=dem,
        insar=insar,
        optical_valid=opt_v,
        dem_valid=dem_v,
        insar_valid=insar_v,
        geotransform=gt,
        insar_unit=insar_unit,
        coherence=coh,
    )
    return stats, format_physical_summary(stats)
