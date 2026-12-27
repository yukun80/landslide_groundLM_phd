"""依据每个视图的原始窗口、有效区及数值层，离线核对导出包。"""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from backend.core.raster_engine import observed, read
from backend.schemas import BenchmarkExport, SampleRecord
from backend.settings import WORK


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pixels(z, name, shape):
    with Image.open(io.BytesIO(z.read(name))) as image:
        require(image.size == shape[::-1], f"{name} 尺寸错误")
        return np.asarray(image)


def check_view(z, row):
    sample = BenchmarkExport.model_validate(row)
    layers = row["layers"]
    require(set(layers) == set(sample.raw), "视图图层不一致")
    window = sample.tasks["T6"]["window"]
    with rasterio.open(sample.raw["RGB"]) as rgb:
        width, height = window[2:] if window else (rgb.width, rgb.height)
    shape = (height, width)
    auxiliary = row.get("validity_sources", {})
    require(set(auxiliary) <= {"valid", "coherent"}, "有效区引用异常")
    original = SampleRecord(
        id=sample.id,
        key=sample.source_sample_id,
        source="export",
        split=sample.split,
        paths={**sample.raw, **auxiliary},
        window=window,
        width=width,
        height=height,
        crs=row.get("crs"),
        affine=row["transform"],
        flip_y=row["source_flip_y"],
    )
    visible = pixels(z, sample.valid_mask, shape) > 0
    area = observed(original)
    if "validity_sources" in row:
        require(np.array_equal(visible, area), "原图有效区不一致")
    else:
        require(not np.any(visible & ~area), "有效区超出原图")
    mask = pixels(z, sample.mask, shape)
    require(mask.shape == shape and np.isin(mask, [0, 255]).all(), "标注格式错误")
    errors = []
    for modal, info in layers.items():
        values, valid = read(original, modal)
        pixels(z, info["view"], shape)
        exported = pixels(z, info["valid_mask"], shape) > 0
        require(np.array_equal(exported, valid & visible), f"{modal} 有效区错误")
        quantitative = (
            modal in ("DEM", "InSAR") and values.ndim == 2 and values.dtype.kind == "f"
        )
        require(info["is_quantitative"] == quantitative, f"{modal} 数值类型错误")
        if not quantitative:
            require(not info.get("stats"), f"{modal} 显示图不得包含物理统计")
            continue
        # 图层统计针对全层有效值，掩码内统计单独记录在观测事实中。
        selected = values[valid & np.isfinite(values)].astype(np.float64)
        stats = info["stats"]
        require(stats["count"] == selected.size, f"{modal} 有效像素数错误")
        if not selected.size:
            require(stats == {"count": 0}, f"{modal} 无有效观测")
            continue
        for key, calc in (
            ("mean", np.mean),
            ("min", np.min),
            ("max", np.max),
            ("std", np.std),
        ):
            error = abs(stats[key] - calc(selected))
            require(error < 1e-5, f"{modal} {key} 统计不一致")
            if key == "mean":
                errors.append(error)
    facts = sample.atomic_facts
    if "instance_numbering" in row:
        mapping = row["instance_numbering"]
        ids = [o["id"] for o in facts.instances]
        require(
            len(ids) == len(set(ids)) == len(mapping)
            and set(mapping) == {str(i) for i in ids}
            and len(set(mapping.values())) == len(mapping),
            "实例编号对应关系异常",
        )
        if row.get("instances"):
            objects = json.loads(z.read(row["instances"]))
            require(
                [o["instance_id"] for o in objects] == ids, "实例文件与统计编号不符"
            )
        task = sample.tasks["T3"]
        for condition in [task, *task.get("conditions", [])]:
            require(set(condition["target_ids"]) <= set(ids), "条件分割引用未知编号")
    require(set(facts.physical) <= set(sample.raw), "观测事实超出已有模态")
    if "InSAR" not in sample.raw:
        require("insar_mean" not in str(facts), "缺少形变观测")
    if "DEM" not in sample.raw:
        require("slope_deg" not in str(facts), "缺少高程观测")
    return errors


def verify(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None, "压缩包损坏")
        manifest = json.loads(z.read("manifest.json"))
        names = [name for name in z.namelist() if not name.endswith("/")]
        require(
            len(names) == len(set(names))
            and set(names) == set(manifest["sha256"]) | {"manifest.json"},
            "文件清单不一致",
        )
        for name, expected in manifest["sha256"].items():
            require(
                hashlib.sha256(z.read(name)).hexdigest() == expected,
                f"{name} 文件摘要不一致",
            )
        raw = json.loads(z.read("benchmark.json"))["samples"]
        require(
            raw
            == [json.loads(line) for line in z.read("benchmark.jsonl").splitlines()],
            "两份样本清单不一致",
        )
        require(len(raw) == manifest["views"] and bool(raw), "视图数量错误")
        group_splits: dict[str, set[str]] = {}
        for row in raw:
            gid = str(row.get("group_id") or row.get("image_id") or row["source_sample_id"])
            group_splits.setdefault(gid, set()).add(row["split"])
        require(
            all(len(splits) == 1 for splits in group_splits.values()),
            "检测到同源视图跨划分泄漏",
        )
        errors = [error for row in raw for error in check_view(z, row)]
        print("package", path, "views", len(raw), "checksums", len(manifest["sha256"]))
        print("最大均值误差", max(errors, default="无定量观测，跳过"))
        print("audit", json.loads(z.read("leakage_audit.json")))
        print("human_reviewed", sum(row["human_reviewed"] for row in raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    args = parser.parse_args()
    path = args.path or max(
        (WORK / "exports").glob("*.zip"),
        key=lambda p: p.stat().st_mtime_ns,
        default=None,
    )
    if not path:
        parser.error("请指定导出压缩包")
    verify(path)
