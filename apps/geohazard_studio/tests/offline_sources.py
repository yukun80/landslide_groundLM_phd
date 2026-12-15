"""生成旧版目录测试所需的合成图。只允许在新建的隔离目录执行。"""

import json
import os
from pathlib import Path

import numpy as np
import rasterio
import yaml
from affine import Affine
from PIL import Image


def prepare():
    assert os.environ["STUDIO_OFFLINE"] == "1"
    profile = os.environ["STUDIO_TEST_PROFILE"]
    assert profile.isalnum()
    root = Path("workspace/checks").resolve() / profile / "synthetic"
    root.mkdir(parents=True)
    for folder in ("jsonl", "rgb", "dem", "label", "insar_vel", "list_06"):
        (root / folder).mkdir()
    rng = np.random.default_rng(7108)

    def images(n):
        rgb = rng.integers(20, 212, (n, n, 3), dtype="uint8")
        mask = np.zeros((n, n), "uint8")
        mask[n // 10 : n // 4, n // 12 : n // 3] = 1
        mask[3 * n // 4 : 9 * n // 10, n // 12 : n // 4] = 1
        return rgb, mask

    recipe = yaml.safe_load(Path("recipes/acceptance_offline.yaml").read_text())
    for item in recipe["datasets"]:
        split, source = item["split"], item["source"]
        lines = []
        for i in range(item["count"]):
            if source == "GDCLD":
                key = f"gdcld_{split}_future_gansu_jishishan_zhongchuan_{1 if split == 'train' else 2}_r00000_c{i * 1024:05d}"
                rgb, mask = images(128)
                data = {"sample_key": key}
                for k, arr in (
                    ("cleaned_image", rgb),
                    ("cleaned_mask", mask),
                    ("cleaned_valid_mask", np.ones_like(mask)),
                ):
                    data[k] = key + k + ".png"
                    Image.fromarray(arr).save(root / data[k])
                lines.append(json.dumps(data))
            elif source == "mm-dataset":
                number = i + (0 if split == "train" else 12)
                key = f"LanC_asc_172-1282_patch_{18688 + number}"
                lines.append(key)
                rgb, mask = images(128)
                for folder, values in (
                    ("rgb", rgb),
                    ("label", mask),
                    ("dem", rng.normal(500, 6, mask.shape).astype("float32")),
                    ("insar_vel", rng.normal(0, 0.003, mask.shape).astype("float32")),
                ):
                    arr = (
                        values[None] if values.ndim == 2 else values.transpose(2, 0, 1)
                    )
                    with rasterio.open(
                        root / folder / (key + ".tif"),
                        "w",
                        driver="GTiff",
                        count=len(arr),
                        height=128,
                        width=128,
                        dtype=arr.dtype,
                        crs=32648,
                        transform=Affine(10, 0, 440000 + 5000 * number, 0, 10, 3260000),
                    ) as dst:
                        dst.write(arr)
            else:
                name = list(item["windows"])[i]
                x, y, w, h = item["windows"][name]
                (root / name).mkdir()
                rgb, mask = images(w)
                for key, arr in (
                    ("img2_HR", rgb.transpose(2, 0, 1)),
                    ("img1_HR", rgb.transpose(2, 0, 1)[:, ::-1]),
                    ("label", mask[None]),
                ):
                    with rasterio.open(
                        root / name / (key + ".tif"),
                        "w",
                        driver="GTiff",
                        count=len(arr),
                        height=y + h,
                        width=x + w,
                        dtype="uint8",
                        tiled=True,
                        sparse_ok=True,
                        compress="deflate",
                    ) as dst:
                        dst.write(arr, window=rasterio.windows.Window(x, y, w, h))
        if lines:
            path = (
                f"jsonl/sample_index_{split}.jsonl"
                if source == "GDCLD"
                else f"list_06/{split}.txt"
            )
            (root / path).write_text("\n".join(lines) + "\n")
    (root / "benchmark.json").write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "outside",
                        "source_sample_id": "outside",
                        "footprint": [30, 30, 31, 31],
                    }
                ]
            }
        )
    )
    print(root)


if __name__ == "__main__":
    prepare()
