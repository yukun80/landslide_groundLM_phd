import base64
import io
import json
import time

import numpy as np
from PIL import Image

from backend.core.adapters import from_list
from backend.core.raster_engine import mask
from backend.core.sam2_service import Prompt, sam

sample = from_list("mm-dataset", "train", [0])[0]
ys, xs = np.where(mask(sample))
point = (int(xs[len(xs) // 2]), int(ys[len(ys) // 2]), 1)
box = (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
print(json.dumps(sam.encode(sample)), flush=True)
for params in [
    {"points": [point]},
    {"box": box},
    {"points": [point, (0, 0, 0)], "box": box},
]:
    start = time.perf_counter()
    result = sam.predict(sample, Prompt(id=sample.id, **params))
    result["total_ms"] = round((time.perf_counter() - start) * 1000, 2)
    pixels = np.array(Image.open(io.BytesIO(base64.b64decode(result.pop("mask")))))
    assert pixels.shape == (sample.height, sample.width) and set(np.unique(pixels)) <= {
        0,
        255,
    }
    print(
        json.dumps(
            dict(
                result, polygons=len(result["polygons"]), pixels=int((pixels > 0).sum())
            )
        ),
        flush=True,
    )
