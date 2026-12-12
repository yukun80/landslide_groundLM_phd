"""只对首轮 12 例执行固定中心点的在线连通性检查。"""

import base64
import io
import json
import os
import statistics
import time

import httpx
import numpy as np
from PIL import Image

from backend.settings import WORK, write_json


def check() -> None:
    port = int(os.environ.get("STUDIO_PORT", "8765"))
    live = []
    expected = json.loads(
        next(
            line
            for line in (WORK / "logs/final-demo.log").read_text().splitlines()
            if line.startswith('{"added"')
        )
    )["ids"]
    assert len(expected) == 12
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False
    ) as client:
        assert client.get("/").status_code == client.get("/docs").status_code == 200
        before = client.get("/api/samples").raise_for_status().json()
        for sample in before["items"]:
            sid = sample["id"]
            if sid not in expected:
                continue
            width, height = sample["width"], sample["height"]
            prepared = (
                client.post("/api/sam2/encode", json={"id": sid})
                .raise_for_status()
                .json()
            )
            start = time.perf_counter()
            result = (
                client.post(
                    "/api/sam2/predict",
                    json={"id": sid, "points": [[width // 2, height // 2, 1]]},
                )
                .raise_for_status()
                .json()
            )
            duration = round((time.perf_counter() - start) * 1000, 2)
            pixels = np.asarray(
                Image.open(io.BytesIO(base64.b64decode(result["mask"])))
            )
            assert pixels.shape == (height, width) and set(np.unique(pixels)) <= {
                0,
                255,
            }
            record = {
                "sample": sample["key"],
                "encode": prepared,
                "cache": result["cache"],
                "decode_ms": result["predict_ms"],
                "request_ms": duration,
                "pixels": int((pixels > 0).sum()),
            }
            print(record, flush=True)
            live.append(record)
        assert len(live) == 12 and client.get("/api/samples").json() == before
        report = {
            "count": len(live),
            "memory_hits": sum(i["cache"] == "memory" for i in live),
            "median_ms": statistics.median(i["request_ms"] for i in live),
            "unchanged": True,
        }
        print(report, flush=True)
        write_json(
            WORK / "logs/live-sam.json", {"summary": report, "observations": live}
        )


if __name__ == "__main__":
    check()
