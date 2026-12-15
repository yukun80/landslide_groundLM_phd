"""共用的离线分页样本。重复使用相同的几何，图像和来源记录单独生成。"""

import json
import os
import sqlite3

import numpy as np
from PIL import Image
from test_studio_v4 import sample_pool

from backend import db
from backend.core import batch_runner as batch
from backend.core import mask_refinement as refine
from backend.core.instance_engine import geometry_hash, snapshot, source_signature
from backend.settings import WORK, digest, profile


def cache(s, report):
    content = json.dumps(report).encode()
    key = digest(content)
    (WORK / "cache" / f"refine-{key}.json").write_bytes(content)
    s.refinement["key"] = key


def pool(base, count=1201):
    assert profile and os.getenv("STUDIO_OFFLINE") == "1"
    seeds = sample_pool(base, 2)
    s = seeds[1]
    for obj in seeds:
        refine.generate(
            obj,
            refine.Request(version=obj.version, revision=obj.revision, simulate=True),
        )
    ids = [obj.id for obj in seeds]
    report = refine.cached(s)
    rng = np.random.default_rng(88)
    with db.connect() as con:
        for i in range(len(seeds), count):
            obj = s.model_copy(deep=True)
            obj.id = digest(str(i))[:16]
            ids.append(obj.id)
            obj.key = f"rgb/{i}.png"
            path = base / obj.key
            pixels = rng.integers(20, 212, (48, 48, 3), dtype="uint8")
            Image.fromarray(pixels).save(path)
            obj.paths["RGB"] = str(path)
            obj.source_signature = source_signature(obj)
            obj.mask_revision_hash = geometry_hash(obj)
            obj.optical_sha256 = digest(pixels.tobytes())
            obj.image_sha256 = digest(path.read_bytes())
            obj.phash = obj.optical_sha256[:16]
            obj.dhash = int(obj.image_sha256[:16], 16)
            obj.refinement["risk"] = "high" if i % 3 == 0 else "medium"
            suggestion = {
                **report["items"][0],
                "risk": obj.refinement["risk"],
                "reason": "范围变化大" if i % 3 == 0 else "",
            }
            cache(
                obj,
                {
                    **report,
                    "id": obj.id,
                    "source": obj.source_signature,
                    "items": [suggestion],
                },
            )
            con.execute(
                "insert into samples values(?,?)", (obj.id, obj.model_dump_json())
            )
            db.history_init(con, obj, snapshot(obj))
            db.index(con, obj)
    return ids


def backup(path):
    with db.connect() as src, sqlite3.connect(path) as dest:
        src.backup(dest)


def failed_job(ids):
    recipe = batch.Recipe(scope_mode="all_active", simulate=True, refinement_only=True)
    with db.connect() as con:
        con.execute(
            "insert into batch_jobs(id,recipe,state,created) values (?,?,?,?)",
            ("demo205", recipe.model_dump_json(), "partial", "2026-01-01"),
        )
        con.executemany(
            "insert into batch_job_items(job,seq,input,sid,error) values('demo205',?,?,?,?)",
            [
                (n, json.dumps({"sid": sid}), sid, "离线测试失败 " + str(n + 1))
                for n, sid in enumerate(ids[:205])
            ],
        )
    return "demo205"
