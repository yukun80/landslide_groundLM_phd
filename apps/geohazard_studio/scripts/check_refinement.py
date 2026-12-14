"""隔离试做。正式库只读，导出 20 张训练图四种提示方法的对照页。"""

import base64
import html
import os
import random
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

from backend import db
from backend.core import batch_runner as batch
from backend.core import cohort_planner as cp
from backend.core import mask_refinement as refine
from backend.core.instance_engine import source_signature
from backend.core.raster_engine import instance_pixels, observed, optical, png
from backend.core.sam2_service import sam
from backend.schemas import Instance, SampleRecord
from backend.settings import HOME, WORK, file_hash, offline, profile, write_json


def choose(path):
    groups = {}
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as con:
        for (
            row,
        ) in con.execute("""select s.record from samples s join cohort_members m on m.sid=s.id
                join cohort_plans c on m.cohort_id=c.id where c.name='benchmark_dev_1000' and c.deleted_at is null and m.split='train' order by s.id"""):
            s = SampleRecord.model_validate_json(row)
            if (
                s.source not in ("GDCLD", "mm-dataset")
                or s.split != "train"
                or s.revision
                or s.reviewed_hash
                or s.triage_status != "active"
                or not s.working_instances
                or s.refinement
                or s.mask_confirmation
            ):
                continue
            tiny = any(o.area_px <= 16 for o in s.working_instances)
            edge = any(
                x == 0 or y == 0 or u == s.width or v == s.height
                for x, y, u, v in [o.bbox for o in s.working_instances]
            )
            group = (
                "tiny"
                if tiny
                else ("multiple" if len(s.working_instances) > 1 else "one")
                + ("_edge" if edge else "_inner")
            )
            groups.setdefault((s.source, group), []).append(s)
    rng = random.Random(42)
    return [
        s
        for source in ("GDCLD", "mm-dataset")
        for kind in ("tiny", "multiple_edge", "multiple_inner", "one_edge", "one_inner")
        for s in rng.sample(groups[source, kind], 2)
    ]


def panel(raw, after):
    canvas = np.zeros((*raw.shape, 4), dtype=np.uint8)
    for pixels, color in [
        (raw & after, [255, 112, 79]),
        (after & ~raw, [255, 220, 57]),
        (raw & ~after, [255, 48, 147]),
    ]:
        opacity = 0.38 if color[1] == 112 else 0.8
        canvas[pixels] = [*color, round(255 * opacity)]
    return base64.b64encode(png(canvas.astype("uint8"))).decode()


def main():
    if (
        not profile
        or WORK.parent.name != "checks"
        or not offline()
        or WORK.is_symlink()
        or WORK.resolve().parent != HOME / "workspace/checks"
    ):
        raise ValueError("请在独立离线测试区运行")
    import torch

    if not torch.cuda.is_available() and os.getenv("SAM2_DEVICE") != "cpu":
        raise RuntimeError("显卡不可用")
    path = HOME / "workspace/database/studio.sqlite"
    start_hash = file_hash(path)
    samples = choose(path)
    hashes = {p: file_hash(Path(p)) for s in samples for p in s.paths.values()}
    db.init()
    if db.records():
        raise ValueError("请使用空白测试区")
    for s in samples:
        assert source_signature(s) == s.source_signature
        db.save(s, "import", {"test": "refinement"})
    plan = cp.Plan(name="精修对照 20", mode="full_active", splits=["train"])
    cid = cp.create(plan, cp.select(plan)[0]["fingerprint"])["cohort_id"]
    spec = batch.Recipe(
        scope_mode="cohort", cohort_id=cid, refinement_only=True, max_samples=20
    )
    preview = batch.preview_assessment(spec)
    assert preview["total"] == preview["counts"]["refine"] == 20, preview
    started = time.perf_counter()
    result = batch.status(batch.run(spec))
    wall = time.perf_counter() - started
    assert result["state"] == "completed" and not result["spent"], result
    repeat = batch.status(batch.run(spec))
    assert repeat["outcomes"] == {"reused": 20}, repeat
    with db.connect() as con:
        elapsed = dict(
            con.execute(
                "select sid,seconds from batch_job_items where job=?", (result["id"],)
            )
        )
    out = WORK / "comparison"
    out.mkdir(exist_ok=True)
    report = []
    pages = []
    for idx, s in enumerate(samples):
        s = db.get(s.id)
        assert not s.mask_confirmation and not s.revision
        valid = observed(s)
        occupied = instance_pixels(s, s.working_instances)
        rgb = optical(s)
        fields = {
            "id": s.id,
            "key": s.key,
            "source": s.source,
            "instances": len(s.working_instances),
            "methods": {},
        }
        title = html.escape(f"{idx + 1:02}  {s.source} · {s.key}")
        image = base64.b64encode(png(rgb)).decode()
        page = (
            f'<article data-rgb="data:image/png;base64,{image}"><h2>{title}</h2><div>'
        )
        for method, name in (
            ("raw", "A 原标注"),
            ("box", "B 外接框"),
            ("points", "C 点与框"),
            ("soft", "D 点框与软掩膜"),
        ):
            t = time.perf_counter()
            if method == "raw":
                rows = []
            elif method == "points":
                rows = refine.cached(s)["items"]
            else:
                rows = [
                    refine.suggest(
                        s,
                        o,
                        instance_pixels(s, [o]) & valid,
                        occupied,
                        valid,
                        method=method,
                    )
                    for o in s.working_instances
                ]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            changes = {
                r["instance_id"]: Instance.model_validate(r["proposal"])
                for r in rows
                if r.get("proposal")
            }
            pixels = instance_pixels(
                s, [changes.get(o.instance_id, o) for o in s.working_instances]
            )
            add = int((pixels & ~occupied).sum())
            remove = int((occupied & ~pixels).sum())
            fields["methods"][method] = {
                "seconds": round(
                    elapsed[s.id] if method == "points" else time.perf_counter() - t, 3
                ),
                "changed": len(changes),
                "added_px": add,
                "removed_px": remove,
                "risk": dict(Counter(r["risk"] for r in rows)),
                "items": [
                    {k: v for k, v in r.items() if k != "proposal"} for r in rows
                ],
            }
            page += f'<figure><figcaption>{name}</figcaption><img loading="lazy" alt="{name}" src="data:image/png;base64,{panel(occupied, pixels)}"><small>修改 {len(changes)} / {len(s.working_instances)} 个区域 · +{add} / −{remove} 像素</small></figure>'
        report.append(fields)
        pages.append(page + "</div></article>")
        print(title, s.refinement.get("risk"), flush=True)
    stats = {
        "batch_seconds": round(wall, 3),
        "risk": result["outcomes"],
        "reused": repeat["outcomes"]["reused"],
        "images": len(report),
        "instances": sum(r["instances"] for r in report),
        "seed": 42,
        "device": sam.device,
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if torch.cuda.is_available()
        else None,
        "raw_files": len(hashes),
        "original_unchanged": file_hash(path) == start_hash
        and all(file_hash(Path(p)) == h for p, h in hashes.items()),
        "methods": {
            m: {
                k: round(sum(r["methods"][m][k] for r in report), 3)
                for k in ("seconds", "changed", "added_px", "removed_px")
            }
            for m in ("box", "points", "soft")
        },
    }
    assert stats["original_unchanged"]
    write_json(out / "results.json", {"summary": stats, "samples": report})
    write_gallery(out, pages)
    print(stats)


def write_gallery(out: Path, pages: list[str]):
    # 大于 2 MB 的图片地址可能被浏览器从样式变量中丢弃。每张底图只嵌入一次。
    (out / "review.html").write_text(
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SAM-2 掩膜精修对照 · GeoHazard Studio</title><style>
    body{margin:0;background:#f1f5f9;color:#182b49;font:16px/1.5 system-ui}header{background:#0f2942;color:white;padding:20px 3vw}
    h1{font-size:22px}h2{font-size:16px;overflow-wrap:anywhere}article{margin:20px 2vw;padding:14px 2vw;background:white;border-radius:14px}
    div{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}span{display:block;position:relative}span img+img{position:absolute;inset:0}img{width:100%;display:block;cursor:zoom-in;image-rendering:pixelated}
    figure{margin:0}figcaption{font-weight:bold;margin-bottom:8px}small{color:#475569}dialog{padding:0;width:min(90vw,90vh);border:0}dialog img{cursor:zoom-out}dialog img+img:active{opacity:0}dialog::backdrop{background:#0f2942dd}
    @media(max-width:900px){div{grid-template-columns:repeat(2,1fr)}}</style>
    <header><h1>GeoHazard Studio　/　SAM-2 精修对照</h1>20 张训练图 · 仅展示候选，未采用。点击图片放大，按住放大图查看光学原图，再次点击关闭。<br>
    <b style="color:#ff907b">● 共同区域</b>　<b style="color:#ffdc39">● 建议新增</b>　<b style="color:#ff69b8">● 建议删除</b>　变化量不代表准确度。</header>
    <dialog onclick="this.close()"></dialog>"""
        + "".join(pages)
        + """<script>
    const d = document.querySelector('dialog');
    for (const overlay of document.querySelectorAll('figure img')) {
      const stack = document.createElement('span');
      const photo = new Image();
      photo.alt = '光学底图';
      photo.src = overlay.closest('article').dataset.rgb;
      overlay.replaceWith(stack);
      stack.append(photo, overlay);
      stack.onclick = () => {
        d.replaceChildren(stack.cloneNode(true));
        d.showModal();
      };
    }
    </script></html>"""
    )


if __name__ == "__main__":
    main()
