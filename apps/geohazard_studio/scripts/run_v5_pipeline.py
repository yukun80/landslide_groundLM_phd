"""v5 模态白名单标注管线批跑 CLI：支持 60 条分层灰度试跑、695 条全量批跑与离线 HTML 抽检页。"""

import argparse
import base64
import html
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
else:
    pass

from backend import db
from backend.core import (
    annotations,
    benchmark_exporter,
    evidence_schema,
    llm_providers,
    model_requests,
    osm_gis_engine,
    provider_profiles,
    quality_gates,
    som_renderer,
    text_renderer,
)
from backend.core.hazard_taxonomy import require
from backend.schemas import SampleRecord
from backend.settings import WORK, digest, write_json

DEFAULT_COHORT_ID: str = "cd70211d4c524034"


def load_confirmed_samples(cohort_id: str) -> list[SampleRecord]:
    with db.connect() as con:
        rows = con.execute(
            """SELECT s.record, c.summary FROM samples s
               JOIN catalog c ON c.id = s.id
               JOIN cohort_members m ON m.sid = s.id
               WHERE m.cohort_id = ?
               ORDER BY m.ordinal""",
            (cohort_id,),
        ).fetchall()
    selected: list[SampleRecord] = []
    for raw_record, raw_summary in rows:
        summary = json.loads(raw_summary)
        if summary.get("mask_state") == "confirmed":
            selected.append(SampleRecord.model_validate_json(raw_record))
        else:
            pass
    return selected


def select_stratified_pilot(
    samples: list[SampleRecord], per_source: int, seed: int = 42
) -> list[SampleRecord]:
    """按来源（GDCLD / landslide4sense / mm-dataset）各等额分层抽取（覆盖 split 与面积档位），跳过已人工通过记录。"""
    grouped: dict[str, list[SampleRecord]] = {}
    for sample in samples:
        if sample.review.status in ("Approved", "Abstain"):
            continue
        else:
            pass
        grouped.setdefault(sample.source, []).append(sample)
    picked: list[SampleRecord] = []
    for source in sorted(grouped):
        pool = grouped[source]
        # 按 split + 面积分档 + 稳定哈希排序后轮转抽取，保证各类占比均衡覆盖。
        buckets: dict[tuple[str, int], list[SampleRecord]] = {}
        for item in pool:
            area_bin = 0 if item.fraction < 0.05 else (1 if item.fraction < 0.20 else 2)
            buckets.setdefault((item.split, area_bin), []).append(item)
        for bucket in buckets.values():
            bucket.sort(key=lambda r: digest(f"{seed}:{r.id}"))
        keys = sorted(buckets)
        chosen: list[SampleRecord] = []
        cursor = 0
        while len(chosen) < min(per_source, len(pool)):
            bucket = buckets[keys[cursor % len(keys)]]
            if bucket:
                chosen.append(bucket.pop(0))
            else:
                pass
            cursor += 1
            if not any(buckets.values()):
                break
            else:
                pass
        picked.extend(chosen)
    return picked


def load_v4_snapshot_map() -> dict[str, dict[str, object]]:
    path = WORK / "backups/v4_dual_local_695_snapshot.jsonl"
    if not path.is_file():
        return {}
    else:
        pass
    mapping: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                mapping[row["id"]] = row
            else:
                pass
    return mapping


def process_one(
    sample: SampleRecord,
    *,
    profile_name: str,
    simulated: bool,
    dry_run: bool,
    maximum_calls: int,
) -> dict[str, object]:
    started = time.monotonic()
    facts = osm_gis_engine.facts(sample)
    overlay = som_renderer.clean_optical_overlay(sample)
    thumb_b64, _, encoded_size = model_requests.prepare_image_jpeg_base64(
        overlay, max_image_edge=360, jpeg_quality=82
    )
    if dry_run:
        response = llm_providers.draft(sample, facts, "local", simulated=False)
    else:
        response = llm_providers.draft(
            sample,
            facts,
            profile_name,
            simulated=simulated,
            job="",
            maximum=maximum_calls,
        )
    elapsed_s = round(time.monotonic() - started, 3)
    # 同步预演反事实模态遮挡视图（0 额外 API 消耗），便于抽检核查跨模态诚实拒答。
    hazard_name = require(sample.hazard_type)["name"]
    ev_obj = evidence_schema.AtomicEvidence.model_validate(response["atomic_evidence"])
    dropout_previews: list[dict[str, object]] = []
    for subset in benchmark_exporter.subsets(sample):
        if set(subset) == set(sample.available_modalities):
            continue
        else:
            pass
        sub_facts = benchmark_exporter.filtered(facts, subset)
        sub_rendered = text_renderer.render_v5(
            facts=sub_facts,
            evidence=ev_obj,
            hazard_name=hazard_name,
            triage_status=sample.triage_status,
        )
        sub_errors = quality_gates.validate_rendered_answers(
            dict(sub_rendered["answers"]), sub_facts
        )
        dropout_previews.append(
            {
                "modalities": subset,
                "calibration_modes": sub_facts.calibration_modes,
                "abstention_manifest": sub_facts.abstention_manifest,
                "report_3layer": sub_rendered["report_3layer"],
                "gate_errors": sub_errors,
            }
        )
    return {
        "id": sample.id,
        "key": sample.key,
        "source": sample.source,
        "split": sample.split,
        "size": f"{sample.width}x{sample.height}",
        "encoded_thumb_size": f"{encoded_size[0]}x{encoded_size[1]}",
        "available_modalities": sample.available_modalities,
        "spatial": facts.spatial,
        "calibration_modes": facts.calibration_modes,
        "abstention_manifest": facts.abstention_manifest,
        "physical": facts.physical,
        "response": response,
        "dropout_previews": dropout_previews,
        "elapsed_seconds": elapsed_s,
        "thumb_jpeg_b64": thumb_b64,
        "mask_revision_hash": sample.mask_revision_hash,
    }


def render_spotcheck_html(
    items: list[dict[str, object]],
    report: dict[str, object],
    v4_map: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    cards_html: list[str] = []
    for idx, item in enumerate(items, 1):
        resp = item["response"]
        gate = resp["gate_report"]
        ev = resp["atomic_evidence"]
        vis = ev.get("visual") or {}
        usage = resp.get("usage") or {}
        queue = str(gate.get("review_queue", ""))
        src = str(item["source"])
        phys = item["physical"]
        insar = (phys.get("InSAR") or {}).get("contrast") or {}
        dem = phys.get("DEM") or {}
        dem_slope = dem.get("slope_deg") or {}
        v4_old = v4_map.get(str(item["id"])) or {}
        v4_t5 = (v4_old.get("review") or {}).get("answers", {}).get("T5", "（无旧版记录）")
        v4_t1 = (v4_old.get("review") or {}).get("answers", {}).get("T1", "")

        phys_lines: list[str] = [
            f"分辨率层级：{item['spatial'].get('resolution_tier')} | 策略角色：{item['spatial'].get('policy_role')}",
            f"空间分布：{item['spatial'].get('instance_count')} 处 · {item['spatial'].get('primary_grid_position')} · {item['spatial'].get('area_grade_label')} ({item['spatial'].get('area_ratio', 0)*100:.2f}%)",
            f"定标状态：DEM={item['calibration_modes'].get('DEM')} | InSAR={item['calibration_modes'].get('InSAR')}",
        ]
        if dem_slope.get("count"):
            phys_lines.append(
                f"定量 DEM：高差 {dem.get('relief_m', 0):.0f}m · 均坡 {dem_slope['mean']:.1f}° (P90 {dem_slope.get('p90', 0):.1f}°, >25°占 {dem_slope.get('steep_ratio_gt25', 0)*100:.0f}%, {dem_slope.get('slope_grade')})"
            )
        else:
            pass
        if insar:
            phys_lines.append(
                f"对称 InSAR：{insar.get('contrast_level')} / sign={insar.get('relative_sign')} / trigger={insar.get('anomaly_trigger')} / ref={insar.get('contrast_reference')} (z={insar.get('robust_zscore', 0):.2f}, p90z={insar.get('p90_zscore', 0):.2f}, mad={insar.get('mad_bg', 0):.4f})"
            )
        else:
            pass
        phys_lines.append("拒答清单：" + ", ".join(item["abstention_manifest"]))

        slot_rows = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(vis.get(k, '')))}</td></tr>"
            for k in (
                "surface_cover",
                "tone_contrast",
                "plan_shape",
                "boundary_clarity",
                "micro_features",
                "confusion_risk",
                "optical_visibility",
                "visual_summary",
            )
        )
        dropout_html = ""
        for dp in item["dropout_previews"]:
            dropout_html += (
                f"<details><summary>反事实遮挡视图 {'+'.join(dp['modalities'])} "
                f"（门禁错误 {len(dp['gate_errors'])}）</summary>"
                f"<pre>{html.escape(dp['report_3layer'])}</pre></details>"
            )
        badge_cls = (
            "badge-fail"
            if queue == "gate_failed"
            else (
                "badge-conflict"
                if queue == "high_value_conflict"
                else ("badge-soft" if queue == "soft_flagged" else "badge-ok")
            )
        )
        cards_html.append(
            f"""
            <article class="card" data-source="{html.escape(src)}" data-queue="{html.escape(queue)}">
              <header>
                <strong>#{idx} · {html.escape(src)} · {html.escape(str(item['split']))} · {html.escape(str(item['size']))}</strong>
                <span class="badge {badge_cls}">{html.escape(queue)} (尝试 {gate.get('attempts')} 次)</span>
                <small>{html.escape(str(item['key']))} | Tokens: {usage.get('prompt_tokens',0)}+{usage.get('completion_tokens',0)}={usage.get('total_tokens',0)} | {item['elapsed_seconds']}s {'[cached]' if resp.get('cached') else ''}</small>
              </header>
              <div class="grid">
                <div>
                  <img src="data:image/jpeg;base64,{item['thumb_jpeg_b64']}" alt="overlay" />
                  <div class="box"><b>确定性物理与边界</b><pre>{html.escape(chr(10).join(phys_lines))}</pre></div>
                  <div class="box"><b>VLM 原子视觉槽位</b><table>{slot_rows}</table></div>
                </div>
                <div>
                  <div class="box"><b>v5 洁净三段式（T5 / report_3layer）</b><pre>{html.escape(resp['report_3layer'])}</pre></div>
                  <div class="box"><b>T1 / T2 / T3(applicable={resp['t3_applicable']})</b>
                    <pre>T1: {html.escape(resp['answers']['T1'])}\nT2: {html.escape(resp['answers']['T2'])}\nT3: {html.escape(resp['answers']['T3'] or '(留空)')}</pre>
                  </div>
                  {dropout_html}
                  <details><summary>对照：旧版 v4 dual_local 文本</summary>
                    <pre>T1: {html.escape(str(v4_t1))}\nT5:\n{html.escape(str(v4_t5))}</pre>
                  </details>
                </div>
              </div>
            </article>
            """
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>GeoHazard Studio v5 灰度抽检报告（{report['total_samples']} 例）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f3f6fa; color: #162436; }}
  .summary {{ background: #fff; padding: 16px 20px; border-radius: 10px; box-shadow: 0 1px 4px rgba(0,0,0,.08); margin-bottom: 16px; }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0; }}
  .filters button {{ padding: 6px 12px; border: 1px solid #c5d2e0; border-radius: 6px; background: #fff; cursor: pointer; }}
  .filters button.active {{ background: #1e4e79; color: #fff; border-color: #1e4e79; }}
  .card {{ background: #fff; border-radius: 10px; padding: 14px; margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }}
  .card header {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; border-bottom: 1px solid #e5ecf4; padding-bottom: 8px; margin-bottom: 12px; }}
  .grid {{ display: grid; grid-template-columns: 390px 1fr; gap: 16px; }}
  img {{ width: 100%; max-width: 360px; border-radius: 6px; border: 1px solid #d5e0ec; display: block; margin-bottom: 10px; }}
  .box {{ background: #f8fafd; border: 1px solid #e2eaf3; border-radius: 6px; padding: 8px 10px; margin-bottom: 10px; }}
  pre {{ white-space: pre-wrap; word-break: break-word; margin: 6px 0 0; font-size: 13px; line-height: 1.5; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  td {{ border-bottom: 1px solid #e5ecf4; padding: 3px 6px; vertical-align: top; }}
  td:first-child {{ font-weight: 600; width: 135px; color: #36506b; }}
  .badge {{ padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }}
  .badge-ok {{ background: #e6f6ec; color: #166534; }}
  .badge-soft {{ background: #fef3c7; color: #92400e; }}
  .badge-conflict {{ background: #dbeafe; color: #1e40af; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  details {{ margin-top: 6px; font-size: 13px; }}
</style>
</head>
<body>
  <section class="summary">
    <h2>GeoHazard Studio v5 灰度试跑抽检页</h2>
    <p>模型配置：<b>{html.escape(str(report['profile']))}</b> ({html.escape(str(report['model']))}) · 样本数：<b>{report['total_samples']}</b> ·
       硬门禁通过率：<b>{report['gate_pass_rate']*100:.1f}%</b>（一次通过 {report['first_pass_rate']*100:.1f}%）·
       总 Token：<b>{report['tokens']['total_tokens']}</b>（输入 {report['tokens']['prompt_tokens']} / 输出 {report['tokens']['completion_tokens']}）·
       预估 695 条总 Token：<b>{report['estimated_695_total_tokens']}</b></p>
    <p>分流统计：{html.escape(json.dumps(report['review_queues'], ensure_ascii=False))} ·
       来源分布：{html.escape(json.dumps(report['by_source'], ensure_ascii=False))}</p>
    <div class="filters">
      <button class="active" onclick="filterCards('all', this)">全部 ({report['total_samples']})</button>
      <button onclick="filterCards('src:GDCLD', this)">GDCLD</button>
      <button onclick="filterCards('src:landslide4sense', this)">landslide4sense</button>
      <button onclick="filterCards('src:mm-dataset', this)">mm-dataset</button>
      <button onclick="filterCards('q:high_value_conflict', this)">高价值光学-形变冲突</button>
      <button onclick="filterCards('q:soft_flagged', this)">软告警</button>
      <button onclick="filterCards('q:gate_failed', this)">门禁失败</button>
    </div>
  </section>
  {''.join(cards_html)}
<script>
function filterCards(mode, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card').forEach(c => {{
    if (mode === 'all') c.style.display = '';
    else if (mode.startsWith('src:')) c.style.display = c.dataset.source === mode.slice(4) ? '' : 'none';
    else if (mode.startsWith('q:')) c.style.display = c.dataset.queue === mode.slice(2) ? '' : 'none';
  }});
}}
</script>
</body>
</html>"""
    output_path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-id", default=DEFAULT_COHORT_ID)
    parser.add_argument("--profile", default="")
    parser.add_argument("--pilot", type=int, default=60, help="分层灰度总数（三来源均分）；0 表示全量 695")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-calls", type=int, default=200)
    parser.add_argument("--write-db", action="store_true", help="将通过门禁的结果写回 studio.sqlite（默认灰度只落盘报告与缓存）")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    db.init()
    profile_name = args.profile or provider_profiles.default_profile_name()
    cfg = provider_profiles.get_profile(profile_name)
    all_confirmed = load_confirmed_samples(args.cohort_id)
    if args.pilot > 0:
        per_source = max(1, args.pilot // 3)
        selected = select_stratified_pilot(all_confirmed, per_source, args.seed)
        out_dir = Path(args.out_dir) if args.out_dir else WORK / f"logs/v5_pilot{len(selected)}"
    else:
        selected = [s for s in all_confirmed if s.review.status not in ("Approved", "Abstain")]
        out_dir = Path(args.out_dir) if args.out_dir else WORK / "logs/v5_full695"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loaded {len(all_confirmed)} confirmed samples; selected {len(selected)} "
        f"(profile={cfg.name}, model={cfg.model}, concurrency={args.concurrency}, write_db={args.write_db})",
        flush=True,
    )
    results: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    started_all = time.monotonic()
    workers = max(1, min(args.concurrency, cfg.max_concurrency))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                process_one,
                sample,
                profile_name=cfg.name,
                simulated=args.simulate,
                dry_run=args.dry_run,
                maximum_calls=args.max_calls,
            ): sample
            for sample in selected
        }
        done_count = 0
        for fut in as_completed(future_map):
            sample = future_map[fut]
            done_count += 1
            try:
                item = fut.result()
                results.append(item)
                gate = item["response"]["gate_report"]
                print(
                    f"[{done_count}/{len(selected)}] {sample.source} {sample.id} "
                    f"queue={gate['review_queue']} attempts={gate['attempts']} "
                    f"tokens={item['response']['usage']['total_tokens']} "
                    f"{'[cached]' if item['response']['cached'] else ''}",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"id": sample.id, "source": sample.source, "error": str(exc)})
                print(
                    f"[{done_count}/{len(selected)}] ERROR {sample.source} {sample.id}: {exc}",
                    flush=True,
                )

    results.sort(key=lambda r: (str(r["source"]), str(r["id"])))

    if args.write_db and not args.dry_run:
        written = 0
        for item in results:
            sample = db.get(str(item["id"]))
            if sample.review.status in ("Approved", "Abstain") or sample.manual_text:
                continue
            else:
                pass
            facts = annotations.observe(sample)
            expected = annotations.basis(sample, facts, None)
            annotations.finish(sample, item["response"], "", expected, None)
            written += 1
        print(f"Written {written} v5 records into studio.sqlite", flush=True)
    else:
        pass

    prompt_tok = sum(int(r["response"]["usage"]["prompt_tokens"]) for r in results)
    comp_tok = sum(int(r["response"]["usage"]["completion_tokens"]) for r in results)
    total_tok = sum(int(r["response"]["usage"]["total_tokens"]) for r in results)
    passed = sum(1 for r in results if r["response"]["gate_report"]["passed"])
    first_pass = sum(
        1
        for r in results
        if r["response"]["gate_report"]["passed"]
        and int(r["response"]["gate_report"]["attempts"]) == 1
    )
    dropout_gate_errors = sum(
        len(dp["gate_errors"]) for r in results for dp in r["dropout_previews"]
    )
    queues = Counter(str(r["response"]["gate_report"]["review_queue"]) for r in results)
    by_source = Counter(str(r["source"]) for r in results)
    insar_levels = Counter(
        str(((r["physical"].get("InSAR") or {}).get("contrast") or {}).get("contrast_level", ""))
        for r in results
        if r["source"] == "mm-dataset"
    )
    insar_signs = Counter(
        str(((r["physical"].get("InSAR") or {}).get("contrast") or {}).get("relative_sign", ""))
        for r in results
        if r["source"] == "mm-dataset"
    )
    n_ok = max(1, len(results))
    report = {
        "issued_at": datetime.now(UTC).isoformat(),
        "profile": cfg.name,
        "model": cfg.model,
        "base_url": cfg.base_url,
        "dry_run": args.dry_run,
        "simulated": args.simulate,
        "write_db": args.write_db,
        "total_selected": len(selected),
        "total_samples": len(results),
        "error_count": len(errors),
        "errors": errors,
        "elapsed_seconds": round(time.monotonic() - started_all, 2),
        "gate_passed": passed,
        "gate_pass_rate": round(passed / n_ok, 4),
        "first_pass": first_pass,
        "first_pass_rate": round(first_pass / n_ok, 4),
        "dropout_views_checked": sum(len(r["dropout_previews"]) for r in results),
        "dropout_gate_errors": dropout_gate_errors,
        "review_queues": dict(queues),
        "by_source": dict(by_source),
        "mm_insar_contrast_levels": dict(insar_levels),
        "mm_insar_relative_signs": dict(insar_signs),
        "tokens": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "total_tokens": total_tok,
            "avg_per_sample": round(total_tok / n_ok, 1),
        },
        "estimated_695_total_tokens": int(round(total_tok / n_ok * 693)),
    }

    jsonl_path = out_dir / "results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for item in results:
            clean = {k: v for k, v in item.items() if k != "thumb_jpeg_b64"}
            stream.write(json.dumps(clean, ensure_ascii=False) + "\n")
    report_path = out_dir / "report.json"
    write_json(report_path, report)
    html_path = out_dir / "spotcheck.html"
    render_spotcheck_html(results, report, load_v4_snapshot_map(), html_path)
    print(f"\nReport saved: {report_path}")
    print(f"Spotcheck HTML: {html_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(2)
    else:
        pass


if __name__ == "__main__":
    main()
