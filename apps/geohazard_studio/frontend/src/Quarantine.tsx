import { useState, useEffect } from "react";
import { ShieldAlert } from "lucide-react";
import { api, Sample, disposition, flagNames, labels } from "./api";
import type { ToolProps } from "./StudioTools";
export function Quarantine({ notify, go, config }: ToolProps) {
  const [history, onlyHistory] = useState(false);
  const [status, filter] = useState("quarantined"),
    [src, source] = useState(""),
    [items, show] = useState<Sample[]>([]),
    [sources, setSources] = useState<string[]>([]),
    [num, turn] = useState(1),
    [total, size] = useState(0),
    [selected, pick] = useState<string[]>([]),
    [tick, reload] = useState(0),
    [reviewer, sign] = useState(""),
    [reason, note] = useState(""),
    [busy, wait] = useState(false);
  useEffect(() => {
    let live = true;
    pick([]);
    show([]);
    api(
      "/samples?sort=risk&page_size=24&page=" +
        num +
        "&triage=" +
        status +
        "&source=" +
        encodeURIComponent(src) +
        (history ? "&quality=historical" : ""),
    )
      .then((r) => {
        if (live) {
          size(r.total);
          show(r.items);
          setSources(Object.keys(r.sources));
        }
      })
      .catch((e) => notify(String(e), true));
    return () => {
      live = false;
    };
  }, [num, src, status, tick, history]);
  async function decide(next: string) {
    wait(true);
    try {
      const res = await api("/triage", "POST", {
        status: next,
        reviewer,
        reason: reason || disposition[next],
        ids: selected,
        versions: Object.fromEntries(items.map((s) => [s.id, s.version])),
      });
      note("");
      notify(res.count + " 张已转为" + disposition[next]);
      turn(1);
      reload(tick + 1);
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <section>
        <div className="actions">
          <select
            aria-label="处置状态"
            value={status}
            onChange={(e) => {
              filter(e.target.value);
              turn(1);
            }}
          >
            {Object.entries(disposition).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <select
            aria-label="筛选目录"
            value={src}
            onChange={(e) => {
              source(e.target.value);
              turn(1);
            }}
          >
            <option value="">全部来源</option>
            {sources.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
          <label className="inline">
            <input
              type="checkbox"
              checked={history}
              onChange={(e) => {
                onlyHistory(e.target.checked);
                turn(1);
              }}
            />
            仅历史待复核
          </label>
          <button
            onClick={() =>
              pick(
                selected.length === items.length ? [] : items.map((s) => s.id),
              )
            }
          >
            本页全选
          </button>
          <b>
            已选 {selected.length} / 共 {total} 张
          </b>
          <input
            placeholder="处理人"
            value={reviewer}
            onChange={(e) => sign(e.target.value)}
          />
          <input
            list="reasons"
            placeholder="填写或选择原因"
            value={reason}
            onChange={(e) => note(e.target.value)}
          />
          <datalist id="reasons">
            {Object.values(flagNames).map((v) => (
              <option key={v}>{v}</option>
            ))}
          </datalist>
        </div>
        <div className="actions">
          {[
            "excluded_invalid",
            "valid_negative",
            "abstain_quality",
            "active",
          ].map((k, i) => (
            <button
              className={i === 0 ? "danger" : ""}
              key={k}
              disabled={
                !selected.length ||
                busy ||
                !reviewer.trim() ||
                (!i && !reason.trim())
              }
              onClick={() => decide(k)}
            >
              {
                [
                  "批量确认排除",
                  "批量转为有效负样本",
                  "批量转为质量拒答",
                  "放回正常队列",
                ][i]
              }
            </button>
          ))}
        </div>
        <small>
          填入处理人后可批量处置。排除须提供原因，原文件始终保留。有效负样本须没有正例。
        </small>
      </section>
      <div className="triageGrid">
        {items.map((s) => (
          <section
            key={s.id}
            className={selected.includes(s.id) ? "picked" : ""}
          >
            <label>
              <div className="thumb">
                {s.quality_metrics.readable === false ? (
                  <ShieldAlert />
                ) : (
                  <img
                    loading="lazy"
                    src={"/api/samples/" + s.id + "/thumbnail"}
                    alt={s.key}
                  />
                )}
              </div>
              <span>
                <input
                  type="checkbox"
                  checked={selected.includes(s.id)}
                  onChange={(e) =>
                    pick(
                      e.target.checked
                        ? [...selected, s.id]
                        : selected.filter((k) => k !== s.id),
                    )
                  }
                />{" "}
                {s.key}
              </span>
            </label>
            <small>
              {s.source} · {config.hazards[s.hazard_type]?.name}
            </small>
            {s.historical_review?.id && (
              <small>
                历史待复核 · {s.historical_review.id} · 原
                {labels[s.historical_review.original_split || ""] || "划分未知"}{" "}
                · 现{labels[s.split]}
                {s.historical_review.screening_iou != null &&
                  " · 旧筛查 IoU " + s.historical_review.screening_iou}
                {s.historical_review.defect_tags?.length
                  ? " · " + s.historical_review.defect_tags.join("、")
                  : ""}
              </small>
            )}
            <div>
              {s.image_flags.map((f) => (
                <span className="flag" key={f}>
                  {flagNames[f] || f}
                </span>
              ))}
            </div>
            <small>
              清晰度 {s.quality_metrics.blur_score ?? "—"} · 噪声{" "}
              {s.quality_metrics.noise_score ?? "—"} · 有效{" "}
              {Math.round(Number(s.quality_metrics.valid_ratio || 0) * 100)}%
            </small>
            {s.quality_reason && <p>{s.quality_reason}</p>}
            <button
              disabled={s.quality_metrics.readable === false}
              onClick={() => go(1, s)}
            >
              查看原图与标注
            </button>
          </section>
        ))}
      </div>
      {!items.length && <p className="empty">当前范围没有符合条件的图像</p>}
      <div className="actions">
        <button disabled={num === 1} onClick={() => turn(num - 1)}>
          上一页
        </button>
        第 {num} 页
        <button disabled={num * 24 >= total} onClick={() => turn(num + 1)}>
          下一页
        </button>
      </div>
    </>
  );
}
