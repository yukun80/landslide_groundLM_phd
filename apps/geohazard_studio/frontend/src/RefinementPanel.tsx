import { useEffect, useState } from "react";
import { api, pathOf, Sample, Instance, Notify, Settings } from "./api";
import type { Runner } from "./Desk";
import "./styles/refinement.css";

export type Suggestion = {
  instance_id: number;
  proposal?: Instance;
  before: number;
  after?: number;
  iou?: number;
  reason: string;
  risk: string;
};
export const maskLabels: Record<string, string> = {
  pending: "全部待确认",
  new: "未精修",
  suggested: "已有精修建议",
  high: "高风险",
  medium: "中风险",
  low: "低风险",
  manual: "需人工核对",
  failed: "精修失败",
  confirmed: "掩膜已确认",
  blocked: "已拦截",
};

export function RefinementPanel({
  s,
  selected,
  pick,
  update,
  config,
  notify,
  run,
  disabled,
  simulate,
  overlay,
  next,
}: {
  s: Sample;
  selected?: number;
  pick: (id?: number) => void;
  update: (s: Sample) => void;
  config: Settings;
  notify: Notify;
  run: Runner;
  disabled: boolean;
  simulate: boolean;
  overlay: (rows: Suggestion[]) => void;
  next: () => Promise<void>;
}) {
  const [rows, setRows] = useState<Suggestion[]>([]);
  const [checked, check] = useState<number[]>([]);
  const [show, compare] = useState(true);
  const [loading, wait] = useState(false);
  const [reviewer, sign] = useState(
    () => sessionStorage.getItem("maskReviewer") || s.review.reviewer,
  );
  const [advance, auto] = useState(
    () => sessionStorage.getItem("maskAdvance") === "yes",
  );
  const key = s.refinement?.key || "";
  const url = pathOf(s);
  const confirmed =
    s.mask_confirmation?.revision === s.revision ||
    s.mask_state === "confirmed" ||
    ["valid_negative", "abstain_quality"].includes(s.triage_status);
  useEffect(() => {
    let active = true;
    check([]);
    setRows([]);
    compare(true);
    if (key) {
      wait(true);
      api(url + "/refinement")
        .then((result) => {
          if (
            active &&
            result.id === s.id &&
            result.revision === s.revision &&
            result.key === key
          )
            setRows(result.items);
        })
        .catch((e) => {
          if (active) notify(String(e), true);
        })
        .finally(() => {
          if (active) wait(false);
        });
    } else wait(false);
    return () => {
      active = false;
    };
  }, [s.id, s.revision, key]);
  useEffect(() => {
    overlay(show ? rows : []);
    return () => overlay([]);
  }, [rows, show]);
  if (confirmed)
    return (
      <section className="maskPanel">
        <b>掩膜已确认</b>
        <small>更改标注后需重新核对。</small>
      </section>
    );
  if (s.triage_status !== "active" || s.review.status === "Rejected")
    return null;
  const available = rows.filter((r) => r.proposal).map((r) => r.instance_id);
  const locked = loading || disabled;
  const canRun =
    !locked && !!s.working_instances.length && (config.sam || simulate);
  const change = { version: s.version, revision: s.revision };
  function generate(id?: number) {
    run("正在生成精修建议", async () => {
      const result = await api<Sample>(url + "/refinement", "POST", {
        ...change,
        simulate,
        instance_id: id,
      });
      update(result);
      compare(true);
      notify("建议已保存，核对后再决定是否采用");
    });
  }
  function confirmMask(accept: number[]) {
    run("确认掩膜", async () => {
      const result = await api<Sample>(url + "/confirm-mask", "POST", {
        ...change,
        reviewer,
        key,
        accept,
      });
      sessionStorage.setItem("maskReviewer", reviewer.trim());
      update(result);
      notify(
        accept.length
          ? "已采用所选建议并确认整图，旧文字需复核"
          : "已保留当前标注并确认整图",
      );
      if (advance) await next();
    });
  }
  return (
    <section className="maskPanel">
      <div className="row">
        <h3>SAM-2 掩膜精修</h3>
        <small className={s.refinement?.risk === "high" ? "risk r1" : ""}>
          {maskLabels[s.refinement?.risk || ""] || "待确认"}
        </small>
      </div>
      <div className="actions">
        <button disabled={!canRun} onClick={() => generate()}>
          精修当前图像
        </button>
        <button
          disabled={!canRun || selected === undefined}
          onClick={() => generate(selected)}
        >
          精修选中实例
        </button>
      </div>
      {!config.sam && !simulate && (
        <small>未配置 SAM-2，仍可手工修改或确认。</small>
      )}
      {loading && <small>正在载入建议…</small>}
      {!!rows.length && (
        <>
          <label className="inline">
            <input
              type="checkbox"
              checked={show}
              onChange={(e) => compare(e.target.checked)}
            />
            查看精修差异
          </label>
          <small className="diffKey">
            <i />
            共同区域 <i />
            建议新增 <i />
            建议删除
          </small>
          <div className="maskRows">
            {rows.map((row) => (
              <div
                key={row.instance_id}
                className={row.instance_id === selected ? "picked" : ""}
              >
                <input
                  type="checkbox"
                  aria-label={"采用实例 " + row.instance_id}
                  disabled={!row.proposal || locked}
                  checked={checked.includes(row.instance_id)}
                  onChange={(e) =>
                    check(
                      e.target.checked
                        ? [...checked, row.instance_id]
                        : checked.filter((i) => i !== row.instance_id),
                    )
                  }
                />
                <button onClick={() => pick(row.instance_id)}>
                  <b>
                    #{row.instance_id} · {maskLabels[row.risk]}
                  </b>{" "}
                  {row.reason}
                  {row.after != null && (
                    <small>
                      {row.before} → {row.after} 像素 · 重合{" "}
                      {Math.round(100 * row.iou!)}%
                    </small>
                  )}
                </button>
              </div>
            ))}
          </div>
          <div className="row">
            <button
              disabled={locked || !available.length}
              onClick={() =>
                check(checked.length === available.length ? [] : available)
              }
            >
              {checked.length && checked.length === available.length
                ? "取消全选"
                : "选择整图建议"}
            </button>
            <small>未选区域保留现状</small>
          </div>
        </>
      )}
      <label>
        掩膜核对人
        <input
          value={reviewer}
          onChange={(e) => sign(e.target.value)}
          placeholder="姓名或工号"
          maxLength={80}
        />
      </label>
      <label className="inline">
        <input
          type="checkbox"
          checked={advance}
          onChange={(e) => {
            auto(e.target.checked);
            sessionStorage.setItem(
              "maskAdvance",
              e.target.checked ? "yes" : "no",
            );
          }}
        />
        确认掩膜后进入下一张待核对图
      </label>
      {!!available.length && (
        <button
          className="primary"
          disabled={locked || !reviewer.trim() || !checked.length}
          onClick={() => confirmMask(checked)}
        >
          采用所选 {checked.length} 项并确认整图
        </button>
      )}
      <button
        disabled={
          locked ||
          !reviewer.trim() ||
          !!checked.length ||
          !!(s.original_missing && !s.working_instances.length)
        }
        onClick={() => confirmMask([])}
      >
        保留当前掩膜并确认
      </button>
      {disabled && <small>请先保存或取消当前编辑。</small>}
    </section>
  );
}
