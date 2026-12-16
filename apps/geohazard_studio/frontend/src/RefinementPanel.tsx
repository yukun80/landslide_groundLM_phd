import { createPortal } from "react-dom";
import { useEffect, useRef, useState } from "react";
import { ReviewContext, submitOnce } from "./maskQueue";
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
  footer,
  sourceReview,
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
  sourceReview?: ReviewContext;
  next?: (action: "advance" | "skip") => Promise<void>;
  footer: HTMLDivElement | null;
}) {
  const [rows, setRows] = useState<Suggestion[]>([]);
  const [checked, check] = useState<number[]>([]);
  const operation = useRef({ choice: "", id: "" });
  const [show, compare] = useState(true);
  const [loading, wait] = useState(false);
  const key = s.refinement?.key || "";
  const url = pathOf(s);
  const confirmed = s.mask_state === "confirmed";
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
        {s.mask_confirmation?.reviewer && (
          <small>核对记录 · {s.mask_confirmation.reviewer}</small>
        )}
        <small>更改标注后需重新核对。</small>
        {s.mask_confirmation?.decision === "keep" && (
          <button
            disabled={disabled}
            onClick={() => {
              if (confirm("撤回本次确认，保留已保存的边界。继续吗？"))
                run("撤回确认", async () => {
                  update(
                    await api<Sample>(
                      url + "/withdraw-keep?version=" + s.version,
                      "POST",
                    ),
                  );
                  notify("已撤回确认，边界保持不变");
                });
            }}
          >
            撤回保留确认
          </button>
        )}
      </section>
    );
  if (s.triage_status !== "active" || s.review.status === "Rejected")
    return null;
  const available = rows.filter((r) => r.proposal).map((r) => r.instance_id);
  const locked = loading || disabled || !!s.candidate;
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
  function confirmMask(accept: number[], advance = false) {
    run("确认掩膜", async () => {
      const choice = JSON.stringify([
        s.id,
        change,
        key,
        accept,
        sourceReview?.token,
      ]);
      if (operation.current.choice !== choice)
        operation.current = { choice, id: crypto.randomUUID() };
      const result = await submitOnce((signal) =>
        api<Sample>(
          url +
            "/confirm-mask" +
            (sourceReview ? "?preview_key=" + sourceReview.token : ""),
          "POST",
          {
            ...change,
            key,
            accept,
            operation_id: operation.current.id,
            ...(sourceReview && {
              scope: JSON.parse(sourceReview.recipe),
              proof: sourceReview.proofs[s.id] || "",
            }),
          },
          signal,
        ),
      );
      update(result);
      notify(
        accept.length
          ? "已采用所选建议并确认整图，旧文字需复核"
          : "已保留当前标注并确认整图",
      );
      if (advance && next) await next("advance");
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
                  aria-label={
                    "采用实例 " +
                    s.instance_labels[row.instance_id]?.replace("#", "")
                  }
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
                    {s.instance_labels[row.instance_id]} ·{" "}
                    {maskLabels[row.risk]}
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
      {footer &&
        createPortal(
          <>
            {s.candidate ? (
              <small>请先采用或取消候选，候选不会自动写入。</small>
            ) : disabled ? (
              <small>请先完成或取消当前操作。</small>
            ) : !s.working_instances.length ? (
              <small>无有效实例，请先补标或完成异常处置。</small>
            ) : (
              <small>
                {checked.length
                  ? "将采用所选 " + checked.length + " 项，其余保留"
                  : "保留当前已保存的掩膜，不审核文字"}
              </small>
            )}
            <div className="actions">
              {next && (
                <button
                  disabled={disabled || loading || !!s.candidate}
                  onClick={() => next("skip")}
                >
                  暂时跳过
                </button>
              )}
              <button
                disabled={locked || !s.working_instances.length}
                onClick={() => confirmMask(checked)}
              >
                仅确认
              </button>
              {next && (
                <button
                  className="primary"
                  disabled={locked || !s.working_instances.length}
                  onClick={() => confirmMask(checked, true)}
                >
                  {checked.length ? "采用所选并下一张" : "确认并下一张"}
                </button>
              )}
            </div>
          </>,
          footer,
        )}
    </section>
  );
}
