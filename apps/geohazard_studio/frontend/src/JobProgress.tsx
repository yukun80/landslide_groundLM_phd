import { useEffect, useState } from "react";
import { api } from "./api";
import { Paging, usePageSize } from "./Paging";
import type { ReceiptItem } from "./SourceReview";
import { Play, Pause, RotateCcw } from "lucide-react";
import { cohortUpdate } from "./api";
export type Job = {
  id: string;
  state: string;
  done: number;
  retained?: number;
  cohort_unavailable?: boolean;
  retired_provider?: boolean;
  total: number;
  spent: number;
  note: string;
  recipe: {
    cohort_id?: string;
    max_paid_calls: number;
    catalog_only: boolean;
    assessment_only?: boolean;
    refinement_only?: boolean;
    confirmation?: boolean;
    review_scope?: { source_key: string };
    provider?: string;
    datasets: { directory?: { name: string }; source: string }[];
  };
  progress: Record<string, number>;
  outcomes: Record<string, number>;
  catalog?: { added: number; duplicates: number; quarantined: number };
  skipped_already_completed: number;
  processed: number;
  failure_count: number;
  failed: { seq: number; error: string }[];
};
const states: Record<string, string> = {
  queued: "等待中",
  running: "运行中",
  paused: "已暂停",
  budget_stop: "额度已用尽",
  partial: "有失败项",
  completed: "已完成",
  interrupted: "已中断",
};

export function JobProgress({
  job,
  compatible,
  busy,
  offline,
  send,
  viewJob,
  openItem,
  openSource,
}: {
  job: Job;
  compatible: boolean;
  busy: boolean;
  offline: boolean;
  send: (action: string) => void;
  openItem: (id: string, item: ReceiptItem) => void;
  openSource: (cid?: string, job?: string, source?: string) => void;
  viewJob: (id: string, masks?: boolean) => void;
}) {
  const outdated = !!job.recipe.cohort_id && !compatible;
  const blocked = outdated || !!job.retired_provider;
  return (
    <>
      <div className="row">
        <b>{states[job.state]}</b>
        <span>
          {job.done} / {job.total} 例 · 付费调用 {job.spent} /{" "}
          {job.recipe.max_paid_calls}
        </span>
      </div>
      <div className="track">
        <div style={{ width: (job.done * 100) / job.total + "%" }} />
      </div>
      {job.recipe.confirmation ? (
        <div className="readings">
          <b>
            按来源确认 · 成功 {job.outcomes.accepted || 0} 张（采用{" "}
            {(job.outcomes.accepted || 0) - (job.retained || 0)}，保留{" "}
            {job.retained || 0}）
          </b>
          <span>
            跳过 {job.done - (job.outcomes.accepted || 0)} 张 · 失败{" "}
            {job.failure_count} 张 · 待处理{" "}
            {job.total - job.done - job.failure_count} 张
          </span>
          <small>已完成的记录保持不变，当前可操作数量请重新预检。</small>
        </div>
      ) : job.recipe.refinement_only ? (
        <div className="readings">
          <b>SAM-2 精修 · 仅生成建议</b>
          <span>
            高风险 {job.outcomes.high || 0} · 中风险 {job.outcomes.medium || 0}{" "}
            · 低风险 {job.outcomes.low || 0}
          </span>
          <span>
            复用 {job.outcomes.reused || 0} · 已确认{" "}
            {job.outcomes.confirmed || 0} · 人工处理 {job.outcomes.manual || 0}{" "}
            · 拦截 {(job.outcomes.blocked || 0) + (job.outcomes.conflict || 0)}{" "}
            · 失败 {job.failure_count}
          </span>
          <button
            disabled={!job.done && !job.failure_count}
            onClick={() => viewJob(job.id, true)}
          >
            查看精修结果
          </button>
        </div>
      ) : job.recipe.catalog_only ? (
        <div className="sourceSummary">
          <b>
            {job.recipe.datasets.length ? "仅入库质检" : "补查旧样本"} ·
            未调用模型
          </b>
          <span>
            {job.recipe.datasets
              .map((d) => d.directory?.name || d.source)
              .join("、")}
          </span>
          {job.catalog && (
            <div>
              {job.recipe.datasets.length
                ? "新增 " +
                  job.catalog.added +
                  " 张 · 重复 " +
                  job.catalog.duplicates +
                  " 张 · "
                : ""}
              其中隔离 {job.catalog.quarantined} 张 · 失败 {job.failure_count}{" "}
              张
            </div>
          )}
          <button disabled={!job.done} onClick={() => viewJob(job.id)}>
            查看本次样本
          </button>
        </div>
      ) : (
        <>
          <div className="row stages">
            {(job.recipe.assessment_only
              ? job.recipe.provider === "dual_local"
                ? ["基础草稿", "Xiaomi-Lens", "Qwen", "综合研判"]
                : ["基础草稿", "准备", "核对", "生成文字"]
              : ["入库质检", "候选精修", "空间统计", "文字生成"]
            ).map((label, i) => (
              <small key={label}>
                {label} ·{" "}
                {Object.entries(job.progress).reduce(
                  (sum, [k, v]) => sum + (+k > i ? Number(v) : 0),
                  0,
                )}
              </small>
            ))}
          </div>
          {job.outcomes && (
            <div className="preview">
              {(job.recipe.assessment_only || !!job.outcomes.suggested) && (
                <>
                  <b>批量研判</b> · 分歧 {job.outcomes.disputed || 0} · 对照建议{" "}
                  {job.outcomes.suggested || 0} · 资料已变化{" "}
                  {job.outcomes.changed || 0}
                  <br />
                </>
              )}
              已复用 {job.skipped_already_completed} 张 · 新处理 {job.processed}{" "}
              张 · 仅质检 {job.outcomes.cataloged || 0} 张 · 待处理{" "}
              {job.outcomes.pending_review || 0} 张 · 已拦截{" "}
              {(job.outcomes.blocked || 0) + (job.outcomes.conflict || 0)} 张
            </div>
          )}
        </>
      )}
      {job.recipe.refinement_only && (
        <button
          disabled={!!job.cohort_unavailable || job.state === "running"}
          onClick={() =>
            openSource(
              job.recipe.cohort_id,
              job.id,
              job.recipe.review_scope?.source_key,
            )
          }
        >
          按本任务来源继续核对
        </button>
      )}
      {job.note && <p className="danger">{job.note}</p>}
      {job.note?.includes("掩膜") && (
        <button onClick={() => viewJob(job.id, true)}>核对本批掩膜</button>
      )}
      {job.cohort_unavailable && (
        <p className="note">
          上方任务关联的旧工作集已移除，历史进度已保留。
          {job.state !== "completed" &&
            !job.retired_provider &&
            "请先恢复工作集再继续。"}
        </p>
      )}
      {job.retired_provider && (
        <details>
          <summary>查看历史配方 · 含已停用的模型</summary>
          <p>历史结果已保留。如需再次处理，请改选当前支持的模型后新建任务。</p>
          <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
            {JSON.stringify(job.recipe, null, 2)}
          </pre>
        </details>
      )}
      {outdated && job.state !== "completed" && (
        <p className="note">{cohortUpdate}</p>
      )}
      {job.state === "budget_stop" && !job.cohort_unavailable && !blocked && (
        <button
          disabled={busy || offline}
          onClick={() => {
            const value = prompt(
              "请输入新的付费调用总上限，包含已用次数",
              String(job.recipe.max_paid_calls),
            );
            if (
              value &&
              /^[0-9]+$/.test(value) &&
              +value > job.spent &&
              confirm("确认使用新上限 " + value + " 次并继续？")
            )
              send("resume?max_paid_calls=" + value);
          }}
        >
          调整付费上限并继续
        </button>
      )}
      <div className="row">
        <button
          disabled={busy || job.state !== "running"}
          onClick={() => send("pause")}
        >
          <Pause />
          暂停
        </button>
        <button
          disabled={
            busy ||
            blocked ||
            job.cohort_unavailable ||
            ["completed", "running"].includes(job.state)
          }
          onClick={() => send("resume")}
        >
          <Play />
          继续
        </button>
        <button
          disabled={
            busy ||
            blocked ||
            job.cohort_unavailable ||
            job.state === "running" ||
            !job.failure_count
          }
          onClick={() => send("retry")}
        >
          <RotateCcw />
          重试全部 {job.failure_count} 条失败项
        </button>
      </div>
      {(job.failure_count > 0 || job.recipe.confirmation) && (
        <JobItems
          key={job.id}
          job={job}
          openItem={openItem}
          blocked={
            !!(
              blocked ||
              busy ||
              job.cohort_unavailable ||
              job.state === "running"
            )
          }
          send={send}
        />
      )}
    </>
  );
}

type Item = ReceiptItem & {
  sid: string;
  outcome: string;
  name?: string;
  risk?: string;
  selected_instances?: string;
  selected_labels?: string;
  instance_count?: number;
  error: string;
  stage: number;
};
const reasons: Record<string, string> = {
  accepted: "已采用",
  conflict: "来源或划分冲突",
  changed: "版本或范围已变化",
  skip_blocked: "源文件或状态异常",
  skip_broken: "缓存不可用",
  skip_conflict: "实例冲突",
  skip_manual: "需单图处理",
  skip_confirmed: "已确认",
  skip_unchanged: "无变化",
  skip_partial: "需补跑",
};
function JobItems({
  job,
  blocked,
  send,
  openItem,
}: {
  job: Job;
  blocked: boolean;
  send: (s: string) => void;
  openItem: (id: string, item: ReceiptItem) => void;
}) {
  const [state, pick] = useState(job.recipe.confirmation ? "all" : "failed");
  const [page, turn] = useState(1),
    [size, resize] = usePageSize("jobItems");
  const [items, show] = useState<Item[]>([]),
    [total, count] = useState(0),
    [error, report] = useState("");
  useEffect(() => {
    let live = true;
    show([]);
    report("");
    api(
      "/jobs/" +
        job.id +
        "/items?state=" +
        state +
        "&page=" +
        page +
        "&page_size=" +
        size,
    )
      .then((res) => {
        if (!live) return;
        const last = Math.max(1, Math.ceil(res.total / size));
        if (page > last) {
          turn(last);
          return;
        }
        show(res.items);
        count(res.total);
      })
      .catch((e) => {
        if (live) report(String(e));
      });
    return () => {
      live = false;
    };
  }, [page, state, size, job.id, job.done, job.failure_count, job.state]);
  const pager = { page, size, total, turn, unit: "条" };
  return (
    <div className="receiptRows">
      {job.recipe.confirmation ? (
        <label>
          确认明细
          <select
            value={state}
            onChange={(e) => {
              turn(1);
              pick(e.target.value);
            }}
          >
            <option value="all">所有图片</option>
            <option value="accepted">已成功</option>
            <option value="failed">失败</option>
            <option value="skipped">跳过</option>
            <option value="pending">待处理</option>
          </select>
        </label>
      ) : (
        <b>失败明细</b>
      )}
      <Paging
        {...pager}
        resize={(n) => {
          resize(n);
          turn(1);
        }}
      />
      {error && <p className="danger">{error}</p>}
      {items.map((i) => (
        <div className="note actions" key={i.seq}>
          <span>
            第 {i.seq + 1} 项 · {i.name || i.sid} ·{" "}
            {i.error ||
              (i.decision === "keep" && i.outcome === "accepted"
                ? "已保留当前掩膜"
                : reasons[i.outcome]) ||
              i.outcome ||
              "待处理"}
            {i.risk === "high" && <b className="danger"> · 高风险</b>}
            {i.decision !== "keep" && i.selected_instances && (
              <small>
                {" "}
                ·{" "}
                {i.selected_labels
                  ? "所选实例 " + i.selected_labels
                  : "历史内部编号 " + i.selected_instances}{" "}
                / 共 {i.instance_count} 个
              </small>
            )}
          </span>
          {i.error && (
            <button
              disabled={blocked}
              onClick={() => send("retry?seq=" + i.seq)}
            >
              仅重试此项
            </button>
          )}
          {i.outcome === "accepted" && (
            <button onClick={() => openItem(i.sid, { ...i, job: job.id })}>
              查看单图与撤销
            </button>
          )}
        </div>
      ))}
      {total > size && <Paging {...pager} />}
    </div>
  );
}
