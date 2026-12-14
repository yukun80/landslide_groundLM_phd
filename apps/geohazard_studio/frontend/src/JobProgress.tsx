import { Play, Pause, RotateCcw } from "lucide-react";
import { cohortUpdate } from "./api";
export type Job = {
  id: string;
  state: string;
  done: number;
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
}: {
  job: Job;
  compatible: boolean;
  busy: boolean;
  offline: boolean;
  send: (action: string) => void;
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
      {job.recipe.refinement_only ? (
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
            !job.failed.length
          }
          onClick={() => send("retry")}
        >
          <RotateCcw />
          重试失败项
        </button>
      </div>
      {job.failure_count > job.failed.length && (
        <small>这里只显示前 100 条。重试失败项会处理全部失败记录。</small>
      )}
      {job.failed.map((f) => (
        <div key={f.seq} className="row note">
          <span>
            序号 {f.seq} · {f.error}
          </span>
          <button
            disabled={
              busy ||
              blocked ||
              job.cohort_unavailable ||
              job.state === "running"
            }
            onClick={() => send("retry?seq=" + f.seq)}
          >
            重试此项
          </button>
        </div>
      ))}
    </>
  );
}
