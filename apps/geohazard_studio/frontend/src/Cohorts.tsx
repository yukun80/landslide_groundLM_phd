import { useState, useEffect } from "react";
import { Layers, LockKeyhole, Download, ScanSearch } from "lucide-react";
import { api, Notify, labels } from "./api";
import type { ToolProps } from "./StudioTools";

export type Cohort = {
  cohort_id: string;
  name: string;
  total: number;
  reviewed: number;
  blocked: number;
  recipe: { seed: number };
  preview: { tasks: number };
};
type Source = { name: string; key: string; total: number; unchecked: number };
type Quota = {
  name: string;
  mode: string;
  seed: number;
  target_total: number;
  quota_type: string;
  quotas: Record<string, number>;
  stratify: string;
  splits: string[];
  shortfall_policy: string;
  prefer_quality: boolean;
};
const initial: Quota = {
  name: "dev_500",
  mode: "quota_subset",
  seed: 42,
  target_total: 500,
  quota_type: "percent",
  quotas: {},
  stratify: "split",
  splits: ["train", "val", "test"],
  shortfall_policy: "strict_fail",
  prefer_quality: false,
};

export function CohortOptions({ plans }: { plans: Cohort[] }) {
  return (
    <>
      {plans.map((c) => (
        <option key={c.cohort_id} value={c.cohort_id}>
          {c.name} · 已核验 {c.reviewed} / {c.total}
        </option>
      ))}
    </>
  );
}

function PlanForm({
  notify,
  onCreate,
  plans,
}: {
  notify: Notify;
  onCreate?: () => void;
  plans: Cohort[];
}) {
  const [sources, setSources] = useState<Source[]>([]),
    [p, setPlan] = useState(initial),
    [preview, show] = useState<any>(),
    [busy, wait] = useState(false),
    [result, output] = useState<any>();
  const [scope, choose] = useState("all_active"),
    [cohort, pick] = useState(""),
    [mode, version] = useState("benchmark_v1"),
    [missing, fill] = useState(false);
  const editing = !!onCreate,
    quota = editing ? p.mode === "quota_subset" : scope === "quota_subset";
  const sum = Object.values(p.quotas).reduce((a, b) => a + b, 0),
    percent = p.quota_type === "percent";
  const valid =
    !quota ||
    (p.target_total > 0 &&
      Math.abs(sum - (percent ? 100 : p.target_total)) < 1e-7);
  useEffect(() => {
    api("/cohorts/sources")
      .then(setSources)
      .catch((e) => notify(String(e), true));
  }, [plans]);
  function change(v: Partial<Quota> = {}) {
    show(undefined);
    output(undefined);
    setPlan({ ...p, ...v });
  }
  const names = Object.fromEntries(sources.map((s) => [s.key, s.name]));
  const unchecked = sources.reduce((n, r) => n + r.unchecked, 0);
  async function submit(commit: boolean) {
    wait(true);
    try {
      if (editing) {
        const spec = quota ? p : { ...p, target_total: 0, quotas: {} };
        if (!commit) show(await api("/cohorts/preview", "POST", spec));
        else {
          await api(
            "/cohorts?fingerprint=" + preview.fingerprint,
            "POST",
            spec,
          );
          notify("已锁定 " + p.name);
          show(undefined);
          onCreate();
        }
      } else {
        const r = await api("/exports", "POST", {
          export_scope: scope,
          mode,
          missing_only: mode === "benchmark_v1" && missing,
          plan: quota ? p : null,
          cohort_id: scope === "cohort" ? cohort : "",
          preview: !commit,
        });
        if (commit) output(r);
        else {
          show(r);
          output(undefined);
        }
      }
    } catch (e) {
      notify(String(e), true);
      show(undefined);
    } finally {
      wait(false);
    }
  }
  return (
    <section className="planForm">
      <h3>
        {editing ? (
          <>
            <Layers />
            创建工作集
          </>
        ) : (
          <>
            <Download />
            按范围导出 Benchmark
          </>
        )}
      </h3>
      {editing ? (
        <div className="fields">
          <label>
            工作集名称
            <input
              value={p.name}
              onChange={(e) => change({ name: e.target.value })}
            />
          </label>
          <label>
            抽样方式
            <select
              value={p.mode}
              onChange={(e) => change({ mode: e.target.value })}
            >
              <option value="quota_subset">按来源配额</option>
              <option value="full_active">锁定全部活跃原图</option>
            </select>
          </label>
        </div>
      ) : (
        <>
          <div className="fields">
            <label>
              发布范围
              <select
                value={scope}
                onChange={(e) => {
                  choose(e.target.value);
                  change();
                }}
              >
                <option value="all_active">全量已标注</option>
                <option value="cohort">指定工作集</option>
                <option value="quota_subset">实时配额切片</option>
              </select>
            </label>
            <label>
              发布版本
              <select
                value={mode}
                onChange={(e) => {
                  version(e.target.value);
                  change();
                }}
              >
                <option value="benchmark_v1">v1 银标</option>
                <option value="benchmark_v2">v2 金标</option>
              </select>
            </label>
          </div>
          {scope === "cohort" && (
            <label>
              导出工作集
              <select
                value={cohort}
                onChange={(e) => {
                  pick(e.target.value);
                  change();
                }}
              >
                <option value="">请选择工作集</option>
                <CohortOptions plans={plans} />
              </select>
            </label>
          )}
          {mode === "benchmark_v1" ? (
            <label className="inline">
              <input
                type="checkbox"
                checked={missing}
                onChange={(e) => {
                  fill(e.target.checked);
                  change();
                }}
              />
              仅补首次银标缺口
            </label>
          ) : (
            <p>
              只导出已核验且仍有效的任务，自动追溯首次可信银标，按批次、提示词和模型统计差异。
            </p>
          )}
        </>
      )}
      {unchecked > 0 && (
        <div className="note">
          {unchecked} 张旧图待质检，暂不计入。可在批量任务中选择“补查旧样本”。
        </div>
      )}
      {(editing || quota) && (
        <div className="actions">
          {["train", "val", "test"].map((k) => (
            <label key={k} className="inline">
              <input
                type="checkbox"
                checked={p.splits.includes(k)}
                onChange={(e) =>
                  change({
                    splits: e.target.checked
                      ? [...p.splits, k]
                      : p.splits.filter((x) => x !== k),
                  })
                }
              />
              {labels[k]}
            </label>
          ))}
          <small>保留原有划分</small>
        </div>
      )}
      {quota && (
        <>
          <div className="fields">
            <label>
              目标原图数
              <input
                type="number"
                min={1}
                value={p.target_total}
                onChange={(e) => change({ target_total: +e.target.value })}
              />
            </label>
            <label>
              配额单位
              <select
                value={p.quota_type}
                onChange={(e) =>
                  change({ quota_type: e.target.value, quotas: {} })
                }
              >
                <option value="percent">百分比</option>
                <option value="count">精确条数</option>
              </select>
            </label>
          </div>
          <div className="quotaGrid">
            {sources.map((s) => (
              <label key={s.key} title={s.key}>
                {s.name} · 共 {s.total} 张
                <input
                  aria-label={s.name + " 配额"}
                  type="number"
                  min={0}
                  step={percent ? 0.01 : 1}
                  value={p.quotas[s.key] ?? ""}
                  placeholder="0"
                  onChange={(e) =>
                    change({
                      quotas: { ...p.quotas, [s.key]: +e.target.value },
                    })
                  }
                />
              </label>
            ))}
          </div>
          {!sources.length && <p>请先导入数据或在批量任务中选择只入库质检。</p>}
          <strong className={valid ? "" : "danger"}>
            已分配 {+sum.toFixed(6)} /{" "}
            {percent ? "100%" : p.target_total + " 张"}
          </strong>
          <div className="fields">
            <label>
              随机种子
              <input
                type="number"
                value={p.seed}
                onChange={(e) => change({ seed: +e.target.value })}
              />
            </label>
            <label>
              二级分层
              <select
                value={p.stratify}
                onChange={(e) => change({ stratify: e.target.value })}
              >
                <option value="split">原数据划分</option>
                <option value="hazard_type">灾种组合</option>
                <option value="modality_group">模态组合</option>
              </select>
            </label>
          </div>
          <label>
            来源不足时
            <select
              value={p.shortfall_policy}
              onChange={(e) => change({ shortfall_policy: e.target.value })}
            >
              <option value="strict_fail">停止并显示缺口</option>
              <option value="redistribute_proportional">
                按其余来源权重补齐
              </option>
            </select>
          </label>
          <label className="inline">
            <input
              type="checkbox"
              checked={p.prefer_quality}
              onChange={(e) => change({ prefer_quality: e.target.checked })}
            />
            优先抽取非空、高质量的原始掩码
          </label>
        </>
      )}
      <button
        disabled={busy || !valid || (!editing && scope === "cohort" && !cohort)}
        onClick={() => submit(false)}
      >
        <ScanSearch />
        {busy ? "正在核对…" : editing ? "预演抽样" : "预演导出"}
      </button>
      {preview && (
        <div className="preview">
          {preview.sources && (
            <div className="tableWrap">
              <table>
                <thead>
                  <tr>
                    {["来源", "可用", "目标", "预计", "缺口", "补入"].map(
                      (h) => (
                        <th key={h}>{h}</th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(preview.sources).map(
                    ([key, v]: [string, any]) => (
                      <tr key={key}>
                        <td>{names[key] || key}</td>
                        <td>{v.available}</td>
                        <td>{v.target}</td>
                        <td>{v.selected}</td>
                        <td>{v.shortage}</td>
                        <td>{v.redistributed}</td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </div>
          )}
          <b>
            {preview.selected ?? preview.images} 张原图 · {preview.tasks}{" "}
            个灾种任务
          </b>
          {editing && (
            <p>
              预计最多生成 {preview.max_text_calls}{" "}
              份模型文字。双模型每份最多一次本地观察和一次付费合成。分割与精修另计。
            </p>
          )}
          {preview.ignored && (
            <p>
              已排除 {preview.ignored.excluded_invalid || 0} · 待分流{" "}
              {preview.ignored.quarantined || 0} · 疑似重复{" "}
              {preview.ignored.duplicate || 0}
            </p>
          )}
          {preview.shortage > 0 && (
            <p className="danger">
              仍缺 {preview.shortage} 张，请调整目标或比例。
            </p>
          )}
          {!editing && (
            <p>
              缺首次银标 {preview.missing_silver || 0}{" "}
              条。发布时还会核对引用和隔离情况。
            </p>
          )}
          <button
            className="primary"
            disabled={
              busy ||
              preview.can_lock === false ||
              (!editing &&
                (!preview.tasks ||
                  (mode === "benchmark_v2" && preview.missing_silver > 0)))
            }
            onClick={() => submit(true)}
          >
            {editing ? (
              <>
                <LockKeyhole />
                锁定工作集
              </>
            ) : (
              "确认导出"
            )}
          </button>
        </div>
      )}
      {result && (
        <div className="preview">
          <b>
            {result.test_only ? "仅供测试 · " : ""}
            {result.images} 张原图 · {result.samples} 个任务 · {result.views}{" "}
            个视图
          </b>
          <p>{result.id}</p>
          <a className="download" href={result.download}>
            下载 {result.mode}
          </a>
        </div>
      )}
    </section>
  );
}
export function Cohorts({ config, notify, reload, reviewCohort }: ToolProps) {
  return (
    <div className="toolLayout">
      <section>
        <h3>已锁定工作集</h3>
        <p>成员锁定后不会自动更换。新增图像可在全量补标时处理。</p>
        {config.cohorts.map((c) => (
          <div className="preview" key={c.cohort_id}>
            <b>{c.name}</b>
            <p>
              已核验 {c.reviewed} / {c.total} 张 · 待分流或排除 {c.blocked} 张
            </p>
            <small>{c.cohort_id}</small>
            <button onClick={() => reviewCohort(c.cohort_id)}>查看成员</button>
          </div>
        ))}
      </section>
      <PlanForm plans={config.cohorts} notify={notify} onCreate={reload} />
    </div>
  );
}
export function ScopeExport({
  config,
  notify,
}: Pick<ToolProps, "config" | "notify">) {
  return <PlanForm notify={notify} plans={config.cohorts} />;
}
