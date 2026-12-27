import { useState, useEffect } from "react";
import { Layers, LockKeyhole, Download, ScanSearch } from "lucide-react";
import {
  api,
  checkCohortVersion,
  cohortCompatible,
  cohortUpdate,
  Notify,
  labels,
} from "./api";
import { CohortLibrary } from "./CohortLibrary";
import type { ToolProps } from "./StudioTools";

export type Cohort = {
  cohort_id: string;
  name: string;
  total: number;
  revision: number;
  created: string;
  mask_ready: number;
  mask_confirmed: number;
  mask_total: number;
  drafted: number;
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
  positive_only?: boolean;
  aim_80_10_10?: boolean;
  guard_training?: boolean;
  balance_prefix?: boolean;
  within_cohort?: string;
  exclude_cohort?: string;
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
          {c.name} · 文本已就绪 {c.drafted} / {c.total}
        </option>
      ))}
    </>
  );
}

function PlanForm({
  notify,
  onCreate,
  plans,
  compatible,
}: {
  notify: Notify;
  onCreate?: () => void;
  plans: Cohort[];
  compatible: boolean;
}) {
  const [sources, setSources] = useState<Source[]>([]),
    [p, setPlan] = useState(initial),
    [preview, show] = useState<any>(),
    [busy, wait] = useState(false),
    [result, output] = useState<any>();
  const [scope, choose] = useState("all_active"),
    [cohort, pick] = useState(""),
    [mode, version] = useState("benchmark_v1"),
    [missing, fill] = useState(false),
    [excludeCrossDomain, setExcludeCrossDomain] = useState(false),
    [enableDropout, setEnableDropout] = useState(false);
  const editing = !!onCreate,
    quota = editing ? p.mode === "quota_subset" : scope === "quota_subset";
  const sum = Object.values(p.quotas).reduce((a, b) => a + b, 0),
    percent = p.quota_type === "percent";
  const unavailable = (id?: string) =>
    !!id && !plans.some((c) => c.cohort_id === id);
  const missingReference =
    quota && (unavailable(p.within_cohort) || unavailable(p.exclude_cohort));
  const needsCohort =
    editing ||
    scope === "cohort" ||
    (quota && !!(p.within_cohort || p.exclude_cohort));
  const blocked = needsCohort && !compatible;
  const planVersions = plans
    .map((c) => c.cohort_id + "-" + c.revision)
    .join(",");
  useEffect(() => {
    show(undefined);
    if (unavailable(cohort)) {
      pick("");
      notify("导出工作集已移除，请重新选择并预演", true);
    }
  }, [planVersions, compatible]);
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
  // 异步预演返回前可能切换了范围，旧结果不可用于确认新范围。
  const previewKey = JSON.stringify([
    scope,
    cohort,
    mode,
    missing,
    excludeCrossDomain,
    enableDropout,
    p,
    planVersions,
  ]);
  async function submit(commit: boolean) {
    wait(true);
    try {
      if (needsCohort) await checkCohortVersion();
      if (editing) {
        const spec = quota
          ? p
          : { name: p.name, mode: p.mode, seed: p.seed, splits: p.splits };
        if (!commit)
          show({
            ...(await api("/cohorts/preview", "POST", spec)),
            previewKey,
          });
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
          exclude_cross_domain: excludeCrossDomain,
          enable_modality_dropout: enableDropout,
          plan: quota ? p : null,
          cohort_id: scope === "cohort" ? cohort : "",
          preview: !commit,
        });
        if (commit) output(r);
        else {
          show({ ...r, previewKey });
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
                <option value="benchmark_v1">
                  v1 微调/评测标准包（推荐 · 门禁通过即可）
                </option>
                <option value="benchmark_v2">v2 人工核验金标包（可选）</option>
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
          <div className="actions">
            <label className="inline">
              <input
                type="checkbox"
                checked={excludeCrossDomain}
                onChange={(e) => {
                  setExcludeCrossDomain(e.target.checked);
                  change();
                }}
              />
              训练模式过滤跨区域集（排除 L4S / GVLM）
            </label>
            <label className="inline">
              <input
                type="checkbox"
                checked={enableDropout}
                onChange={(e) => {
                  setEnableDropout(e.target.checked);
                  change();
                }}
              />
              开启反事实模态遮挡派生（防数据集捷径）
            </label>
          </div>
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
              仅导出已显式标记为专家核验的金标任务，自动追溯首次银标差异。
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
          <details>
            <summary>划分与备用样本</summary>
            <label className="inline">
              <input
                type="checkbox"
                checked={!!p.positive_only}
                onChange={(e) => change({ positive_only: e.target.checked })}
              />
              仅选原始和当前掩码均非空的正常图像
            </label>
            <label className="inline">
              <input
                type="checkbox"
                checked={!!p.guard_training}
                onChange={(e) => change({ guard_training: e.target.checked })}
              />
              验证和测试排除历史训练图（含已重新划分的来源）
            </label>
            <label className="inline">
              <input
                type="checkbox"
                checked={!!p.aim_80_10_10}
                onChange={(e) => change({ aim_80_10_10: e.target.checked })}
              />
              各来源尽量接近训练 80% / 验证 10% / 测试 10%
            </label>
            <label className="inline">
              <input
                type="checkbox"
                checked={!!p.balance_prefix}
                onChange={(e) => change({ balance_prefix: e.target.checked })}
              />
              按首个下划线前的区域名均衡抽取
            </label>
            <label>
              从工作集内抽样
              <select
                value={p.within_cohort || ""}
                onChange={(e) => change({ within_cohort: e.target.value })}
              >
                {unavailable(p.within_cohort) && (
                  <option disabled value={p.within_cohort}>
                    已移除，请重新选择
                  </option>
                )}
                <option value="">全库</option>
                <CohortOptions plans={plans} />
              </select>
            </label>
            <label>
              排除工作集
              <select
                value={p.exclude_cohort || ""}
                onChange={(e) => change({ exclude_cohort: e.target.value })}
              >
                {unavailable(p.exclude_cohort) && (
                  <option disabled value={p.exclude_cohort}>
                    已移除，请重新选择
                  </option>
                )}
                <option value="">不排除</option>
                <CohortOptions plans={plans} />
              </select>
            </label>
          </details>
        </>
      )}
      {missingReference && (
        <p role="alert" className="danger">
          抽样条件中的工作集已移除，请展开“划分与备用样本”重新选择。
        </p>
      )}
      {blocked && !editing && (
        <p role="alert" className="danger">
          {cohortUpdate}
        </p>
      )}
      <button
        disabled={
          busy ||
          blocked ||
          !valid ||
          missingReference ||
          (!editing && scope === "cohort" && (!cohort || unavailable(cohort)))
        }
        onClick={() => submit(false)}
      >
        <ScanSearch />
        {busy ? "正在核对…" : editing ? "预演抽样" : "预演导出"}
      </button>
      {preview?.previewKey === previewKey &&
        !blocked &&
        !missingReference &&
        !(scope === "cohort" && unavailable(cohort)) && (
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
            {preview.split_percent && (
              <p>
                {["train", "val", "test"]
                  .map(
                    (k) =>
                      labels[k] +
                      " " +
                      (preview.split_distribution[k] || 0) +
                      " 张（" +
                      Number(preview.split_percent[k].toFixed(2)) +
                      "%）",
                  )
                  .join(" · ")}
              </p>
            )}
            {preview.ignored && (
              <p>
                已排除 {preview.ignored.excluded_invalid || 0} · 待分流{" "}
                {preview.ignored.quarantined || 0} · 疑似重复{" "}
                {preview.ignored.duplicate || 0} · 旧训练图{" "}
                {preview.ignored.training_key || 0} · 非正例候选{" "}
                {preview.ignored.nonpositive || 0} · 工作集排除{" "}
                {preview.ignored.reserved || 0}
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
  function changed() {
    reload();
    if ("BroadcastChannel" in window) {
      const channel = new BroadcastChannel("studio-cohorts");
      channel.postMessage("reload");
      channel.close();
    }
  }
  return (
    <div className="toolLayout">
      <CohortLibrary
        config={config}
        reload={reload}
        changed={(message) => {
          changed();
          notify(message);
        }}
        reviewCohort={reviewCohort}
      />
      <PlanForm
        plans={config.cohorts}
        compatible={cohortCompatible(config)}
        notify={notify}
        onCreate={changed}
      />
    </div>
  );
}
export function ScopeExport({
  config,
  notify,
}: Pick<ToolProps, "config" | "notify">) {
  return (
    <PlanForm
      notify={notify}
      plans={config.cohorts}
      compatible={cohortCompatible(config)}
    />
  );
}
