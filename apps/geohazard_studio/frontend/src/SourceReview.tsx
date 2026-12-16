import {
  MaskQueue,
  progress,
  remember,
  rememberQueue,
  submitOnce,
} from "./maskQueue";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, Notify, Settings, labels } from "./api";
import { CohortOptions } from "./Cohorts";
import {
  Paging,
  LazyImage,
  usePageSize,
  sourceName,
  SourceGroup,
} from "./Paging";
import type { Filters, Page } from "./SampleListPane";
import type { Job } from "./JobProgress";
import { maskLabels } from "./RefinementPanel";

export type ReviewEntry = {
  filters: Filters;
  ids: string[];
  nonce: number;
  group?: string;
  risk?: string;
};
export type ReceiptItem = {
  seq: number;
  job: string;
  after_version: number;
  decision?: string;
};
type Props = {
  entry: ReviewEntry;
  config: Settings;
  active: boolean;
  notify: Notify;
  reload: () => void;
  exit: () => void;
  showJob: (id: string) => void;
  open: (sid: string, queue: MaskQueue) => void;
};
type Row = {
  sid: string;
  name: string;
  total: number;
  state: string;
  risk: string;
  can_keep: boolean;
  accept: number[];
  labels: Record<string, string>;
  kept: Record<string, string>;
  reason: string;
  reasons: string[];
  missing: number[];
};
type Estimate = {
  source_done: number;
  source_total: number;
  preview_key: string;
  recovery: string;
  total: number;
  instances: number;
  issue: string;
};
type Summary = {
  ticket: string;
  recovery: string;
  selected: number;
  adopted: number;
  retained: number;
  high_names: string[];
  unseen: string[];
  changed: number;
  kept: number;
  high: number;
  skipped: Record<string, number>;
  unselected: number;
};
type QueuePage = {
  page_key: string;
  page: number;
  total: number;
  counts: Record<string, number>;
  order: string[];
  proofs: Record<string, string>;
  ready: number;
  high: number;
  targets: number;
  items: Row[];
};
type PageQuery = {
  page: number;
  size: number;
  group: string;
  risk: string;
  skipped: string[];
};

// 同一页的图片和按钮共用一次恢复。只重试明确未找到预览的请求。
function previewAccess(estimate: Estimate) {
  let restoring: Promise<unknown> | undefined;
  let generation = 0;
  const access = {
    page: undefined as PageQuery | undefined,
    async send<T>(send: () => Promise<T>) {
      const start = generation;
      try {
        return await send();
      } catch (error) {
        if (!(error instanceof ApiError) || error.status !== 410) throw error;
        if (start === generation) {
          restoring ??= api(
            "/refinements/" + estimate.preview_key + "/resume",
            "POST",
            {
              recovery: estimate.recovery,
              page: access.page,
            },
          )
            .then(() => generation++)
            .finally(() => {
              restoring = undefined;
            });
          await restoring;
        }
        return send();
      }
    },
  };
  return access;
}
const groupsByState: Record<string, string> = {
  pending: "全部待核对",
  ready: "可采用建议",
  overlap: "建议冲突",
  unusable: "无完整建议",
  manual: "需人工处理",
  blocked: "异常或受保护",
  skipped: "暂时跳过",
  confirmed: "已确认",
  all: "全部图片",
};
const states: Record<string, string> = {
  new: "待生成",
  partial: "需补跑",
  ready: "可批量确认",
  confirmed: "已确认",
  manual: "需单图处理",
  unchanged: "无变化",
  conflict: "冲突",
  blocked: "已拦截",
  failed: "失败",
  broken: "缓存失效",
  running: "处理中",
};
const captions: Record<string, string> = {
  job: "任务",
  q: "搜索",
  hazard: "灾种",
  triage: "处置",
  old_template: "旧模板",
  drafting: "文字",
  mask_filter: "掩膜",
  status: "审核",
  layer: "图层",
  area: "面积",
  quality: "质量",
  split: "划分",
  sort: "排序",
};
const values: Record<string, string> = {
  ...labels,
  ...maskLabels,
  risk: "风险优先",
  mask: "掩膜优先",
  created: "登记顺序",
  true: "是",
  historical: "历史待核",
  hard: "难例",
  warning: "警告",
  stale: "已过期",
};

export function SourceReview({
  entry,
  config,
  active,
  notify,
  reload,
  exit,
  showJob,
  open,
}: Props) {
  const { cohort_id, source, ...filters } = entry.filters;
  // 待核对与已确认是同一名单的两个视图，避免确认最后一张后失去回看入口。
  const initial = filters.mask_filter === "confirmed" ? "confirmed" : "pending";
  if (["pending", "confirmed"].includes(filters.mask_filter))
    filters.mask_filter = "";
  const [scope, setScope] = useState(cohort_id),
    [key, setKey] = useState(source);
  const [groups, setGroups] = useState<SourceGroup[]>([]);
  const [size, resize] = usePageSize("differences"),
    [page, turn] = useState(1);
  const [bucket, setBucket] = useState(entry.group || initial);
  const [risk, setRisk] = useState(entry.risk || "");
  const [view, showView] = useState<QueuePage>();
  const [keep, retain] = useState<string[]>([]);
  const [estimate, setEstimate] = useState<Estimate>(),
    [rows, setRows] = useState<Row[]>([]);
  const [all, selectAll] = useState(false),
    [chosen, choose] = useState<Record<string, boolean>>({});
  const [summary, review] = useState<Summary>(),
    [busy, wait] = useState(""),
    [issue, report] = useState("");
  const [job, display] = useState<Job>(),
    [run, setRun] = useState("");
  const [zoom, expand] = useState<Row>(),
    [crop, focus] = useState(true);
  const seen = useRef(new Set<string>()),
    restorePosition = useRef(false),
    previousScroll = useRef(0),
    grid = useRef<HTMLDivElement>(null);
  const [cycle, retry] = useState(0),
    request = useRef(0),
    lock = useRef(false);
  const [retryPage, reloadPage] = useState(0);
  const [imageError, failedImage] = useState("");
  const [imageAttempt, retryImage] = useState(0);
  const cohort = config.cohorts.find((c) => c.cohort_id === scope);
  const group = groups.find((g) => g.key === key);
  const lost = !!scope && scope !== "*" && !cohort;
  const recipe = JSON.stringify({
    scope_mode: scope === "*" ? "all_active" : "cohort",
    cohort_id: scope === "*" ? "" : scope,
    refinement_only: true,
    simulate: config.test_profile,
    review_scope: {
      ...filters,
      source_key: key,
      selected_ids: entry.ids.length ? entry.ids : undefined,
    },
  });
  const token = estimate?.preview_key;
  const access = useMemo(() => estimate && previewAccess(estimate), [estimate]);
  const queue: MaskQueue = {
    workspace: config.test_profile_id,
    review: token && view ? { token, recipe, proofs: view.proofs } : undefined,
    filters: {
      ...entry.filters,
      cohort_id: scope,
      source: key,
      mask_filter: filters.mask_filter,
    },
    ids: entry.ids,
    group: bucket,
    risk,
    order: view?.order || [],
    title: group ? sourceName(group, groups) : "",
  };
  const checkpoint = progress(queue);
  const currentFilter =
    groupsByState[bucket] +
    " · " +
    (maskLabels[risk] || (risk ? "未评级" : "全部风险"));
  const capacity = view?.ready || 0;
  const count = all
    ? capacity - Object.keys(chosen).length
    : Object.keys(chosen).length + keep.length;
  const high =
    (all ? view?.high || 0 : 0) +
    (all ? -1 : 1) * Object.values(chosen).filter(Boolean).length +
    rows.filter((r) => keep.includes(r.sid) && r.risk === "high").length;
  const scopeText =
    (scope === "*" ? "全库活跃样本" : cohort?.name || "请选择工作集") +
    " · " +
    (group ? sourceName(group, groups) : "请选择来源");
  const rules =
    Object.entries(filters)
      .filter(([, v]) => v && v !== "false")
      .map(
        ([k, v]) =>
          (captions[k] || k) +
          " " +
          (k === "hazard"
            ? config.hazards[v]?.name
            : k === "area"
              ? ["空", "小于 5%", "至少 5%"][+v]
              : k === "quality" && v === "pending"
                ? "待审核"
                : values[v] || v),
      )
      .join(" · ") +
    (entry.ids.length ? " · 限已勾选 " + entry.ids.length + " 张" : "");
  const clear = () => {
    retain([]);
    selectAll(false);
    choose({});
    review(undefined);
  };
  const toggle = (items: Row[], on: boolean) => {
    const next = { ...chosen };
    items.forEach((r) => {
      if (on !== all) next[r.sid] = r.risk === "high";
      else delete next[r.sid];
    });
    if (on) retain(keep.filter((id) => !items.some((r) => r.sid === id)));
    choose(next);
    review(undefined);
  };
  const picked = (r: Row) =>
    r.state === "ready" && all !== Object.hasOwn(chosen, r.sid);
  const ready = rows.filter((r) => r.state === "ready");
  const retainable = rows.filter((r) => r.can_keep);
  function keepCurrent(items: Row[]) {
    if (all && !confirm("保留仅限本页，将清空跨页采用选择。继续吗？")) return;
    const next = all ? {} : { ...chosen };
    selectAll(false);
    const ids = new Set(keep);
    const remove = items.every((r) => ids.has(r.sid));
    for (const r of items) {
      delete next[r.sid];
      if (remove) ids.delete(r.sid);
      else ids.add(r.sid);
    }
    choose(next);
    retain([...ids]);
    review(undefined);
  }
  function filterQueue(group: string, level: string) {
    if (lock.current || summary) return;
    clear();
    setRows([]);
    showView(undefined);
    turn(1);
    setBucket(group);
    setRisk(level);
  }
  const go = (n: number) => {
    if (lock.current || summary) return;
    if (!all) clear();
    turn(n);
    setRows([]);
    grid.current?.scrollIntoView();
  };
  const change = () => {
    setBucket("pending");
    setRisk("");
    showView(undefined);
    setEstimate(undefined);
    setRows([]);
    clear();
    turn(1);
    display(undefined);
    setRun("");
    report("");
  };
  useEffect(() => {
    let live = true;
    if (!scope || lost) {
      setGroups([]);
      return;
    }
    api<Page>(
      "/samples?page_size=1&cohort_id=" +
        (scope === "*" ? "" : encodeURIComponent(scope)),
    )
      .then((p) => {
        if (live) setGroups(p.source_groups || []);
      })
      .catch((e) => {
        if (live) report(String(e));
      });
    return () => {
      live = false;
    };
  }, [scope, lost, config.sources]);
  useEffect(() => {
    const seq = ++request.current;
    failedImage("");
    clear();
    setRows([]);
    showView(undefined);
    setEstimate(undefined);
    seen.current.clear();
    if (!active || lost || !key || !group || !scope || run) {
      wait("");
      return;
    }
    wait("正在预检，不调用模型");
    report("");
    api<Estimate>("/jobs/preview", "POST", { recipe })
      .then((v) => {
        if (seq !== request.current) return;
        setEstimate(v);
        turn((n) => Math.min(n, Math.max(1, Math.ceil(v.total / size))));
      })
      .catch((e) => {
        if (seq === request.current) report(String(e));
      })
      .finally(() => {
        if (seq === request.current) wait("");
      });
    return () => {
      request.current++;
    };
  }, [recipe, cycle, active, !!group, lost, run]);
  useEffect(() => {
    if (!token || !active || !access) return;
    let live = true;
    setRows([]);
    report("");
    const query = {
      page,
      size,
      group: bucket,
      risk,
      skipped: checkpoint.skipped,
    };
    access
      .send(() =>
        api<QueuePage>("/refinements/" + token + "/page", "POST", query),
      )
      .then((res) => {
        if (live) {
          access.page = query;
          rememberQueue(queue);
          if (restorePosition.current && checkpoint.sid) {
            const pos = res.order.indexOf(checkpoint.sid);
            if (pos >= 0 && Math.floor(pos / size) + 1 !== page) {
              turn(Math.floor(pos / size) + 1);
              return;
            }
          }
          if (res.page !== page) {
            turn(res.page);
            return;
          }
          restorePosition.current = false;
          showView(res);
          setRows(res.items);
          if (previousScroll.current)
            requestAnimationFrame(() => {
              window.scrollTo(0, previousScroll.current);
              previousScroll.current = 0;
            });
        }
      })
      .catch((e) => {
        if (live) {
          report(String(e));
        }
      });
    return () => {
      live = false;
    };
  }, [token, page, size, bucket, risk, active, retryPage]);
  useEffect(() => {
    if (!run) return;
    let live = true,
      timer = 0;
    const poll = async () => {
      try {
        const next = await api<Job>("/jobs/" + run + "?compact=true");
        if (!live) return;
        display(next);
        if (!["queued", "running"].includes(next.state)) {
          setRun("");
          reload();
          return;
        }
      } catch (e) {
        if (live) report("任务进度暂时不可用，正在重新连接");
      }
      if (live) timer = window.setTimeout(poll, 900);
    };
    poll();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [run]);
  async function action(kind: "generate" | "summary" | "commit") {
    if (lock.current || !token || !access || !view || lost || !group) return;
    lock.current = true;
    wait(kind === "summary" ? "复核选择" : "提交中");
    report("");
    try {
      if (kind === "summary") {
        const ids = Object.keys(chosen);
        const result = await access.send(() =>
          api<Summary>("/refinements/" + token + "/summary", "POST", {
            page_key: view?.page_key,
            keep_ids: keep,
            seen: [...seen.current],
            all_eligible: all,
            ids: all ? [] : ids,
            exclude: all ? ids : [],
          }),
        );
        if (result.selected !== count || result.high !== high)
          throw new Error("选择已变化，请重新预检");
        review(result);
      } else {
        const next =
          kind === "generate"
            ? await access.send(() =>
                api<Job>("/jobs", "POST", {
                  recipe: JSON.stringify({
                    ...JSON.parse(recipe),
                    preview_key: token,
                    page_key: view?.page_key,
                  }),
                }),
              )
            : await submitOnce((signal) =>
                api<Job>(
                  "/refinements/confirm",
                  "POST",
                  {
                    ticket: summary!.ticket,
                    recovery: summary!.recovery,
                  },
                  signal,
                ),
              );
        display(next);
        setRun(next.id);
        clear();
      }
    } catch (e) {
      report(String(e));
      notify(String(e), true);
    } finally {
      lock.current = false;
      wait("");
    }
  }
  const disabled = !!busy || !!run || lost;
  function resume() {
    const ids = queue.order.filter(
      (id) => bucket === "skipped" || !checkpoint.skipped.includes(id),
    );
    const id = ids.includes(checkpoint.sid || "") ? checkpoint.sid : ids[0];
    if (id) openSample(id);
    else notify("其余图片已暂时跳过，仍需核对。请切换到暂时跳过。");
  }
  function openSample(id: string) {
    if (!busy && queue.review) {
      if (count && !confirm("进入单图后将清空尚未提交的选择，继续吗？")) return;
      restorePosition.current = true;
      previousScroll.current = window.scrollY;
      remember(queue, id);
      open(id, queue);
    }
  }
  const pager = { page, size, total: view?.total || 0, turn: go };
  const image = (r: Row, mode: string) =>
    "/api/refinements/" +
    token +
    "/" +
    r.sid +
    "/image?mode=" +
    mode +
    "&attempt=" +
    imageAttempt;
  async function loadImage(url: string, signal: AbortSignal) {
    try {
      return await access!.send(async () => {
        const result = await fetch(url, { signal, cache: "no-store" });
        if (!result.ok) {
          const body = await result.json().catch(() => ({}));
          throw new ApiError(result.status, body.detail || "图片暂时无法读取");
        }
        return result.blob();
      });
    } catch (e) {
      if (!signal.aborted) failedImage(String(e));
      throw e;
    }
  }
  return (
    <main className="sourceReview">
      <div className="heading">
        <h1>按来源精修</h1>
        <button onClick={exit}>返回样本库</button>
      </div>
      <section>
        <div className="actions">
          <label>
            处理范围
            <select
              aria-label="处理范围"
              value={scope}
              disabled={!!run || !!busy}
              onChange={(e) => {
                change();
                setGroups([]);
                setScope(e.target.value);
                if (scope) setKey("");
              }}
            >
              <option value="">选择工作集</option>
              <CohortOptions plans={config.cohorts} />
              <option value="*">全库活跃样本（主动选择）</option>
            </select>
          </label>
          <label>
            精修来源
            <select
              aria-label="精修来源"
              value={key}
              disabled={!scope || disabled}
              onChange={(e) => {
                change();
                setKey(e.target.value);
              }}
            >
              <option value="">选择一个来源</option>
              {groups.map((g) => (
                <option value={g.key} key={g.key}>
                  {sourceName(g, groups)}
                </option>
              ))}
            </select>
          </label>
          <button
            disabled={disabled || !key || !scope}
            onClick={() => retry((v) => v + 1)}
          >
            重新预检
          </button>
          {cohort && (
            <strong>
              工作集掩膜 {cohort.mask_confirmed} / {cohort.mask_total} · 还差{" "}
              {cohort.mask_total - cohort.mask_confirmed} 张确认
            </strong>
          )}
        </div>
        <p>{rules} · 只处理交集，查重仍对照全库</p>
        {lost && <p className="danger">原工作集已移除，请重新选择。</p>}
        {!!key && groups.length > 0 && !group && (
          <p className="danger">原来源已失效，请重新选择。</p>
        )}
        {!!scope && !lost && !groups.length && !busy && (
          <p>正在读取范围，若没有来源，请检查工作集内是否有已入库图片。</p>
        )}
        {busy && <b>{busy}…</b>}
        {issue && (
          <p className="danger" role="alert">
            {issue}
            {!!token && !rows.length && (
              <button
                disabled={disabled}
                onClick={() => reloadPage((v) => v + 1)}
              >
                重试本页
              </button>
            )}
          </p>
        )}
        {imageError && (
          <p className="danger" role="alert">
            部分图片未显示 · {imageError}
            <button
              onClick={() => {
                failedImage("");
                retryImage((v) => v + 1);
              }}
            >
              重新加载差异
            </button>
          </p>
        )}
        {job && (
          <div className="note actions">
            <b>
              {job.recipe.confirmation ? "集中确认" : "生成建议"} · {job.done} /{" "}
              {job.total}
            </b>
            {job.recipe.confirmation && (
              <span>
                成功 {job.outcomes.accepted || 0} · 跳过{" "}
                {job.done - (job.outcomes.accepted || 0)}
              </span>
            )}{" "}
            · 失败 {job.failure_count}
            <button onClick={() => showJob(job.id)}>
              进度与明细{job.recipe.confirmation ? " · 撤销" : ""}
            </button>
          </div>
        )}
        {estimate && (
          <>
            <div className="sourceCounts">
              <strong>
                {estimate.total} 张 · {estimate.instances} 个实例
              </strong>
              <strong>
                来源掩膜 {estimate.source_done} / {estimate.source_total}
              </strong>
              <span>筛选内待核对 {view?.counts.pending || 0} 张</span>
              <label className="inline">
                风险
                <select
                  aria-label="精修风险"
                  value={risk}
                  disabled={disabled}
                  onChange={(e) => filterQueue(bucket, e.target.value)}
                >
                  <option value="">全部风险</option>
                  {["high", "medium", "low", "unknown"].map((v) => (
                    <option value={v} key={v}>
                      {maskLabels[v] || "未评级"}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="actions queueTabs">
              {Object.entries(groupsByState).map(([k, title]) => (
                <button
                  key={k}
                  aria-pressed={k === bucket}
                  disabled={disabled}
                  onClick={() => {
                    if (bucket !== k) filterQueue(k, risk);
                  }}
                >
                  {title} {view?.counts[k] || 0}
                </button>
              ))}
            </div>
            <div className="actions">
              <button
                className="primary"
                disabled={disabled || !rows.length}
                onClick={resume}
              >
                {bucket === "confirmed" ? "回看已确认" : "继续上次核对"}
              </button>
              <button
                disabled={
                  disabled || !!estimate.issue || !view?.targets || !rows.length
                }
                onClick={() => action("generate")}
              >
                生成或补齐建议 · {view?.targets || 0} 张
              </button>
              <span className="danger">
                可采用建议中，高风险 {view?.high || 0} 张
              </span>
              <small>
                {estimate.issue || "仅为缺少有效结果的实例生成建议，不改掩膜。"}
              </small>
            </div>
          </>
        )}
      </section>
      {estimate && (
        <>
          <div ref={grid} className="selectionBar">
            <Paging
              {...pager}
              selected={count}
              resize={(n) => {
                if (lock.current || summary) return;
                clear();
                turn(1);
                setRows([]);
                resize(n);
              }}
            />
            <div className="actions">
              <button
                disabled={disabled || !ready.length}
                onClick={() => toggle(ready, !ready.every(picked))}
              >
                {ready.length && ready.every(picked)
                  ? "取消本页采用"
                  : "本页采用可用建议"}
              </button>
              <button
                disabled={disabled || !retainable.length}
                onClick={() => keepCurrent(retainable)}
              >
                {retainable.length &&
                retainable.every((r) => keep.includes(r.sid))
                  ? "取消本页保留"
                  : "本页保留当前掩膜"}
              </button>
              <button disabled={disabled || !count} onClick={clear}>
                清空选择
              </button>
              <button
                disabled={disabled || !capacity || !group || !rows.length}
                onClick={() => {
                  if (
                    keep.length &&
                    !confirm("跨页只采用建议，会清空本页保留选择。继续吗？")
                  )
                    return;
                  retain([]);
                  selectAll(!all);
                  choose({});
                  review(undefined);
                }}
              >
                {all
                  ? "取消跨页全选"
                  : "跨页采用筛选内全部建议 " + capacity + " 张"}
              </button>
              <span>
                {all ? "跨页" : "本页"}已选 {count} 张 · 采用{" "}
                {count - keep.length} · 保留 {keep.length} ·{" "}
                <b className="danger">高风险 {high} 张</b>
              </span>
              <button
                className="primary"
                disabled={!count || disabled || !rows.length}
                onClick={() => action("summary")}
              >
                核对并提交 {count} 张
              </button>
            </div>
            <div className="diffKey">
              <i />
              共同区域 <i />
              建议新增 <i />
              建议删除　勾选表示采用建议。也可点卡片下方“保留当前”。两种操作都会确认整张图。
            </div>
          </div>
          {view && !view.total && (
            <p className="note">
              {bucket === "pending"
                ? "此筛选内已无待核对图片。"
                : "此分类暂无图片。"}{" "}
              可切换分类查看。
            </p>
          )}
          <div className="diffGrid">
            {rows.map((r) => (
              <section
                key={r.sid}
                className={
                  "diffCard" +
                  (picked(r) || keep.includes(r.sid) ? " picked" : "")
                }
              >
                <label className="inline">
                  <input
                    type="checkbox"
                    aria-label={"采用建议 " + r.name}
                    title={r.state === "ready" ? "采用建议" : r.reason}
                    disabled={disabled || r.state !== "ready"}
                    checked={picked(r)}
                    onChange={(e) => toggle([r], e.target.checked)}
                  />
                  <small>
                    {keep.includes(r.sid) ? "已保留待提交" : "采用"}
                  </small>
                  <strong title={r.sid}>{r.name}</strong>
                  <b className={r.risk === "high" ? "danger" : ""}>
                    {maskLabels[r.risk] || states[r.state]}
                  </b>
                </label>
                <button
                  className="diffPair"
                  title="放大变化区域"
                  onClick={() => {
                    expand(r);
                    focus(true);
                  }}
                >
                  <LazyImage
                    src={image(r, "rgb")}
                    load={loadImage}
                    alt="光学图"
                  />
                  <LazyImage
                    src={image(r, "thumb")}
                    load={loadImage}
                    alt="精修差异"
                    seen={() => {
                      seen.current.add(r.sid);
                    }}
                  />
                </button>
                <div
                  className={
                    r.state !== "ready" && r.risk === "high" ? "danger" : ""
                  }
                >
                  {r.reason}
                  {r.state !== "ready" && r.can_keep && " · 可保留当前掩膜"}
                </div>
                {keep.includes(r.sid) ? (
                  <p>
                    <b>保留当前全部 {r.total} 个实例</b> · 不采用建议
                  </p>
                ) : (
                  <p>
                    拟改 {r.accept.length} 个{" "}
                    {r.accept.map((n) => r.labels[n]).join(" ")} · 保留{" "}
                    {r.total - r.accept.length} 个
                  </p>
                )}
                {!!r.missing.length && (
                  <p className="danger">
                    未处理 {r.missing.map((n) => r.labels[n]).join(" ")}
                  </p>
                )}
                {r.reasons.length > 0 && (
                  <p className="riskText">{r.reasons.join("；")}</p>
                )}
                {Object.keys(r.kept).length > 0 && (
                  <details>
                    <summary>查看保留原因</summary>
                    {Object.entries(r.kept).map(([n, text]) => (
                      <p key={n}>
                        {r.labels[n]} {text}
                      </p>
                    ))}
                  </details>
                )}
                <div className="actions">
                  <button
                    onClick={() => {
                      expand(r);
                      focus(false);
                    }}
                  >
                    查看整图
                  </button>
                  <button
                    disabled={disabled || !r.can_keep}
                    aria-pressed={keep.includes(r.sid)}
                    title={r.can_keep ? "只确认已保存的掩膜" : r.reason}
                    onClick={() => keepCurrent([r])}
                  >
                    {keep.includes(r.sid) ? "已选保留" : "保留当前"}
                  </button>
                  <button disabled={disabled} onClick={() => openSample(r.sid)}>
                    单图细修
                  </button>
                </div>
              </section>
            ))}
          </div>
          <Paging {...pager} />
          {zoom && (
            <div className="backdrop" onClick={() => expand(undefined)}>
              <section
                className="diffZoom"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="actions">
                  <strong>{zoom.name}</strong>
                  <button onClick={() => focus(!crop)}>
                    {crop ? "查看整图" : "放大变化区域"}
                  </button>
                  <button onClick={() => expand(undefined)}>关闭放大</button>
                </div>
                <LazyImage
                  load={loadImage}
                  alt="精修局部对照"
                  src={image(zoom, crop ? "crop" : "whole")}
                />
              </section>
            </div>
          )}
          {summary && (
            <div className="backdrop">
              <section role="dialog" aria-label="集中确认" className="decision">
                <h2>
                  确认所选整图 · 采用 {summary.adopted} 张，保留当前{" "}
                  {summary.retained} 张
                </h2>
                <b>{scopeText}</b>
                <p>
                  {rules} · {currentFilter} ·{" "}
                  {all ? "跨页" : "第 " + page + " 页"}
                </p>
                <p>
                  选中 {summary.selected} 张 · 修改 {summary.changed} 个实例 ·
                  保留 {summary.kept} 个实例
                </p>
                <p className="danger">
                  高风险 {summary.high} 张 · 未显示过差异的图片{" "}
                  {summary.unseen.length} 张
                </p>
                {!!summary.unseen.length && (
                  <details>
                    <summary>未查看的图片 · 仍将确认</summary>
                    {summary.unseen.join("、")}
                  </details>
                )}
                {!!summary.high && (
                  <details>
                    <summary>高风险明细</summary>
                    {summary.high_names.join("、")}
                  </details>
                )}
                <p>
                  未勾选 {summary.unselected} 张 · 不符合条件{" "}
                  {(view?.total || 0) - summary.unselected - count} 张
                </p>
                {Object.entries(summary.skipped).map(([k, n]) => (
                  <small key={k}>
                    {k} {n} 张　
                  </small>
                ))}
                <p>
                  同图在其他工作集也会更新。仅改变边界的图需更新相应统计、编号图和文字。不会生成或审核文字。
                </p>
                {issue && (
                  <p className="danger" role="alert">
                    {issue}
                  </p>
                )}
                <div className="actions">
                  <button disabled={disabled} onClick={() => review(undefined)}>
                    取消，返回查看明细
                  </button>
                  <button
                    className="primary"
                    disabled={disabled}
                    onClick={() => action("commit")}
                  >
                    确认提交 {summary.selected} 张
                  </button>
                </div>
              </section>
            </div>
          )}
        </>
      )}
    </main>
  );
}
