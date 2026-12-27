import { useState } from "react";
import { LazyImage, Paging, SourceGroup, sourceName } from "./Paging";
import {
  ArrowUpRight,
  Plus,
  Search,
  SlidersHorizontal,
  Layers,
  MapPin,
  ArrowRight,
  RefreshCw,
  Database,
  AlertCircle,
  ListChecks,
} from "lucide-react";
import {
  labels,
  Hazard,
  disposition,
  Sample,
  sampleBadge,
  statuses,
  name,
  fraction,
  priorities,
  draftLabels,
} from "./api";
import { maskLabels } from "./RefinementPanel";
import { CohortOptions, Cohort } from "./Cohorts";
export const emptyFilters = {
  cohort_id: "",
  job: "",
  q: "",
  hazard: "",
  triage: "",
  old_template: "false",
  drafting: "",
  mask_filter: "",
  source: "",
  status: "",
  layer: "",
  area: "",
  quality: "",
  sort: "risk",
  split: "",
};
export type Filters = typeof emptyFilters;
export type Page = {
  items: Sample[];
  source_groups?: SourceGroup[];
  page_size?: number;
  sources: Record<string, number>;
  counts: Record<string, number>;
  page: number;
  total: number;
};
export function SampleListPane({
  filters,
  size,
  resize,
  refine,
  cohorts,
  hazards,
  change,
  result,
  turn,
  open,
  show,
  reload,
  start,
}: {
  filters: Filters;
  size: number;
  resize: (n: number) => void;
  refine: (ids: string[]) => void;
  cohorts: Cohort[];
  hazards: Record<string, Hazard>;
  change: (k: keyof Filters, v: string) => void;
  result: Page;
  turn: (p: number) => void;
  open: (s: Sample) => void;
  show: () => void;
  reload: () => void;
  start: () => void;
}) {
  const [choices, setChoices] = useState<{ page: Page; ids: string[] }>();
  const [moreOpen, setMoreOpen] = useState(false);
  const selected = choices?.page === result ? choices.ids : [];
  const pick = (ids: string[]) => setChoices({ page: result, ids });
  const groups = result.source_groups || [];
  const cohort = cohorts.find((c) => c.cohort_id === filters.cohort_id);
  const { items, counts, page } = result,
    total = Object.values(result.sources).reduce((a, b) => a + b, 0),
    ready = counts.ready ?? counts.passed ?? 0,
    percentage = counts.total ? Math.round((ready * 100) / counts.total) : 0;
  const { q: search, source, status, layer, area, quality } = filters;
  const advancedActive = [
    status,
    area,
    quality,
    filters.split,
    filters.hazard,
    filters.triage,
    filters.old_template === "true" ? "1" : "",
  ].filter(Boolean).length;
  const showAdvanced = moreOpen || advancedActive > 0;
  const query = (v: string) => change("q", v),
    choose = (v: string) => change("source", v),
    filter = (v: string) => change("status", v),
    setLayer = (v: string) => change("layer", v),
    setArea = (v: string) => change("area", v),
    setQuality = (v: string) => change("quality", v);
  return (
    <main>
      <div className="heading">
        <div>
          <div className="eyebrow">DATA LIBRARY</div>
          <h1>
            样本库 <span>{total}</span>
          </h1>
        </div>
        <div className="row">
          <select
            aria-label="筛选工作集"
            value={filters.cohort_id}
            onChange={(e) => change("cohort_id", e.target.value)}
          >
            <option value="">全部工作集</option>
            <CohortOptions plans={cohorts} />
          </select>
          <button className="auditStart" onClick={start}>
            <ListChecks />
            顺序浏览
          </button>
          <button title="刷新" onClick={reload}>
            <RefreshCw />
          </button>
          <button className="primary" onClick={show}>
            <Plus />
            导入数据
          </button>
        </div>
      </div>
      {cohort && (
        <div className="maskProgress">
          <b>
            掩膜确认 {cohort.mask_confirmed} / {cohort.mask_total}
          </b>
          <span>
            文本已就绪 {cohort.drafted} 张
            {cohort.reviewed > 0 ? ` · 专家核验 ${cohort.reviewed} 张` : ""}
          </span>
          <button onClick={() => change("mask_filter", "pending")}>
            继续核对掩膜
          </button>
        </div>
      )}
      {filters.job && (
        <div className="actions jobFilter">
          仅查看任务 {filters.job} · {result.total} 张{" "}
          <button onClick={() => change("job", "")}>清除任务筛选</button>
        </div>
      )}
      <div className="summary">
        <div className="progress">
          <div className="row">
            <strong>文本生产进度</strong>
            <b>{percentage}%</b>
          </div>
          <div className="track">
            <div style={{ width: percentage + "%" }} />
          </div>
          <small>
            {ready} / {counts.total} 已就绪
            {(counts.manual_edited ?? 0) > 0
              ? ` · 人工修订 ${counts.manual_edited}`
              : ""}
          </small>
        </div>
        <div>
          <small>掩膜已确认</small>
          <h2>{counts.mask_confirmed ?? 0}</h2>
        </div>
        <button
          type="button"
          className={
            "kpiBtn" + (filters.drafting === "attention" ? " active" : "")
          }
          title="点击一键筛选高价值隐蔽滑坡与云影软告警样本"
          onClick={() =>
            change(
              "drafting",
              filters.drafting === "attention" ? "" : "attention",
            )
          }
        >
          <small>需关注（冲突/告警）</small>
          <h2>{counts.attention ?? 0}</h2>
        </button>
        <div>
          <small>含多源观测</small>
          <h2>{counts.multi ?? 0}</h2>
        </div>
        <div>
          <small>含地理坐标</small>
          <h2>{counts.geo ?? 0}</h2>
        </div>
      </div>
      <div className="bar">
        <div className="tabs">
          <button className={!source ? "on" : ""} onClick={() => choose("")}>
            全部来源 <span>{total}</span>
          </button>
          {groups.map((g) => (
            <button
              key={g.key}
              className={g.key === source ? "on" : ""}
              onClick={() => choose(g.key)}
            >
              {sourceName(g, groups)} <span>{g.total}</span>
            </button>
          ))}
        </div>
        <div className="search">
          <Search />
          <input
            placeholder="查找区域或样本编号"
            value={search}
            onChange={(e) => query(e.target.value)}
          />
        </div>
      </div>
      <div className="filters">
        <SlidersHorizontal />
        <select
          aria-label="模态"
          value={layer}
          onChange={(e) => setLayer(e.target.value)}
        >
          <option value="">全部图层</option>
          {["RGB", "Before", "InSAR", "DEM", "SAR", "IR", "MS"].map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
        <select
          aria-label="掩膜进度"
          value={filters.mask_filter}
          onChange={(e) => change("mask_filter", e.target.value)}
        >
          <option value="">掩膜进度</option>
          {Object.entries(maskLabels).map(([key, v]) => (
            <option key={key} value={key}>
              {v}
            </option>
          ))}
        </select>
        <select
          aria-label="研判进度"
          value={filters.drafting}
          onChange={(e) => change("drafting", e.target.value)}
        >
          <option value="">文本状态</option>
          {Object.entries(draftLabels).map(([key, v]) => (
            <option value={key} key={key}>
              {v}
            </option>
          ))}
        </select>
        <select
          aria-label="排序"
          value={filters.sort}
          onChange={(e) => change("sort", e.target.value)}
        >
          <option value="risk">风险优先</option>
          <option value="mask">掩膜风险优先</option>
          <option value="created">入库顺序</option>
        </select>
        <button
          type="button"
          className={showAdvanced ? "on" : ""}
          onClick={() => setMoreOpen((v) => !v)}
        >
          {showAdvanced ? "收起筛选" : "更多筛选"}
          {advancedActive > 0 ? ` (${advancedActive})` : ""}
        </button>
        <small>共 {counts.total} 例</small>
      </div>
      {showAdvanced && (
        <div className="filters moreFilters">
          <select
            aria-label="审核状态"
            value={status}
            onChange={(e) => filter(e.target.value)}
          >
            <option value="">审核状态（全部）</option>
            {statuses.map((k) => (
              <option key={k} value={k}>
                {labels[k]}
              </option>
            ))}
          </select>
          <select
            aria-label="面积"
            value={area}
            onChange={(e) => setArea(e.target.value)}
          >
            <option value="">标注占比</option>
            <option value="0">空标注</option>
            <option value="1">0 ~ 5%</option>
            <option value="2">≥ 5%</option>
          </select>
          <select
            aria-label="质量"
            value={quality}
            onChange={(e) => setQuality(e.target.value)}
          >
            <option value="">质量标记</option>
            <option value="hard">难例</option>
            <option value="warning">数据提示</option>
            <option value="stale">内容过期</option>
            <option value="risk">疑难优先</option>
            <option value="pending">尚未专家核验</option>
          </select>
          <select
            aria-label="数据划分"
            value={filters.split}
            onChange={(e) => change("split", e.target.value)}
          >
            <option value="">所有划分</option>
            {["train", "val", "test"].map((k) => (
              <option key={k} value={k}>
                {labels[k]}
              </option>
            ))}
          </select>
          <select
            aria-label="按灾种筛选"
            value={filters.hazard}
            onChange={(e) => change("hazard", e.target.value)}
          >
            <option value="">全部灾种</option>
            {Object.values(hazards).map((h) => (
              <option key={h.code} value={h.code}>
                {h.name}
              </option>
            ))}
          </select>
          <select
            aria-label="按处置筛选"
            value={filters.triage}
            onChange={(e) => change("triage", e.target.value)}
          >
            <option value="">全部处置</option>
            {Object.entries(disposition).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <label className="inline">
            <input
              type="checkbox"
              checked={filters.old_template === "true"}
              onChange={(e) => change("old_template", String(e.target.checked))}
            />
            旧模板
          </label>
        </div>
      )}
      <div className="reviewBar">
        <Paging
          page={page}
          size={size}
          total={counts.total}
          turn={turn}
          resize={resize}
          selected={selected.length}
        />
        <div className="actions">
          <button
            disabled={!items.length}
            onClick={() =>
              pick(
                selected.length === items.length ? [] : items.map((s) => s.id),
              )
            }
          >
            {selected.length && selected.length === items.length
              ? "取消本页全选"
              : "本页全选"}
          </button>
          <button className="primary" onClick={() => refine(selected)}>
            按来源精修
            {selected.length ? " · 已选 " + selected.length + " 张" : ""}
          </button>
        </div>
      </div>
      <div className="gallery">
        {items.map((s) => (
          <div className="pickTile" key={s.id}>
            <input
              type="checkbox"
              aria-label={"勾选 " + s.key}
              checked={selected.includes(s.id)}
              onChange={(e) =>
                pick(
                  e.target.checked
                    ? [...selected, s.id]
                    : selected.filter((id) => id !== s.id),
                )
              }
            />
            <button className="tile" onClick={() => open(s)}>
              <div className="photo">
                {s.quality_metrics?.readable === false ? (
                  <span className="blank">文件不可用</span>
                ) : (
                  <LazyImage
                    src={"/api/samples/" + s.id + "/thumbnail"}

                    alt={s.key}
                  />
                )}
                {s.warnings.some((k) => k.includes("无对比度")) && (
                  <span className="blank">
                    <AlertCircle />
                    影像无对比度 · 待核验
                  </span>
                )}
                {(() => {
                  const badge = sampleBadge(s);
                  return (
                    <span className={"status " + badge.tone}>
                      {badge.label}
                    </span>
                  );
                })()}
                <div className="dims">
                  {s.width} × {s.height}
                </div>
                <div className="open">
                  <ArrowUpRight />
                </div>
              </div>
              <div className="meta">
                <div className="row">
                  <small className={"risk r" + s.needs_review_priority}>
                    {priorities[s.needs_review_priority]}
                  </small>
                  {s.mask_state && <small>{maskLabels[s.mask_state]}</small>}
                  {s.drafting &&
                    (!s.stale ||
                      ["running", "suggested"].includes(s.drafting)) && (
                      <small>{draftLabels[s.drafting]}</small>
                    )}
                  {s.stale && <small className="danger">内容过期</small>}
                </div>
                <div className="row">
                  <small>
                    {s.source} · {labels[s.split]}
                  </small>
                  {s.crs && <MapPin size={14} />}
                </div>
                <small>
                  {s.hazard_types.map((k) => hazards[k]?.name).join(" / ")} ·{" "}
                  {s.quality_checked ? disposition[s.triage_status] : "待质检"}
                </small>
                <strong title={s.key}>{name(s)}</strong>
                <div className="row">
                  <div>
                    {s.available_modalities.map((m) => (
                      <span className={"tag " + m} key={m}>
                        {m}
                      </span>
                    ))}
                  </div>
                  <small>
                    <Layers size={13} /> {fraction(s)}
                  </small>
                </div>
              </div>
            </button>
          </div>
        ))}
      </div>
      {!counts.total && (
        <div className="empty">
          <Database size={34} />
          <h2>{total ? "没有符合条件的样本" : "导入第一组遥感影像"}</h2>
          <button
            onClick={() => {
              if (!total) show();
              else {
                change("job", "");
                change("cohort_id", "");
                change("hazard", "");
                change("triage", "");
                change("old_template", "false");
                query("");
                change("split", "");
                filter("");
                choose("");
                setQuality("");
                setArea("");
                setLayer("");
              }
            }}
          >
            {total ? "清除筛选" : "打开导入向导"}
            <ArrowRight />
          </button>
        </div>
      )}
      <Paging page={page} size={size} total={counts.total} turn={turn} />
    </main>
  );
}
