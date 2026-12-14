import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  MountainSnow,
  Grid2x2,
  ScanLine,
  MapPinned,
  Library,
  Check,
  ChevronRight,
  ChevronLeft,
  AlertCircle,
  Layers,
} from "lucide-react";
import { SampleListPane, emptyFilters, Filters, Page } from "./SampleListPane";
import { ImportDialog } from "./ImportDialog";
import { Receipt, receiptText } from "./SourceImport";
import { BatchJobDrawer } from "./BatchJobDrawer";
import { api, labels, Sample, Settings, name } from "./api";
import "./styles/tokens.css";
import { StudioTools, ToolNav } from "./StudioTools";
import { Desk } from "./Desk";
import { Knowledge } from "./Knowledge";
import "./style.css";

const nav = ["样本库", "标注工作台", "空间与研判", "知识库与导出"];
const icons = [Grid2x2, ScanLine, MapPinned, Library];
function App() {
  const [page, setPage] = useState(0),
    [sample, select] = useState<Sample>(),
    [drawer, draw] = useState(false),
    [config, configure] = useState<Settings>(),
    [modal, show] = useState(false),
    [jobId, focusJob] = useState(""),
    [lastImport, receipt] = useState<Receipt>(),
    [editId, edit] = useState(""),
    [toast, setToast] = useState({ text: "", error: false });
  const [filters, filter] = useState(emptyFilters),
    [number, turn] = useState(1),
    [tick, refresh] = useState(0),
    [loadedTick, loaded] = useState(-1);
  const [result, setResult] = useState<Page>({
    page: 1,
    items: [],
    sources: {},
    counts: { total: 0, passed: 0 },
    total: 0,
  });
  const change = (key: keyof Filters, value: string) => {
    setResult((r) => ({ ...r, items: [] }));
    filter((f) => ({
      ...f,
      [key]: value,
      ...(key === "mask_filter" && value ? { sort: "mask" } : {}),
    }));
    turn(1);
  };
  const fetchPage = (num: number, f = filters) =>
    api<Page>("/samples?page=" + num + "&" + new URLSearchParams(f));
  const [dirty, setDirty] = useState(false);
  const notify = (text: string, error = false) => setToast({ text, error });
  const init = () => refresh((k) => k + 1);
  const cohortVersion = config ? (config.cohort_api_version ?? 0) : null;
  const assessmentVersion = config?.assessment_version;
  const refinementVersion = config?.refinement_version;
  useEffect(() => {
    let live = true;
    async function reconnect() {
      try {
        const settings = await api<Settings>("/settings");
        if (
          live &&
          ((settings.cohort_api_version ?? 0) !== cohortVersion ||
            settings.assessment_version !== assessmentVersion ||
            settings.refinement_version !== refinementVersion)
        )
          init();
      } catch (e) {
        if (live) notify(String(e), true);
      }
    }
    window.addEventListener("focus", reconnect);
    window.addEventListener("online", reconnect);
    return () => {
      live = false;
      window.removeEventListener("focus", reconnect);
      window.removeEventListener("online", reconnect);
    };
  }, [cohortVersion, assessmentVersion, refinementVersion]);
  useEffect(() => {
    if (!("BroadcastChannel" in window)) return;
    const channel = new BroadcastChannel("studio-cohorts");
    channel.onmessage = init;
    return () => channel.close();
  }, []);
  const lostCohort = !!(
    config &&
    filters.cohort_id &&
    !config.cohorts.some((c) => c.cohort_id === filters.cohort_id)
  );
  useEffect(() => {
    if (!lostCohort) return;
    if (page === 1 || page === 2) {
      notify("此工作集已移除。当前标注仍可保存，请返回样本库重新选择。", true);
    } else {
      change("cohort_id", "");
      notify("工作集已移除，已解除样本库的工作集筛选");
    }
  }, [lostCohort, page]);
  useEffect(() => {
    let live = true;
    Promise.all([
      api<Settings>("/settings"),
      api("/sources"),
      api("/hazards"),
      api("/cohorts"),
    ])
      .then(([settings, sources, hazards, cohorts]) => {
        if (!live) return;
        configure({ ...settings, sources, hazards, cohorts });
        loaded(tick);
      })
      .catch((e) => notify(String(e), true));
    return () => {
      live = false;
    };
  }, [tick]);
  useEffect(() => {
    // 刷新时先确认原工作集仍可用，避免向已移除的名单请求样本。
    if (lostCohort || loadedTick !== tick) return;
    let active = true;
    const timer = setTimeout(() => {
      fetchPage(number)
        .then((r) => {
          if (active) setResult(r);
        })
        .catch((e) => notify(String(e), true));
    }, 120);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [filters, number, tick, loadedTick, lostCohort]);
  useEffect(() => {
    const id = setTimeout(() => setToast({ text: "", error: false }), 5500);
    return () => clearTimeout(id);
  }, [toast]);
  useEffect(() => {
    const leave = (e: BeforeUnloadEvent) => {
      if (dirty) e.preventDefault();
    };
    window.addEventListener("beforeunload", leave);
    return () => window.removeEventListener("beforeunload", leave);
  }, [dirty]);
  const index = result.items.findIndex((i) => i.id === sample?.id);
  async function go(p: number, s?: Sample, confirmed = false) {
    if (p !== 4) edit("");
    const next = s || sample || result.items[0];
    if (
      !confirmed &&
      dirty &&
      ((s && s.id !== sample?.id) || p === 0 || p >= 3) &&
      !confirm("尚有未保存的修改，确认离开？")
    )
      return;
    try {
      if (p === 1 || p === 2) {
        if (!next) {
          show(true);
          return;
        }
        if (next.quality_metrics?.readable === false) {
          notify("文件无法读取，请在隔离审核区处置", true);
          return;
        }
        if (!sample || sample.id !== next.id || page === 0 || page >= 3) {
          select(await api<Sample>("/samples/" + next.id));
          setDirty(false);
        }
      } else {
        setDirty(false);
        init();
        select(undefined);
      }
      setToast({ text: "", error: false });
      setPage(p);
      window.scrollTo(0, 0);
    } catch (e) {
      notify(String(e), true);
    }
  }
  async function startReview() {
    const f = { ...filters, quality: "pending", sort: "risk" };
    try {
      const r = await fetchPage(1, f);
      if (!r.total) {
        notify("没有待核验样本");
        return;
      }
      filter(f);
      turn(1);
      setResult(r);
      go(1, r.items[0]);
    } catch (e) {
      notify(String(e), true);
    }
  }
  async function step(delta: number) {
    if (dirty && !confirm("放弃未保存的修改？")) return;
    const pos = index + delta;
    if (result.items[pos]) {
      go(page, result.items[pos], true);
      return;
    }
    const n = number + delta;
    try {
      const r = await fetchPage(n);
      const item = delta === 1 ? r.items[0] : r.items.at(-1);
      if (item) {
        turn(n);
        setResult(r);
        go(page, item, true);
      }
    } catch (e) {
      notify(String(e), true);
    }
  }
  async function nextMask() {
    const f = { ...filters, mask_filter: "pending", sort: "mask" };
    const r = await fetchPage(1, f);
    filter(f);
    turn(1);
    setResult(r);
    if (r.items.length) await go(1, r.items[0], true);
    else {
      filter({ ...f, mask_filter: "" });
      await go(0, undefined, true);
      notify("当前筛选范围已核对完毕");
    }
  }
  function openJobs(id = "") {
    focusJob(id);
    init();
    draw(true);
  }
  function imported(r: Receipt) {
    show(false);
    init();
    if (r.background) {
      openJobs(r.job);
      return;
    }
    receipt(r);
    notify(receiptText(r), !!r.failed);
  }
  function viewJob(id: string, masks = false, cohort_id = "") {
    if (dirty && !confirm("尚有未保存的修改，确认离开？")) return;
    draw(false);
    receipt(undefined);
    filter({
      ...emptyFilters,
      job: id,
      cohort_id,
      ...(masks ? { sort: "mask", mask_filter: id ? "" : "pending" } : {}),
    });
    turn(1);
    go(0, undefined, true);
  }
  return (
    <>
      <header>
        <div className="brand">
          <div className="logo">
            <MountainSnow size={25} />
          </div>
          GeoHazard <b>Studio</b>
        </div>
        <nav>
          {nav.map((n, i) => {
            const Icon = icons[i];
            return (
              <button
                key={n}
                className={page === i ? "active" : ""}
                onClick={() => go(i)}
              >
                <Icon size={17} />
                {n}
              </button>
            );
          })}
        </nav>
        <button className="batch" onClick={() => openJobs()}>
          <Layers />
          批量任务
        </button>
        <div className="conn">
          <i />
          {config?.test_profile
            ? "隔离测试"
            : config?.offline
              ? "离线工作区"
              : "本地工作区"}{" "}
          <small>V1.0</small>
        </div>
      </header>
      {(page === 0 || page >= 3) && <ToolNav page={page} go={go} />}
      {page >= 4 ? (
        config && (
          <StudioTools
            page={page}
            editId={editId}
            imported={imported}
            config={config}
            reload={init}
            reviewCohort={(id) => {
              filter({ ...emptyFilters, cohort_id: id });
              turn(1);
              go(0);
            }}
            go={go}
            notify={notify}
          />
        )
      ) : page === 0 ? (
        <>
          {lastImport && (
            <div className="receipt actions">
              <span>{receiptText(lastImport)}</span>
              <button onClick={() => viewJob(lastImport.job)}>
                查看本次样本
              </button>
              <button onClick={() => openJobs(lastImport.job)}>任务详情</button>
              <button onClick={() => receipt(undefined)}>收起</button>
            </div>
          )}
          <SampleListPane
            cohorts={config?.cohorts || []}
            hazards={config?.hazards || {}}
            result={result}
            filters={filters}
            change={change}
            turn={turn}
            open={(s) => go(1, s)}
            show={() => show(true)}
            reload={init}
            start={startReview}
          />
        </>
      ) : page === 3 ? (
        config && (
          <Knowledge config={config} notify={notify} openExport={() => go(7)} />
        )
      ) : (
        sample && (
          <>
            <div className="crumb">
              <button onClick={() => go(0)}>样本库</button>
              <ChevronRight />
              <b>{sample.source}</b>
              <span title={sample.key}>{name(sample)}</span>
              <span className={"status " + sample.review.status}>
                {labels[sample.review.status]}
              </span>
              <div className="row">
                <button
                  title="上一例"
                  disabled={lostCohort || (index <= 0 && number === 1)}
                  onClick={() => step(-1)}
                >
                  <ChevronLeft />
                </button>
                {(number - 1) * 40 + index + 1} / {result.total}
                <button
                  title="下一例"
                  disabled={
                    lostCohort || (number - 1) * 40 + index + 1 >= result.total
                  }
                  onClick={() => step(1)}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
            <Desk
              key={sample.id + "-" + sample.hazard_type}
              s={sample}
              page={page}
              setPage={go}
              config={config!}
              notify={notify}
              nextMask={nextMask}
              update={select}
              setDirty={setDirty}
            />
          </>
        )
      )}
      {drawer && config && (
        <BatchJobDrawer
          initialJob={jobId}
          viewJob={viewJob}
          config={config}
          notify={notify}
          close={() => {
            draw(false);
            init();
          }}
        />
      )}
      {modal && config && (
        <ImportDialog
          config={config}
          notify={notify}
          close={() => show(false)}
          refresh={init}
          imported={imported}
          manage={(id) => {
            show(false);
            edit(id);
            go(4);
          }}
        />
      )}
      {toast.text && (
        <div
          className={"toast " + (toast.error ? "error" : "")}
          onClick={() => notify("")}
        >
          {toast.error ? <AlertCircle /> : <Check />}
          {toast.text}
        </div>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
