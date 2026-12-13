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
  X,
  ArrowRight,
  AlertCircle,
  Layers,
} from "lucide-react";
import { SampleListPane, emptyFilters, Filters, Page } from "./SampleListPane";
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
    [busy, setBusy] = useState(false),
    [toast, setToast] = useState({ text: "", error: false });
  const [filters, filter] = useState(emptyFilters),
    [number, turn] = useState(1),
    [tick, refresh] = useState(0);
  const [result, setResult] = useState<Page>({
    page: 1,
    items: [],
    sources: {},
    counts: { total: 0, passed: 0 },
    total: 0,
  });
  const change = (key: keyof Filters, value: string) => {
    setResult((r) => ({ ...r, items: [] }));
    filter((f) => ({ ...f, [key]: value }));
    turn(1);
  };
  const fetchPage = (num: number, f = filters) =>
    api<Page>("/samples?page=" + num + "&" + new URLSearchParams(f));
  const [adapter, setAdapter] = useState("demo"),
    [dirty, setDirty] = useState(false);
  const notify = (text: string, error = false) => setToast({ text, error });
  const init = () => refresh((k) => k + 1);
  useEffect(() => {
    Promise.all([
      api<Settings>("/settings"),
      api("/sources"),
      api("/hazards"),
      api("/cohorts"),
    ])
      .then(([settings, sources, hazards, cohorts]) =>
        configure({ ...settings, sources, hazards, cohorts }),
      )
      .catch((e) => notify(String(e), true));
  }, [tick]);
  useEffect(() => {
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
  }, [filters, number, tick]);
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
  async function ingest(form: HTMLFormElement) {
    setBusy(true);
    const data = Object.fromEntries(new FormData(form));
    try {
      const res = await api("/datasets/import", "POST", data);
      await init();
      show(false);
      notify(
        "已新增 " + res.added + " 例 · 跳过重复记录 " + (res.total - res.added),
      );
    } catch (e) {
      notify(String(e), true);
    } finally {
      setBusy(false);
    }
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
        <button className="batch" onClick={() => draw(true)}>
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
          <small>V4.0</small>
        </div>
      </header>
      {(page === 0 || page >= 3) && <ToolNav page={page} go={go} />}
      {page >= 4 ? (
        config && (
          <StudioTools
            page={page}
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
      ) : page === 3 ? (
        config && <Knowledge config={config} notify={notify} />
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
                  disabled={index <= 0 && number === 1}
                  onClick={() => step(-1)}
                >
                  <ChevronLeft />
                </button>
                {(number - 1) * 40 + index + 1} / {result.total}
                <button
                  title="下一例"
                  disabled={(number - 1) * 40 + index + 1 >= result.total}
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
              update={select}
              setDirty={setDirty}
            />
          </>
        )
      )}
      {drawer && config && (
        <BatchJobDrawer
          config={config}
          notify={notify}
          close={() => {
            draw(false);
            init();
          }}
        />
      )}
      {modal && (
        <div className="backdrop">
          <form
            className="modal"
            onSubmit={(e) => {
              e.preventDefault();
              ingest(e.currentTarget);
            }}
          >
            <div className="row">
              <h2>导入数据</h2>
              <button type="button" disabled={busy} onClick={() => show(false)}>
                <X />
              </button>
            </div>
            <p>原始数据只读，重复导入将保留已有的审核记录。</p>
            <button
              type="button"
              onClick={() => {
                show(false);
                go(4);
              }}
            >
              登记任意本地目录
            </button>
            <label>
              数据格式
              <select
                name="source"
                value={adapter}
                onChange={(e) => setAdapter(e.target.value)}
              >
                {config?.adapters.map((k) => (
                  <option key={k} value={k}>
                    {k === "demo" ? "首轮样本 · 3 个来源，共 12 例" : k}
                  </option>
                ))}
              </select>
            </label>
            {adapter === "demo" ? (
              <div className="note">
                GDCLD 纯光学、多源滑坡及 GVLM 灾前灾后各 4 例。仅使用本机文件。
              </div>
            ) : (
              <>
                <label>
                  本地目录（.env）
                  <code>
                    {config?.roots[
                      config.adapter_roots[adapter] || "IMPORT_ROOT"
                    ] || "尚未设置 IMPORT_ROOT"}
                  </code>
                </label>
                {["GeoTIFF", "LabelMe", "COCO", "GVLM"].includes(adapter) && (
                  <label>
                    清单或标注文件
                    <input
                      name="index"
                      placeholder={
                        adapter === "GVLM"
                          ? "留空使用四个预设区域"
                          : "相对目录内的文件名，如 sample.json"
                      }
                      required={adapter !== "GVLM"}
                    />
                  </label>
                )}
                <div className="row">
                  {adapter !== "GVLM" && (
                    <label>
                      划分
                      <select name="split">
                        <option value="train">训练</option>
                        <option value="val">验证</option>
                        {adapter !== "mm-dataset" && (
                          <option value="test">测试</option>
                        )}
                      </select>
                    </label>
                  )}
                  <label>
                    起始序号
                    <input
                      type="number"
                      defaultValue="0"
                      min="0"
                      name="offset"
                    />
                  </label>
                  <label>
                    读取数量
                    <input
                      type="number"
                      name="count"
                      min="1"
                      max="20"
                      defaultValue="4"
                    />
                  </label>
                </div>
              </>
            )}
            <label>
              最小实例面积（像素）
              <input
                type="number"
                name="minimum_area_px"
                defaultValue="1"
                min="1"
              />
            </label>
            <button className="primary" disabled={busy}>
              {busy ? "正在核对与导入…" : "确认导入"}
              <ArrowRight />
            </button>
          </form>
        </div>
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
