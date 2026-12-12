import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  MountainSnow,
  Grid2x2,
  ScanLine,
  MapPinned,
  Library,
  ArrowUpRight,
  Plus,
  Search,
  Check,
  ChevronRight,
  SlidersHorizontal,
  Layers,
  MapPin,
  ChevronLeft,
  X,
  ArrowRight,
  RefreshCw,
  Database,
  AlertCircle,
} from "lucide-react";
import {
  api,
  labels,
  Sample,
  Settings,
  statuses,
  url,
  name,
  fraction,
} from "./api";
import { Desk } from "./Desk";
import { Knowledge } from "./Knowledge";
import "./style.css";

const nav = ["样本库", "标注工作台", "空间与研判", "知识库与导出"];
const icons = [Grid2x2, ScanLine, MapPinned, Library];
function App() {
  const [page, setPage] = useState(0),
    [data, setData] = useState<Sample[]>([]),
    [selected, select] = useState(""),
    [config, configure] = useState<Settings>(),
    [modal, show] = useState(false),
    [busy, setBusy] = useState(false),
    [toast, setToast] = useState({ text: "", error: false });
  const [search, query] = useState(""),
    [source, choose] = useState(""),
    [status, filter] = useState(""),
    [layer, setLayer] = useState(""),
    [area, setArea] = useState(""),
    [quality, setQuality] = useState("");
  const [adapter, setAdapter] = useState("demo"),
    [dirty, setDirty] = useState(false);
  const notify = (text: string, error = false) => setToast({ text, error });
  const init = async () => {
    try {
      configure(await api("/settings"));
      setData(await api("/samples"));
    } catch (e) {
      notify(String(e), true);
    }
  };
  useEffect(() => {
    init();
  }, []);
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
  const items = data.filter(
    (s) =>
      (!source || s.source === source) &&
      (!status || s.review.status === status) &&
      (!layer || s.available_modalities.includes(layer)) &&
      (!area ||
        (area === "0"
          ? s.fraction === 0
          : area === "1"
            ? s.fraction > 0 && s.fraction < 0.05
            : s.fraction >= 0.05)) &&
      (!quality ||
        (quality === "hard" ? s.review.hard : s.warnings.length > 0)) &&
      (s.key + name(s)).toLowerCase().includes(search.toLowerCase()),
  );
  const sample = data.find((s) => s.id === selected) || items[0] || data[0];
  const index = items.findIndex((s) => s.id === sample?.id);
  function go(p: number, s?: Sample) {
    if (
      dirty &&
      ((s && s.id !== sample.id) || p === 0 || p === 3) &&
      !confirm("尚未保存，确认离开并放弃本次修改？")
    )
      return;
    if (p === 1 || p === 2) {
      if (!sample) {
        show(true);
        return;
      }
      select((s || sample).id);
    }
    if (p === 0 || p === 3 || (s && s.id !== sample.id)) setDirty(false);
    setPage(p);
    window.scrollTo(0, 0);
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
  const passed = data.filter((s) =>
    ["Approved", "Abstain"].includes(s.review.status),
  ).length;
  const percentage = data.length ? Math.round((passed / data.length) * 100) : 0;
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
        <div className="conn">
          <i />
          本地工作区 <small>V1.0</small>
        </div>
      </header>
      {page === 0 ? (
        <main>
          <div className="heading">
            <div>
              <div className="eyebrow">DATA LIBRARY</div>
              <h1>
                样本库 <span>{data.length}</span>
              </h1>
            </div>
            <div className="row">
              <button title="刷新" onClick={init}>
                <RefreshCw />
              </button>
              <button className="primary" onClick={() => show(true)}>
                <Plus />
                导入数据
              </button>
            </div>
          </div>
          <div className="summary">
            <div className="progress">
              <div className="row">
                <strong>审核进度</strong>
                <b>{percentage}%</b>
              </div>
              <div className="track">
                <div style={{ width: percentage + "%" }} />
              </div>
              <small>
                {passed} / {data.length} 已核验
              </small>
            </div>
            {[
              [
                "待审核",
                data.filter((s) => s.review.status === "Pending").length,
              ],
              [
                "含多源观测",
                data.filter((s) =>
                  s.available_modalities.some((m) =>
                    ["InSAR", "DEM", "IR", "SAR"].includes(m),
                  ),
                ).length,
              ],
              ["含地理坐标", data.filter((s) => s.crs).length],
              ["标记难例", data.filter((s) => s.review.hard).length],
            ].map(([title, count]) => (
              <div key={title}>
                <small>{title}</small>
                <h2>{count}</h2>
              </div>
            ))}
          </div>
          <div className="bar">
            <div className="tabs">
              {["", ...new Set(data.map((s) => s.source))].map((k) => (
                <button
                  className={k === source ? "on" : ""}
                  key={k}
                  onClick={() => choose(k)}
                >
                  {k || "全部来源"}{" "}
                  <span>
                    {k
                      ? data.filter((s) => s.source === k).length
                      : data.length}
                  </span>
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
              aria-label="审核状态"
              value={status}
              onChange={(e) => filter(e.target.value)}
            >
              <option value="">所有状态</option>
              {statuses.map((k) => (
                <option key={k} value={k}>
                  {labels[k]}
                </option>
              ))}
            </select>
            <select
              aria-label="模态"
              value={layer}
              onChange={(e) => setLayer(e.target.value)}
            >
              <option value="">全部图层</option>
              {[...new Set(data.flatMap((s) => s.available_modalities))].map(
                (k) => (
                  <option key={k}>{k}</option>
                ),
              )}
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
            </select>
            <small>显示 {items.length} 例</small>
          </div>
          <div className="gallery">
            {items.map((s) => (
              <button className="tile" key={s.id} onClick={() => go(1, s)}>
                <div className="photo">
                  <img src={url(s, "RGB")} loading="lazy" alt={s.key} />
                  {s.warnings.some((k) => k.includes("无对比度")) && (
                    <span className="blank">
                      <AlertCircle />
                      影像无对比度 · 待核验
                    </span>
                  )}
                  <span className={"status " + s.review.status}>
                    {labels[s.review.status]}
                  </span>
                  <div className="dims">
                    {s.width} × {s.height}
                  </div>
                  <div className="open">
                    <ArrowUpRight />
                  </div>
                </div>
                <div className="meta">
                  <div className="row">
                    <small>
                      {s.source} · {labels[s.split]}
                    </small>
                    {s.crs && <MapPin size={14} />}
                  </div>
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
            ))}
          </div>
          {!items.length && (
            <div className="empty">
              <Database size={34} />
              <h2>
                {data.length ? "没有符合条件的样本" : "导入第一组遥感影像"}
              </h2>
              <button
                onClick={() => {
                  if (!data.length) show(true);
                  else {
                    query("");
                    filter("");
                    choose("");
                    setQuality("");
                    setArea("");
                    setLayer("");
                  }
                }}
              >
                {data.length ? "清除筛选" : "打开导入向导"}
                <ArrowRight />
              </button>
            </div>
          )}
        </main>
      ) : page === 3 ? (
        <Knowledge notify={notify} />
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
                  disabled={index <= 0}
                  onClick={() => go(page, items[index - 1])}
                >
                  <ChevronLeft />
                </button>
                {index + 1} / {items.length}
                <button
                  title="下一例"
                  disabled={index >= items.length - 1}
                  onClick={() => go(page, items[index + 1])}
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
            <Desk
              key={sample.id}
              s={sample}
              page={page}
              setPage={go}
              config={config!}
              notify={notify}
              update={(s) =>
                setData((rows) => rows.map((r) => (r.id === s.id ? s : r)))
              }
              setDirty={setDirty}
            />
          </>
        )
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
            <label>
              数据格式
              <select
                name="source"
                value={adapter}
                onChange={(e) => setAdapter(e.target.value)}
              >
                {[
                  "demo",
                  "GDCLD",
                  "mm-dataset",
                  "GVLM",
                  "GeoTIFF",
                  "LabelMe",
                  "COCO",
                ].map((k) => (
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
                      (
                        {
                          GDCLD: "GDCLD_ROOT",
                          "mm-dataset": "MULTI_ROOT",
                          GVLM: "GVLM_ROOT",
                        } as Record<string, string>
                      )[adapter] || "IMPORT_ROOT"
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
