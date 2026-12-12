import { useEffect, useRef, useState, PointerEvent } from "react";
import {
  Hand,
  MousePointer2,
  PlusCircle,
  MinusCircle,
  BoxSelect,
  Pentagon,
  Undo2,
  ZoomIn,
  ZoomOut,
  Maximize,
  Save,
  Layers,
  Eye,
  EyeOff,
  ScanLine,
  ArrowRight,
  MapPin,
  BookPlus,
  Check,
  History,
  Upload,
  Download,
  SplitSquareHorizontal,
  X,
  Trash2,
} from "lucide-react";
import {
  api,
  Sample,
  Settings,
  Notify,
  Point,
  pathOf,
  url,
  labels,
  statuses,
  fraction,
  Review,
} from "./api";

type Props = {
  s: Sample;
  page: number;
  setPage: (p: number) => void;
  config: Settings;
  notify: Notify;
  update: (s: Sample) => void;
  setDirty: (d: boolean) => void;
};
type Tool = "pan" | "pos" | "neg" | "box" | "poly";
const tools = [
  ["pan", "平移", Hand],
  ["pos", "前景点", PlusCircle],
  ["neg", "背景点", MinusCircle],
  ["box", "框选", BoxSelect],
  ["poly", "多边形", Pentagon],
] as const;
const tasks = ["存在性与拒答", "滑坡形态", "条件分割", "空间问答", "综合研判"];
function image(src: string) {
  const im = new Image();
  im.src = src;
  return im.decode().then(() => im);
}
function surface(w: number, h: number) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  return c;
}
const ctx = (c: HTMLCanvasElement) =>
  c.getContext("2d", { willReadFrequently: true })!;
export function Desk({
  s,
  page,
  setPage,
  config,
  notify,
  update,
  setDirty,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null),
    promptBase = useRef<HTMLCanvasElement | null>(null);
  const [layer, setLayer] = useState("RGB"),
    [scale, setScale] = useState(0),
    [tool, setTool] = useState<Tool>("pan"),
    [opacity, fade] = useState(48),
    [swipe, setSwipe] = useState(false),
    [split, slide] = useState(50),
    [visible, show] = useState(true),
    [fit, setFit] = useState(1),
    [zoom, setZoom] = useState(1),
    [pan, move] = useState<Point>([0, 0]),
    [size, resize] = useState<Point>([1, 1]);
  const [base, baseImage] = useState<HTMLImageElement>(),
    [other, otherImage] = useState<HTMLImageElement>(),
    [matte, setMatte] = useState<HTMLCanvasElement>(),
    [undoStack, stack] = useState<HTMLCanvasElement[]>([]),
    [poly, setPoly] = useState<Point[]>([]),
    [clicks, prompt] = useState<number[][]>([]),
    [box, boxPrompt] = useState<number[]>(),
    [drag, setDrag] = useState<Point>(),
    [end, setEnd] = useState<Point>(),
    [operation, setOperation] = useState("union");
  const [busy, loading] = useState(""),
    [response, setResponse] = useState(""),
    [geo, locate] = useState<any>(),
    [review, write] = useState<Review>(s.review),
    [edited, mark] = useState(false),
    [provider, choose] = useState("local"),
    [events, history] = useState<any[]>([]),
    [samReady, prepare] = useState(false),
    [overlays, overlay] = useState(true),
    [som, popup] = useState(false);
  const ratio = fit * zoom,
    w = s.width,
    h = s.height,
    p = pathOf(s),
    changed = undoStack.length > 0;
  const begin: Point = [
    (size[0] - w * ratio) / 2 + pan[0],
    (size[1] - h * ratio) / 2 + pan[1],
  ];
  const normal = (c: HTMLCanvasElement) => c.toDataURL().split(",")[1];
  const change = (v: Partial<Review>) => {
    write({ ...review, ...v });
    mark(true);
  };
  async function run(title: string, f: () => Promise<void>) {
    if (busy) return;
    loading(title);
    try {
      await f();
    } catch (e) {
      notify(String(e), true);
    } finally {
      loading("");
    }
  }
  async function details() {
    locate(await api(p + "/gis"));
    history(await api(p + "/audit"));
  }
  useEffect(() => {
    details().catch((e) => notify(String(e), true));
  }, [s.revision]);
  useEffect(() => {
    setDirty(edited || changed || !!poly.length);
  }, [changed, edited, poly.length]);
  useEffect(() => {
    const observer = new ResizeObserver(([el]) => {
      const { width, height } = el.contentRect;
      resize([width, height]);
      setFit(Math.max(0.001, Math.min((width - 40) / w, (height - 40) / h)));
    });
    observer.observe(canvas.current!.parentElement!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    let active = true;
    image(url(s, "mask"))
      .then((im) => {
        if (!active) return;
        const off = surface(w, h);
        ctx(off).drawImage(im, 0, 0);
        setMatte(off);
        stack([]);
      })
      .catch(() => notify("掩码读取失败", true));
    return () => {
      active = false;
    };
  }, [s.revision]);
  useEffect(() => {
    let active = true;
    baseImage(undefined);
    otherImage(undefined);
    Promise.all([
      image(url(s, layer, scale)),
      image(
        url(
          s,
          layer === "RGB" && s.available_modalities.includes("Before")
            ? "Before"
            : "RGB",
        ),
      ),
    ])
      .then(([a, b]) => {
        if (active) {
          baseImage(a);
          otherImage(b);
        }
      })
      .catch(() => notify("该图层缺少有效显示条件", true));
    return () => {
      active = false;
    };
  }, [layer, scale]);
  const [tinted, tint] = useState<HTMLCanvasElement>();
  useEffect(() => {
    if (!matte) return;
    const off = surface(w, h),
      c = ctx(off),
      pixels = ctx(matte).getImageData(0, 0, w, h);
    for (let i = 0; i < pixels.data.length; i += 4) {
      pixels.data[i + 3] = pixels.data[i];
      pixels.data[i] = 255;
      pixels.data[i + 1] = 167;
      pixels.data[i + 2] = 42;
    }
    c.putImageData(pixels, 0, 0);
    tint(off);
  }, [matte]);
  useEffect(() => {
    const el = canvas.current!,
      c = ctx(el),
      dpr = window.devicePixelRatio || 1;
    el.width = size[0] * dpr;
    el.height = size[1] * dpr;
    c.scale(dpr, dpr);
    c.translate(...begin);
    c.scale(ratio, ratio);
    c.imageSmoothingEnabled = ratio < 2;
    if (base) c.drawImage(base, 0, 0, w, h);
    if (other && swipe) {
      c.save();
      c.beginPath();
      c.rect(0, 0, (w * split) / 100, h);
      c.clip();
      c.drawImage(other, 0, 0, w, h);
      c.restore();
    }
    if (tinted && visible) {
      c.globalAlpha = opacity / 100;
      c.drawImage(tinted, 0, 0);
      c.globalAlpha = 1;
    }
    c.lineWidth = 2 / ratio;
    if (swipe) {
      c.strokeStyle = "white";
      c.beginPath();
      c.moveTo((w * split) / 100, 0);
      c.lineTo((w * split) / 100, h);
      c.stroke();
    }
    function drawGeometry(geometry: any) {
      const pts = geometry.coordinates;
      if (geometry.type.startsWith("Multi")) {
        pts.forEach((p: any) =>
          drawGeometry({ type: geometry.type.slice(5), coordinates: p }),
        );
        return;
      }
      if (geometry.type === "Point") {
        c.beginPath();
        c.arc(pts[0], pts[1], 4 / ratio, 0, Math.PI * 2);
        c.stroke();
        return;
      }
      for (const line of geometry.type === "Polygon" ? pts : [pts]) {
        c.beginPath();
        for (const [x, y] of line) c.lineTo(x, y);
        c.stroke();
      }
    }
    if (overlays && geo) {
      c.save();
      c.beginPath();
      c.rect(0, 0, w, h);
      c.clip();
      for (const v of geo.vectors) {
        c.strokeStyle =
          (
            {
              road: "#ffd65b",
              building: "#f472b6",
              water: "#39bdff",
            } as Record<string, string>
          )[v.kind] || "#b9ef8c";
        drawGeometry(v.geometry);
      }
      c.restore();
    }
    c.strokeStyle = "#6ef3d6";
    if ((drag && end && tool === "box") || box) {
      const [x, y, u, v] =
        drag && end && tool === "box" ? [...drag, ...end] : box!;
      c.strokeRect(x, y, u - x, v - y);
    }
    if (poly.length) {
      c.beginPath();
      poly.forEach((pt) => c.lineTo(...pt));
      c.stroke();
    }
    for (const [x, y, flag] of [...clicks, ...poly]) {
      c.fillStyle = flag === 0 ? "#ff5663" : "#2bdabc";
      c.strokeStyle = "#fff";
      c.beginPath();
      c.arc(x, y, 5 / ratio, 0, Math.PI * 2);
      c.fill();
      c.stroke();
    }
  }, [
    size,
    pan,
    zoom,
    fit,
    base,
    other,
    tinted,
    opacity,
    visible,
    split,
    swipe,
    geo,
    clicks,
    poly,
    drag,
    end,
    box,
    overlays,
  ]);
  const reset = () => {
    promptBase.current = null;
    prompt([]);
    boxPrompt(undefined);
    setPoly([]);
  };
  function replace(next: HTMLCanvasElement) {
    if (matte) {
      stack((prev) => [...prev.slice(-14), matte]);
      setMatte(next);
      show(true);
    }
  }
  function undo() {
    if (poly.length) {
      setPoly(poly.slice(0, -1));
      return;
    }
    if (changed) {
      setMatte(undoStack[undoStack.length - 1]);
      stack(undoStack.slice(0, -1));
      reset();
    }
  }
  function combine(layer: CanvasImageSource, original = matte) {
    if (!original) return;
    const next = surface(w, h),
      c = ctx(next);
    c.drawImage(original, 0, 0);
    c.globalCompositeOperation =
      operation === "subtract"
        ? "difference"
        : operation === "union"
          ? "lighten"
          : "copy";
    if (operation === "subtract") {
      const overlay = surface(w, h);
      ctx(overlay).drawImage(layer, 0, 0);
      const cut = ctx(overlay).getImageData(0, 0, w, h),
        raw = c.getImageData(0, 0, w, h);
      for (let i = 0; i < cut.data.length; i += 4) {
        if (cut.data[i] > 127)
          raw.data[i] = raw.data[i + 1] = raw.data[i + 2] = 0;
      }
      c.putImageData(raw, 0, 0);
    } else c.drawImage(layer, 0, 0);
    replace(next);
  }
  function finish() {
    if (poly.length < 3) return;
    const off = surface(w, h),
      c = ctx(off);
    c.fillStyle = "black";
    c.fillRect(0, 0, w, h);
    c.fillStyle = "white";
    c.beginPath();
    for (const pt of poly) c.lineTo(...pt);
    c.closePath();
    c.fill();
    combine(off);
    setPoly([]);
  }
  const point = (e: PointerEvent<HTMLCanvasElement>): Point => [
    Math.max(0, Math.min(w - 1, (e.nativeEvent.offsetX - begin[0]) / ratio)),
    Math.max(0, Math.min(h - 1, (e.nativeEvent.offsetY - begin[1]) / ratio)),
  ];
  function predict(points: number[][], region?: number[]) {
    run("SAM-2 正在处理", async () => {
      const result = await api("/sam2/predict", "POST", {
        id: s.id,
        points,
        box: region,
      });
      const output = await image("data:image/png;base64," + result.mask);
      if (!promptBase.current && matte) promptBase.current = matte;
      combine(output, promptBase.current || matte);
      prepare(true);
      setResponse(
        result.device.toUpperCase() +
          " · " +
          result.predict_ms +
          " ms · " +
          (result.cache === "new" ? "首次计算" : "命中缓存"),
      );
    });
  }
  function down(e: PointerEvent<HTMLCanvasElement>) {
    if (busy || !matte) return;
    const pt = point(e);
    e.currentTarget.setPointerCapture(e.pointerId);
    if (tool === "pan" || tool === "box") {
      setDrag(pt);
      setEnd(pt);
      return;
    }
    if (tool === "poly") {
      setPoly([...poly, pt]);
      return;
    }
    const next = [...clicks, [...pt, tool === "pos" ? 1 : 0]];
    prompt(next);
    predict(next, box);
  }
  function up(e: PointerEvent<HTMLCanvasElement>) {
    if (drag && tool === "box") {
      const pt = point(e),
        region = [
          Math.min(pt[0], drag[0]),
          Math.min(pt[1], drag[1]),
          Math.max(pt[0], drag[0]),
          Math.max(pt[1], drag[1]),
        ];
      if (region[2] - region[0] > 1 && region[3] - region[1] > 1) {
        boxPrompt(region);
        predict(clicks, region);
      }
    }
    setDrag(undefined);
    setEnd(undefined);
  }
  function saveMask() {
    if (
      edited &&
      !confirm("保存掩码会清空未保存的草稿并重新计算事实，是否继续？")
    )
      return;
    run("保存掩码", async () => {
      const edited = await api(p + "/mask", "PUT", {
        png_base64: normal(matte!),
        revision: s.revision,
        editor: review.reviewer,
      });
      update(edited);
      write(edited.review);
      mark(false);
      reset();
      notify("已另存第 " + edited.revision + " 版，请重新核验事实");
    });
  }
  function saveReview(status = review.status) {
    if (changed || poly.length) {
      notify("请先保存掩码", true);
      return;
    }
    run("保存审核记录", async () => {
      const current = await api(p + "/review", "PUT", {
        revision: s.revision,
        review: { ...review, status },
      });
      write(current.review);
      mark(false);
      update(current);
      notify("已保存审核记录");
      history(await api(p + "/audit"));
    });
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        ["INPUT", "TEXTAREA", "SELECT"].includes(
          (e.target as HTMLElement).tagName,
        ) ||
        busy
      )
        return;
      if (e.key === "Escape") {
        reset();
        popup(false);
      }
      if (e.key === "Enter" && poly.length) finish();
      if ((e.ctrlKey || e.metaKey) && e.key === "z") {
        e.preventDefault();
        undo();
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "s") {
        e.preventDefault();
        if (changed) saveMask();
        else saveReview();
      }
      if (/^[1-5]$/.test(e.key))
        change({ status: statuses[Number(e.key) - 1] });
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const current = geo?.facts,
    relation = current?.geo,
    ins = s.layers.InSAR;
  function zoomBy(value: number) {
    setZoom(Math.min(20, Math.max(0.25, zoom * value)));
  }
  async function reload() {
    await details();
    const latest = (await api<Sample[]>("/samples")).find(
      (k) => k.id === s.id,
    )!;
    update(latest);
    if (!edited) write(latest.review);
  }
  return (
    <div className="desk">
      <div className="viewport">
        <div className="viewbar">
          {[
            ...s.available_modalities,
            ...(s.layers.DEM?.is_quantitative ? ["slope", "relative"] : []),
          ].map((m) => (
            <button
              className={layer === m ? "on" : ""}
              key={m}
              onClick={() => {
                setLayer(m);
                setScale(0);
              }}
            >
              {labels[m]}
              {m === "RGB" && s.layers.Before ? " · 灾后" : ""}
            </button>
          ))}
          {s.available_modalities.length > 1 && (
            <button
              className={"right " + (swipe ? "on" : "")}
              onClick={() => {
                if (layer === "RGB" && !s.layers.Before)
                  setLayer(s.available_modalities[1]);
                setSwipe(!swipe);
              }}
            >
              <SplitSquareHorizontal />
              卷帘
            </button>
          )}
          <button onClick={() => show(!visible)} title="显示或隐藏掩码">
            {visible ? <Eye /> : <EyeOff />}
          </button>
          <input
            title="掩码透明度"
            type="range"
            value={opacity}
            onChange={(e) => fade(+e.target.value)}
          />
        </div>
        <div className="screen">
          <canvas
            ref={canvas}
            aria-label="标注画布"
            style={{ cursor: tool === "pan" ? "grab" : "crosshair" }}
            onPointerDown={down}
            onPointerMove={(e) => {
              if (drag) {
                if (tool === "pan")
                  move(([x, y]) => [x + e.movementX, y + e.movementY]);
                else setEnd(point(e));
              }
            }}
            onPointerUp={up}
            onPointerCancel={() => setDrag(undefined)}
            onWheel={(e) => zoomBy(e.deltaY > 0 ? 0.88 : 1.14)}
          />
          <div className="toolbox">
            {tools.map(([key, title, Icon]) => (
              <button
                key={key}
                className={tool === key ? "on" : ""}
                title={title}
                disabled={!!busy}
                onClick={() => {
                  if (key === "poly" || tool === "poly") reset();
                  setTool(key);
                }}
              >
                <Icon />
              </button>
            ))}
            <hr />
            <button
              title="撤销"
              disabled={!!busy || (!changed && !poly.length)}
              onClick={undo}
            >
              <Undo2 />
            </button>
            <button title="清空提示" onClick={reset}>
              <X />
            </button>
          </div>
          <div className="zoombar">
            <button title="缩小" onClick={() => zoomBy(0.8)}>
              <ZoomOut />
            </button>
            {Math.round(zoom * 100)}%
            <button title="放大" onClick={() => zoomBy(1.25)}>
              <ZoomIn />
            </button>
            <button
              title="复位"
              onClick={() => {
                setZoom(1);
                move([0, 0]);
              }}
            >
              <Maximize />
            </button>
          </div>
          {swipe && (
            <div className="swipe">
              {layer === "RGB" ? "灾前" : "光学"}
              <input
                aria-label="卷帘位置"
                type="range"
                value={split}
                onChange={(e) => slide(+e.target.value)}
              />
              {labels[layer]}
            </div>
          )}
          {layer === "InSAR" && ins.is_quantitative && (
            <div className="legend">
              <select
                aria-label="形变量程"
                value={scale}
                onChange={(e) => setScale(+e.target.value)}
              >
                <option value="0">P98 对称</option>
                {["mm/yr", "m/yr"].includes(ins.unit) &&
                  [30, 50, 100].map((k) => (
                    <option key={k} value={k}>
                      ±{k} mm/yr
                    </option>
                  ))}
              </select>
              <div className="ramp" />
              <span>
                ±{scale || Number(ins.p98).toPrecision(3)}{" "}
                {scale ? "mm/yr" : ins.unit || "原值"}
              </span>
            </div>
          )}
          {busy && <div className="loading">{busy}…</div>}
        </div>
        <div className="foot">
          <span>
            <i /> 滑坡标注 · {fraction(s)}
          </span>
          <span>
            {w} × {h} px
          </span>
          <span>{s.crs || "无坐标"}</span>
          <span>
            版本 {s.revision}
            {changed ? " · 未保存" : ""}
          </span>
        </div>
      </div>
      <aside>
        <div className="sidehead">
          <h2>{page === 1 ? "标注与精修" : "空间与研判"}</h2>
          <button onClick={() => setPage(page === 1 ? 2 : 1)}>
            {page === 1 ? "研判" : "精修"}
            <ArrowRight />
          </button>
        </div>
        {s.warnings.length > 0 && (
          <div className="note">{s.warnings.join(" · ")}</div>
        )}
        {page === 1 ? (
          <section>
            <h3>
              <ScanLine />
              交互标注
            </h3>
            <div className="options">
              {tools.map(([key, title, Icon]) => (
                <button
                  key={key}
                  className={tool === key ? "on" : ""}
                  disabled={!!busy}
                  onClick={() => {
                    if (key === "poly" || tool === "poly") reset();
                    setTool(key);
                  }}
                >
                  <Icon />
                  {title}
                </button>
              ))}
            </div>
            <p>
              {tool === "poly"
                ? "单击增加顶点，回车闭合，Ctrl + Z 撤销。"
                : tool === "pan"
                  ? "拖动画面，滚轮缩放。选择点或框开始精修。"
                  : "点击添加前景或背景点，也可拖出矩形。"}
            </p>
            <label>
              修改方式
              <select
                value={operation}
                onChange={(e) => {
                  reset();
                  setOperation(e.target.value);
                }}
              >
                <option value="union">补充标注</option>
                <option value="subtract">擦除区域</option>
                <option value="replace">替换整张掩码</option>
              </select>
            </label>
            {tool === "poly" ? (
              <button
                className="wide"
                onClick={finish}
                disabled={poly.length < 3}
              >
                闭合多边形 · {poly.length} 点
              </button>
            ) : (
              <button
                className="wide"
                disabled={!!busy || !config.sam}
                onClick={() =>
                  run("加载模型", async () => {
                    const result = await api("/sam2/encode", "POST", {
                      id: s.id,
                    });
                    prepare(true);
                    setResponse(
                      result.device + " · " + result.encode_ms + " ms",
                    );
                  })
                }
              >
                {config.sam
                  ? samReady
                    ? "SAM-2 已就绪"
                    : "预加载 SAM-2"
                  : "未配置权重，可手绘"}
              </button>
            )}
            {response && <p>{response}</p>}
            <div className="row">
              <button onClick={undo} disabled={!changed && !poly.length}>
                <Undo2 />
                撤销
              </button>
              <button
                className="primary"
                onClick={saveMask}
                disabled={!changed || !!busy || !!poly.length}
              >
                <Save />
                保存掩码
              </button>
            </div>
            <button
              className="subtle"
              disabled={!matte || !!busy}
              onClick={() => {
                if (confirm("清空当前标注？可撤销，保存后产生新版本。")) {
                  reset();
                  replace(surface(w, h));
                }
              }}
            >
              <Trash2 />
              清空本版标注
            </button>
          </section>
        ) : (
          <>
            <section>
              <h3>
                <MapPin />
                周边承灾体
              </h3>
              <div className="row">
                <button
                  disabled={!s.crs || !!busy}
                  onClick={() =>
                    run("正在请求地图", async () => {
                      const r = await api(p + "/osm", "POST");
                      notify(
                        r.message || "地图要素 " + r.count + " 个",
                        r.status === "offline",
                      );
                      await reload();
                    })
                  }
                >
                  <Download />
                  获取 OSM
                </button>
                <label className="button">
                  <Upload />
                  本地矢量
                  <input
                    type="file"
                    hidden
                    accept=".geojson,.json,.zip"
                    disabled={!s.crs || !!busy}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const body = new FormData();
                      body.append("file", file);
                      run("导入矢量", async () => {
                        await api(p + "/vectors", "POST", body);
                        await reload();
                        notify("已按本地文件更新统计");
                      });
                      e.target.value = "";
                    }}
                  />
                </label>
              </div>
              <p>
                {!s.crs
                  ? "缺少地理坐标，跳过地图分析"
                  : relation?.status === "ready"
                    ? relation.count + " 个要素 · " + relation.source
                    : relation?.status === "empty"
                      ? "查询结果为空，无法推定不存在"
                      : "尚未获取地图数据"}
              </p>
              {relation?.source === "local" && (
                <button
                  onClick={() =>
                    run("恢复地图", async () => {
                      await api(p + "/vectors", "DELETE");
                      await reload();
                    })
                  }
                >
                  恢复 OSM 图层
                </button>
              )}
              {relation?.status === "ready" && (
                <button onClick={() => overlay(!overlays)}>
                  <Layers />
                  {overlays ? "隐藏" : "显示"}矢量
                </button>
              )}
              {Object.entries<any>(relation?.relationships || {}).map(
                ([key, r]) => (
                  <div key={key} className="stat">
                    {labels[key]} · 最近 {r.distance_m.toFixed(1)} m <br />
                    50 / 100 / 500 m 内　{Object.values(r.within_m).join(" / ")}
                  </div>
                ),
              )}
              {current && (
                <details>
                  <summary>查看观测事实 · {current.mask_pixels} 像素</summary>
                  <pre>{JSON.stringify(current, null, 2)}</pre>
                </details>
              )}
            </section>
            <section>
              <h3>
                <MousePointer2 />
                辅助研判
              </h3>
              <button className="wide" onClick={() => popup(true)}>
                查看编号提示图
              </button>
              <select
                aria-label="草稿来源"
                value={provider}
                onChange={(e) => choose(e.target.value)}
              >
                {Object.entries({
                  local: "本地事实模板",
                  gemini: "Gemini",
                  openai: "OpenAI 兼容",
                  xiaomi: "Xiaomi-Lens-0",
                }).map(([k, v]) => (
                  <option key={k} disabled={!config.providers[k]} value={k}>
                    {v}
                    {!config.providers[k] ? " · 未配置" : ""}
                  </option>
                ))}
              </select>
              <button
                className="accent wide"
                disabled={!!busy || changed}
                onClick={() => {
                  if (
                    Object.keys(review.answers).length &&
                    !confirm("覆盖当前表单的文字？")
                  )
                    return;
                  if (
                    provider !== "local" &&
                    !confirm("将编号提示图与事实发送到所选模型服务？")
                  )
                    return;
                  run("生成草稿", async () => {
                    const r = await api(
                      p + "/draft?provider=" + provider,
                      "POST",
                    );
                    change({ answers: r.answers, status: "Edit" });
                    notify(r.notice || "已生成待审核草稿");
                  });
                }}
              >
                生成 T1–T5 草稿
              </button>
              {tasks.map((title, i) => {
                const k = "T" + (i + 1);
                return (
                  <label key={k}>
                    {k} · {title}
                    <textarea
                      rows={i === 4 ? 6 : 3}
                      value={review.answers[k] || ""}
                      onChange={(e) =>
                        change({
                          answers: { ...review.answers, [k]: e.target.value },
                        })
                      }
                    />
                  </label>
                );
              })}
            </section>
          </>
        )}
        <section>
          <h3>
            <Check />
            人工审核
          </h3>
          <label>
            场景
            <select
              value={review.scene}
              onChange={(e) => change({ scene: e.target.value })}
            >
              {[
                "regular",
                "hidden_conflict",
                "negative_confusion",
                "evidence_insufficient",
              ].map((k) => (
                <option key={k} value={k}>
                  {labels[k]}
                </option>
              ))}
            </select>
          </label>
          <label>
            审核状态 · 数字键 1–5
            <select
              aria-label="审核选择"
              value={review.status}
              onChange={(e) => change({ status: e.target.value })}
            >
              {statuses.map((k, i) => (
                <option key={k} value={k}>
                  {i + 1} · {labels[k]}
                </option>
              ))}
            </select>
          </label>
          {review.status === "Abstain" && (
            <select
              aria-label="拒答原因"
              value={review.abstention_type || ""}
              onChange={(e) =>
                change({ abstention_type: e.target.value || null })
              }
            >
              <option value="">选择拒答原因</option>
              <option value="quality_occlusion">质量 / 遮挡</option>
              <option value="modality_overreach">缺少观测</option>
            </select>
          )}
          <label className="inline">
            <input
              type="checkbox"
              checked={review.hard}
              onChange={(e) => change({ hard: e.target.checked })}
            />
            标为难例
          </label>
          <input
            aria-label="审核人"
            placeholder="审核人"
            value={review.reviewer}
            onChange={(e) => change({ reviewer: e.target.value })}
          />
          <textarea
            aria-label="审核备注"
            placeholder="审核备注或证据位置"
            value={review.notes}
            onChange={(e) => change({ notes: e.target.value })}
          />
          <button
            className="wide primary"
            disabled={!!busy || changed}
            onClick={() => saveReview()}
          >
            <Save />
            保存审核
          </button>
          {page === 2 && (
            <button
              className="wide"
              disabled={edited || changed || !!busy}
              onClick={() =>
                run("检查入库条件", async () => {
                  await api("/knowledge/cases/C-" + s.id, "PUT", {
                    sample_id: s.id,
                    required_modalities: s.available_modalities,
                    case_type: review.abstention_type || review.scene,
                    summary_text: review.answers.T5 || review.notes,
                  });
                  notify("已收录案例");
                })
              }
            >
              <BookPlus />
              收录为知识案例
            </button>
          )}
          <details>
            <summary>
              <History size={15} /> 操作记录 · {events.length}
            </summary>
            <pre>{JSON.stringify(events, null, 2)}</pre>
          </details>
        </section>
      </aside>
      {som && (
        <div className="backdrop" onClick={() => popup(false)}>
          <img
            className="som"
            alt="编号提示图"
            src={"/api" + p + "/som?v=" + s.revision}
          />
        </div>
      )}
    </div>
  );
}
