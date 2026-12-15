import { useEffect, useRef, useState, PointerEvent } from "react";
import {
  Hand,
  PlusCircle,
  MinusCircle,
  BoxSelect,
  Pentagon,
  ZoomIn,
  ZoomOut,
  Maximize,
  Eye,
  EyeOff,
  SplitSquareHorizontal,
  MousePointer2,
  X,
  ScanLine,
} from "lucide-react";
import {
  api,
  Point,
  Shape,
  Sample,
  Settings,
  EditAction,
  Candidate,
  Notify,
  labels,
  url,
  fraction,
} from "./api";
import type { Runner } from "./Desk";

const tools = [
  ["pan", "平移", Hand],
  ["vertex", "选择与顶点", MousePointer2],
  ["pos", "前景点", PlusCircle],
  ["neg", "背景点", MinusCircle],
  ["box", "框选", BoxSelect],
  ["poly", "多边形", Pentagon],
] as const;
type Tool = (typeof tools)[number][0];
type Props = {
  s: Sample;
  config: Settings;
  busy: string;
  run: Runner;
  simulate: boolean;
  geo: any;
  selected?: number;
  pick: (v?: number) => void;
  hidden: number[];
  original: boolean;
  differences: import("./RefinementPanel").Suggestion[];
  candidate?: Candidate;
  minimum: number;
  candidateMask?: string;
  checked: Set<number>;
  onlyChecked: boolean;
  preview: (v?: Candidate) => void;
  edit: (a: EditAction) => void;
  notify: Notify;
  setDraft: (v: boolean) => void;
  provider: string;
};
type Vertex = { part: number; ring: number; index: number; shape: Shape };
const color = (name: string) =>
  getComputedStyle(document.documentElement)
    .getPropertyValue("--" + name)
    .trim();
function useImage(src: string, notify: Notify, binary = false) {
  const [image, set] = useState<CanvasImageSource>();
  useEffect(() => {
    let active = true;
    set(undefined);
    if (!src) return;
    const im = new Image();
    im.src = src;
    im.decode()
      .then(() => {
        if (!active) return;
        if (!binary) {
          set(im);
          return;
        }
        const c = document.createElement("canvas");
        c.width = im.width;
        c.height = im.height;
        const ctx = c.getContext("2d")!;
        ctx.drawImage(im, 0, 0);
        const pixels = ctx.getImageData(0, 0, c.width, c.height);
        const data = pixels.data,
          copy = new Uint8ClampedArray(data);
        const original = !src.startsWith("data:");
        for (let i = 0; i < data.length; i += 4) {
          const edge =
            copy[i] &&
            (!copy[i - 4] ||
              !copy[i + 4] ||
              !copy[i - c.width * 4] ||
              !copy[i + c.width * 4]);
          data[i + 3] = edge ? 255 : original ? 0 : copy[i] * 0.38;
          data[i] = 255;
          data[i + 1] = original ? 255 : 48;
          data[i + 2] = original ? 255 : 147;
        }
        ctx.putImageData(pixels, 0, 0);
        set(c);
      })
      .catch(() => {
        if (active) notify("图层暂不可用", true);
      });
    return () => {
      active = false;
    };
  }, [src]);
  return image;
}
function polygon(shape: Shape) {
  const p = new Path2D();
  for (const part of shape)
    for (const ring of part) {
      ring.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
      p.closePath();
    }
  return p;
}
function drawVector(c: CanvasRenderingContext2D, g: any, ratio: number) {
  const pts = g.coordinates;
  if (g.type.startsWith("Multi")) {
    pts.forEach((p: any) =>
      drawVector(c, { type: g.type.slice(5), coordinates: p }, ratio),
    );
    return;
  }
  if (g.type === "Point") {
    c.beginPath();
    c.arc(pts[0], pts[1], 4 / ratio, 0, Math.PI * 2);
    c.stroke();
    return;
  }
  for (const line of g.type === "Polygon" ? pts : [pts]) {
    c.beginPath();
    for (const [x, y] of line) c.lineTo(x, y);
    c.stroke();
  }
}
export function MultiSourceCanvas({
  s,
  busy,
  run,
  simulate,
  geo,
  selected,
  pick,
  hidden,
  original,
  differences,
  candidate,
  minimum,
  candidateMask,
  checked,
  onlyChecked,
  preview,
  edit,
  notify,
  setDraft,
  config,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [layer, setLayer] = useState("RGB"),
    [scale, setScale] = useState(0),
    [tool, setTool] = useState<Tool>("pan");
  const [opacity, fade] = useState(30),
    [swipe, setSwipe] = useState(false),
    [split, slide] = useState(50),
    [visible, show] = useState(true),
    [overlays, overlay] = useState(true);
  const [zoom, setZoom] = useState(1),
    [pan, move] = useState<Point>([0, 0]),
    [size, resize] = useState<Point>([1, 1]);
  const [poly, setPoly] = useState<Point[]>([]),
    [clicks, prompt] = useState<number[][]>([]),
    [box, boxPrompt] = useState<number[]>();
  const [drag, setDrag] = useState<Point>(),
    [end, setEnd] = useState<Point>(),
    [vertex, setVertex] = useState<Vertex>();
  const w = s.width,
    h = s.height,
    ins = s.layers.InSAR,
    ratio =
      Math.max(0.001, Math.min((size[0] - 36) / w, (size[1] - 36) / h)) * zoom;
  const begin: Point = [
    (size[0] - w * ratio) / 2 + pan[0],
    (size[1] - h * ratio) / 2 + pan[1],
  ];
  const base = useImage(url(s, layer, scale), notify);
  const other = useImage(
    swipe ? url(s, layer === "RGB" && s.layers.Before ? "Before" : "RGB") : "",
    notify,
  );
  const raw = useImage(original ? url(s, "original") : "", notify, true);
  const proposal = useImage(
    candidateMask ? "data:image/png;base64," + candidateMask : "",
    notify,
    true,
  );
  useEffect(() => {
    const observer = new ResizeObserver(([el]) =>
      resize([el.contentRect.width, el.contentRect.height]),
    );
    observer.observe(canvas.current!.parentElement!);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    setDraft(!!poly.length || !!vertex || (tool === "box" && !!drag));
    return () => setDraft(false);
  }, [poly.length, !!vertex, tool, !!drag]);
  const checking = checked.size > 0;
  useEffect(() => {
    if (checking) {
      setTool("pan");
      show(true);
    } else if (selected !== undefined) setTool("vertex");
  }, [selected, checking]);
  useEffect(() => {
    if (!candidate) {
      prompt([]);
      boxPrompt(undefined);
    }
  }, [candidate]);
  useEffect(() => {
    const el = canvas.current!,
      c = el.getContext("2d")!,
      dpr = window.devicePixelRatio || 1;
    el.width = size[0] * dpr;
    el.height = size[1] * dpr;
    c.scale(dpr, dpr);
    c.translate(...begin);
    c.scale(ratio, ratio);
    c.imageSmoothingEnabled = ratio < 2;
    c.lineWidth = 2 / ratio;
    if (base) c.drawImage(base, 0, 0, w, h);
    if (other && swipe) {
      c.save();
      c.beginPath();
      c.rect(0, 0, (w * split) / 100, h);
      c.clip();
      c.drawImage(other, 0, 0, w, h);
      c.restore();
    }
    c.save();
    c.beginPath();
    c.rect(0, 0, w, h);
    c.clip();
    if (overlays && geo)
      for (const v of geo.vectors) {
        c.strokeStyle = color(
          ["road", "building", "water"].includes(v.kind) ? v.kind : "facility",
        );
        drawVector(c, v.geometry, ratio);
      }
    if (visible)
      for (const obj of s.working_instances) {
        const marked = checked.has(obj.instance_id);
        if (
          !marked &&
          ((checking && onlyChecked) || hidden.includes(obj.instance_id))
        )
          continue;
        const active = selected === obj.instance_id;
        const outline = active && vertex ? vertex.shape : obj.polygon;
        const path = polygon(outline);
        c.fillStyle = c.strokeStyle = marked
          ? color("water")
          : active
            ? color("selected")
            : config.hazards[obj.label]?.color || color("landslide");
        c.globalAlpha = marked ? 0.6 : opacity / 100;
        c.fill(path, "evenodd");
        c.globalAlpha = 1;
        c.stroke(path);
        if (active && tool === "vertex" && !checking) {
          for (const part of outline)
            for (const ring of part)
              for (const [x, y] of ring)
                c.fillRect(x - 2 / ratio, y - 2 / ratio, 4 / ratio, 4 / ratio);
        }
        const proposal = differences.find(
          (row) => row.instance_id === obj.instance_id,
        )?.proposal;
        if (proposal && !vertex && !checking && !candidate) {
          const proposed = polygon(proposal.polygon);
          c.save();
          const changes = new Path2D(path);
          changes.addPath(proposed);
          c.clip(changes, "evenodd");
          c.globalAlpha = 0.87;
          c.fillStyle = color("selected");
          c.fill(proposed, "evenodd");
          c.fillStyle = color("debris_flow");
          c.fill(path, "evenodd");
          c.restore();
        }
        const [ax, ay] = s.label_points[obj.instance_id];
        if (
          marked &&
          !active &&
          checked.size > 10 &&
          obj.area_px * ratio ** 2 < 120
        ) {
          c.save();
          c.beginPath();
          c.arc(ax, ay, 5 / ratio, 0, Math.PI * 2);
          c.strokeStyle = "white";
          c.lineWidth = 1.5 / ratio;
          c.stroke();
          c.restore();
          continue;
        }
        const text = s.instance_labels[obj.instance_id];
        c.save();
        c.font = "bold " + 13 / ratio + "px sans-serif";
        c.lineWidth = 3 / ratio;
        c.strokeStyle = color("nav");
        c.textAlign = "center";
        c.textBaseline = "middle";
        const pad = c.measureText(text).width / 2 + 2 / ratio;
        const x = Math.min(w - pad, Math.max(pad, ax));
        const y = Math.min(h - 9 / ratio, Math.max(9 / ratio, ay));
        c.strokeText(text, x, y);
        c.fillStyle = "white";
        c.fillText(text, x, y);
        c.restore();
      }
    if (raw) c.drawImage(raw, 0, 0);
    if (proposal) c.drawImage(proposal, 0, 0);
    c.strokeStyle = color("debris_flow");
    if (candidate?.polygon) c.stroke(polygon(candidate.polygon));
    c.strokeStyle = color("selected");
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
      c.fillStyle = color(flag === 0 ? "debris_flow" : "selected");
      c.strokeStyle = "white";
      c.beginPath();
      c.arc(x, y, 4 / ratio, 0, Math.PI * 2);
      c.fill();
      c.stroke();
    }
    if (swipe) {
      c.strokeStyle = "white";
      c.beginPath();
      c.moveTo((w * split) / 100, 0);
      c.lineTo((w * split) / 100, h);
      c.stroke();
    }
    c.restore();
  }, [
    size,
    pan,
    zoom,
    base,
    other,
    raw,
    proposal,
    visible,
    opacity,
    swipe,
    split,
    hidden,
    checked,
    onlyChecked,
    selected,
    geo,
    overlays,
    poly,
    clicks,
    box,
    drag,
    end,
    vertex,
    tool,
    s,
    differences,
    candidate,
  ]);
  function reset() {
    prompt([]);
    boxPrompt(undefined);
    setPoly([]);
    setVertex(undefined);
    if (!s.candidate || candidate?.polygon) preview(undefined);
  }
  function finish() {
    if (poly.length >= 3) {
      preview({ polygon: [[[...poly, poly[0]]]] });
      setPoly([]);
    }
  }
  function predict(points: number[][], region?: number[]) {
    if (!minimum) {
      notify("请先填写有效的最小面积", true);
      return;
    }
    run("生成分割候选", async () => {
      const result = await api("/sam2/predict?simulate=" + simulate, "POST", {
        id: s.id,
        version: s.version,
        revision: s.revision,
        fragment_min_area_px: minimum,
        points,
        box: region,
      });
      if (!result.cleanup) throw new Error("请重启工作台服务以启用候选过滤");
      // 预测失败时保留上一次候选和它对应的提示，不把新点误标为已保护。
      prompt(points);
      boxPrompt(region);
      preview({
        candidate: result.candidate,
        mask: result.mask,
        cleanup: result.cleanup,
      });
      notify(
        simulate ? "模拟候选已就绪" : "SAM-2 · " + result.predict_ms + " ms",
      );
    });
  }
  function point(e: PointerEvent<HTMLCanvasElement>): Point {
    return [
      Math.max(
        0,
        Math.min(w - 0.001, (e.nativeEvent.offsetX - begin[0]) / ratio),
      ),
      Math.max(
        0,
        Math.min(h - 0.001, (e.nativeEvent.offsetY - begin[1]) / ratio),
      ),
    ];
  }
  function down(e: PointerEvent<HTMLCanvasElement>) {
    if (busy || (checking && tool !== "pan")) return;
    if (s.candidate && ["pos", "neg", "box"].includes(tool)) {
      notify("请先采用或取消已有候选，再重新点框", true);
      return;
    }
    const [x, y] = point(e);
    e.currentTarget.setPointerCapture(e.pointerId);
    if (tool === "vertex") {
      const obj = s.working_instances.find((o) => o.instance_id === selected);
      let closest = 9 / ratio,
        target: Vertex | undefined;
      if (obj && !hidden.includes(obj.instance_id))
        obj.polygon.forEach((part, i) =>
          part.forEach((ring, j) =>
            ring.slice(0, -1).forEach(([a, b], k) => {
              const distance = Math.hypot(x - a, y - b);
              if (distance < closest) {
                closest = distance;
                target = { part: i, ring: j, index: k, shape: obj.polygon };
              }
            }),
          ),
        );
      if (target) setVertex(target);
      else {
        const c = canvas.current!.getContext("2d")!;
        c.save();
        c.resetTransform();
        pick(
          s.working_instances.find(
            (o) =>
              !hidden.includes(o.instance_id) &&
              c.isPointInPath(polygon(o.polygon), x, y, "evenodd"),
          )?.instance_id,
        );
        c.restore();
      }
    } else if (tool === "pan" || tool === "box") {
      setDrag([x, y]);
      setEnd([x, y]);
    } else if (tool === "poly") setPoly([...poly, [x, y]]);
    else {
      const next = [...clicks, [x, y, tool === "pos" ? 1 : 0]];
      predict(next, box);
    }
  }
  function motion(e: PointerEvent<HTMLCanvasElement>) {
    if (vertex) {
      const shape = structuredClone(vertex.shape);
      const ring = shape[vertex.part][vertex.ring];
      ring[vertex.index] = point(e);
      if (vertex.index === 0) ring[ring.length - 1] = ring[0];
      setVertex({ ...vertex, shape });
    }
    if (drag) {
      if (tool === "pan") move(([x, y]) => [x + e.movementX, y + e.movementY]);
      else setEnd(point(e));
    }
  }
  function up(e: PointerEvent<HTMLCanvasElement>) {
    if (vertex) {
      if (
        vertex.shape !==
        s.working_instances.find((o) => o.instance_id === selected)?.polygon
      )
        edit({
          action: "update",
          instance_id: selected,
          polygon: vertex.shape,
        });
      setVertex(undefined);
    }
    if (drag && tool === "box") {
      const [x, y] = point(e),
        region = [
          Math.min(x, drag[0]),
          Math.min(y, drag[1]),
          Math.max(x, drag[0]),
          Math.max(y, drag[1]),
        ];
      if (region[2] - region[0] > 1 && region[3] - region[1] > 1) {
        predict(clicks, region);
      }
    }
    setDrag(undefined);
    setEnd(undefined);
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        busy ||
        checking ||
        ["INPUT", "TEXTAREA", "SELECT"].includes(
          (e.target as HTMLElement).tagName,
        )
      )
        return;
      if (e.key === "Escape") reset();
      if (e.key === "Enter") finish();
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (poly.length) setPoly(poly.slice(0, -1));
        else if (e.shiftKey ? s.redo.length : s.undo.length)
          edit({ action: e.shiftKey ? "redo" : "undo" });
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const zoomBy = (k: number) => setZoom(Math.min(24, Math.max(0.25, k * zoom)));
  return (
    <div className="viewport">
      <div className="viewbar">
        {[
          ...s.available_modalities,
          ...(s.layers.DEM?.is_quantitative
            ? ["relative", ...(s.crs ? ["slope"] : [])]
            : []),
        ].map((m) => (
          <button
            key={m}
            className={layer === m ? "on" : ""}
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
        {geo?.vectors.length > 0 && (
          <button onClick={() => overlay(!overlays)}>矢量</button>
        )}
        <button
          title="显示或隐藏掩码"
          disabled={checking}
          onClick={() => show(!visible)}
        >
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
          onPointerMove={motion}
          onPointerUp={up}
          onPointerCancel={() => {
            setDrag(undefined);
            setVertex(undefined);
          }}
          onWheel={(e) => zoomBy(e.deltaY > 0 ? 0.88 : 1.14)}
        />
        <div className="toolbox">
          {tools.map(([k, title, Icon]) => (
            <button
              key={k}
              title={title}
              aria-label={title}
              className={k === tool ? "on" : ""}
              disabled={!!busy || (checking && k !== "pan")}
              onClick={() => {
                if (k === "poly" || tool === "poly") reset();
                setTool(k);
              }}
            >
              <Icon />
            </button>
          ))}
          <hr />
          <button
            title="预加载 SAM-2"
            disabled={!config.sam || simulate || !!busy}
            onClick={() =>
              run("加载模型", async () => {
                await api("/sam2/encode", "POST", { id: s.id });
                notify("SAM-2 已就绪");
              })
            }
          >
            <ScanLine />
          </button>
          <button
            title="清空提示"
            disabled={!!busy || checking}
            onClick={reset}
          >
            <X />
          </button>
        </div>
        {tool === "poly" && (
          <button
            className="finish"
            onClick={finish}
            disabled={poly.length < 3}
          >
            闭合多边形 · {poly.length} 点
          </button>
        )}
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
              <option value={0}>P98 对称</option>
              {["mm/yr", "m/yr"].includes(ins.unit) &&
                [30, 50, 100].map((n) => (
                  <option key={n} value={n}>
                    ±{n} mm/yr
                  </option>
                ))}
            </select>
            <div className="ramp" />±{scale || Number(ins.p98).toPrecision(3)}{" "}
            {scale ? "mm/yr" : ins.unit || "原值"}
          </div>
        )}
        {busy && <div className="loading">{busy}…</div>}
      </div>
      <div className="foot">
        <span>
          <i style={{ background: config.hazards[s.hazard_type]?.color }} />{" "}
          {config.hazards[s.hazard_type]?.name}标注 · {fraction(s)}
        </span>
        <span>
          {w} × {h} px
        </span>
        <span>{s.crs || "无坐标"}</span>
        <span>版本 {s.revision}</span>
      </div>
    </div>
  );
}
