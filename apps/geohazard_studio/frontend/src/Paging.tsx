import { useEffect, useRef, useState } from "react";

const sizes = [25, 50, 100, 200, 500];
export function usePageSize(view: string) {
  const key = "studio.perPage." + view;
  const [size, set] = useState(() => {
    const saved = Number(localStorage.getItem(key));
    return sizes.includes(saved) ? saved : 100;
  });
  return [
    size,
    (n: number) => {
      localStorage.setItem(key, String(n));
      set(n);
    },
  ] as const;
}

export type SourceGroup = { name: string; key: string; total: number };
export function sourceName(group: SourceGroup, groups: SourceGroup[]) {
  return groups.some((g) => g.name === group.name && g.key !== group.key)
    ? group.name +
        " · " +
        (group.key.startsWith("id:") ? group.key.slice(3) : "旧来源")
    : group.name;
}

type PageProps = {
  page: number;
  size: number;
  total: number;
  turn: (n: number) => void;
  resize?: (n: number) => void;
  selected?: number;
  unit?: string;
};
export function Paging({
  page,
  size,
  total,
  turn,
  resize,
  selected,
  unit = "张",
}: PageProps) {
  const last = Math.max(1, Math.ceil(total / size));
  return (
    <div className="pageTools actions">
      {resize && (
        <>
          <label className="inline">
            每页显示
            <select value={size} onChange={(e) => resize(+e.target.value)}>
              {sizes.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <span>
            {total
              ? `第 ${(page - 1) * size + 1}–${Math.min(page * size, total)} ${unit}，`
              : ""}
            共 {total} {unit}
            {selected !== undefined && `，已选 ${selected} ${unit}`}
          </span>
        </>
      )}
      <button disabled={page <= 1} onClick={() => turn(page - 1)}>
        上一页
      </button>
      <span>
        第 {page} / {last} 页
      </span>
      <button disabled={page >= last} onClick={() => turn(page + 1)}>
        下一页
      </button>
    </div>
  );
}

// 所有网格共用六个请求位置。翻页或快速滚动时放弃尚未开始的图像。
const waiting = new Set<() => void>();
let active = 0;
function drain() {
  while (active < 6 && waiting.size) {
    const next = waiting.values().next().value!;
    waiting.delete(next);
    active++;
    next();
  }
}
export function LazyImage({
  src,
  alt,
  seen,
  load,
}: {
  src: string;
  alt: string;
  seen?: () => void;
  load?: (src: string, signal: AbortSignal) => Promise<Blob>;
}) {
  const ref = useRef<HTMLImageElement>(null),
    callback = useRef(seen);
  callback.current = seen;
  useEffect(() => {
    const el = ref.current!;
    const controller = new AbortController();
    let objectUrl = "";
    let loading = false,
      visible = false,
      live = true;
    const finish = () => {
      if (!loading) return;
      loading = false;
      active--;
      if (el.naturalWidth && visible) callback.current?.();
      drain();
    };
    const start = async () => {
      loading = true;
      el.onload = finish;
      el.onerror = finish;
      if (!load) {
        el.src = src;
        return;
      }
      try {
        const image = await load(src, controller.signal);
        if (live) {
          objectUrl = URL.createObjectURL(image);
          el.src = objectUrl;
        }
      } catch {
        finish();
      }
    };
    const observer = new IntersectionObserver((entries) => {
      if (!live) return;
      visible = entries[entries.length - 1].isIntersecting;
      if (!visible) {
        waiting.delete(start);
        return;
      }
      if (el.hasAttribute("src")) {
        if (el.naturalWidth) callback.current?.();
        return;
      }
      if (loading) return;
      waiting.add(start);
      drain();
    });
    observer.observe(el);
    return () => {
      live = false;
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      observer.disconnect();
      visible = false;
      waiting.delete(start);
      el.onload = el.onerror = null;
      el.removeAttribute("src");
      finish();
    };
  }, [src]);
  return <img ref={ref} alt={alt} decoding="async" />;
}
