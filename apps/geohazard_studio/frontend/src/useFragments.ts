import { useEffect, useState } from "react";
import { api, Candidate, FragmentPreview, pathOf, Sample } from "./api";

type View = "kept" | "raw" | "removed";
type Preferences = { area: number; enabled: boolean };
type Result = { key: string; preview?: FragmentPreview; error?: string };

// 保留同一份点框结果，切换面积或对照层时不再调用 SAM-2。
export function useFragments(s: Sample, candidate?: Candidate) {
  const pixels = s.width * s.height;
  const defaultArea = Math.max(
    2,
    Math.min(100, Math.round((100 * pixels) / 1024 ** 2)),
  );
  const key = JSON.stringify([
    "studio.fragments",
    s.source_id ? "id:" + s.source_id : "name:" + s.source,
    s.width,
    s.height,
  ]);
  const valid = (area: number) =>
    Number.isInteger(area) && area >= 1 && area <= Math.max(2, pixels);
  const [prefs, setPrefs] = useState<Preferences>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(key) || "null");
      if (saved && valid(saved.area) && typeof saved.enabled === "boolean")
        return saved;
    } catch {
      /* 浏览器可能禁止本地存储。 */
    }
    return { area: defaultArea, enabled: true };
  });
  const [view, setView] = useState<View>("kept");
  const [result, setResult] = useState<Result>();
  const [attempt, retry] = useState(0);
  function change(next: Partial<Preferences>) {
    const value = { ...prefs, ...next };
    setPrefs(value);
    setView("kept");
    if (valid(value.area)) {
      try {
        localStorage.setItem(key, JSON.stringify(value));
      } catch {
        /* 当前会话仍可使用。 */
      }
    }
  }
  const minimum = prefs.enabled ? prefs.area : 1;
  const first = candidate?.cleanup;
  const initial = first?.minimum_area_px === minimum ? first : undefined;
  const requestKey = [candidate?.candidate, s.version, minimum, attempt].join(
    ":",
  );
  useEffect(() => {
    setView("kept");
    setResult(undefined);
    if (!first || initial || !valid(minimum)) return;
    let current = true;
    const timer = window.setTimeout(async () => {
      try {
        const preview = await api<FragmentPreview>(
          pathOf(s) + "/candidate/preview",
          "POST",
          {
            candidate: candidate?.candidate,
            version: s.version,
            revision: s.revision,
            fragment_min_area_px: minimum,
          },
        );
        if (current) setResult({ key: requestKey, preview });
      } catch (err) {
        if (current) setResult({ key: requestKey, error: String(err) });
      }
    }, 180);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [candidate, minimum, s.id, s.version, s.revision, attempt]);
  const latest = result?.key === requestKey ? result : undefined;
  const preview = initial || latest?.preview;
  const mask =
    !first || view === "raw"
      ? candidate?.mask
      : view === "removed"
        ? preview?.removed_mask
        : preview?.mask;
  return {
    ...prefs,
    change,
    defaultArea,
    minimum: valid(minimum) ? minimum : 0,
    valid: valid(prefs.area),
    preview,
    view,
    setView,
    mask,
    error: latest?.error,
    retry: () => retry((n) => n + 1),
  };
}
export type Fragments = ReturnType<typeof useFragments>;
