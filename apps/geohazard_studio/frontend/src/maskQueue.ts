import type { Filters } from "./SampleListPane";
import { api } from "./api";

export type MaskQueue = {
  filters: Filters;
  ids: string[];
  order: string[];
  group: string;
  risk: string;
  title: string;
  token?: string;
};
export type QueueScope = Pick<MaskQueue, "filters" | "ids">;
export function progressKey({ filters, ids }: QueueScope) {
  return "studio.mask." + JSON.stringify([filters, ids]);
}
export function progress(scope: QueueScope): {
  sid?: string;
  skipped: string[];
} {
  try {
    const p = JSON.parse(localStorage.getItem(progressKey(scope)) || "{}");
    return { sid: p.sid, skipped: Array.isArray(p.skipped) ? p.skipped : [] };
  } catch {
    return { skipped: [] };
  }
}
export function remember(
  scope: QueueScope,
  sid: string,
  skipped = progress(scope).skipped,
) {
  localStorage.setItem(progressKey(scope), JSON.stringify({ sid, skipped }));
}
export async function membership({ filters, ids }: QueueScope) {
  const { source, cohort_id, ...rest } = filters;
  return new Map(
    await api<[string, string][]>("/mask-queue", "POST", {
      ...rest,
      source_key: source,
      cohort_id: cohort_id === "*" ? "" : cohort_id,
      all_active: cohort_id === "*",
      selected_ids: ids.length ? ids : undefined,
    }),
  );
}

export function lastQueue(): Omit<MaskQueue, "order" | "token"> | undefined {
  try {
    const last = JSON.parse(
      localStorage.getItem("studio.lastMaskQueue") || "null",
    );
    if (
      last?.filters?.source &&
      last.filters.cohort_id &&
      Array.isArray(last.ids)
    )
      return last;
  } catch {
    return;
  }
}
