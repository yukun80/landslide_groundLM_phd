import type { Filters } from "./SampleListPane";
import { api, ApiError } from "./api";

export type ReviewContext = {
  token: string;
  recipe: string;
  proofs: Record<string, string>;
};

export type MaskQueue = {
  filters: Filters;
  ids: string[];
  order: string[];
  group: string;
  risk: string;
  title: string;
  workspace: string;
  review?: ReviewContext;
};
export type QueueScope = Pick<MaskQueue, "filters" | "ids" | "workspace">;
function prefix(workspace: string) {
  return workspace ? "studio.check." + workspace + "." : "studio.";
}
export function progressKey({ filters, ids, workspace }: QueueScope) {
  return prefix(workspace) + "mask." + JSON.stringify([filters, ids]);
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

export function rememberQueue({
  workspace,
  filters,
  ids,
  title,
  group,
  risk,
}: MaskQueue) {
  localStorage.setItem(
    prefix(workspace) + "lastMaskQueue",
    JSON.stringify({ filters, ids, title, group, risk }),
  );
}
export function lastQueue(
  workspace: string,
): Omit<MaskQueue, "order" | "review" | "workspace"> | undefined {
  try {
    const last = JSON.parse(
      localStorage.getItem(prefix(workspace) + "lastMaskQueue") || "null",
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

// 仅用于有固定操作编号的确认，第一次响应丢失时仍查询同一次提交。
export async function submitOnce<T>(
  send: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      return await send(AbortSignal.timeout(20000));
    } catch (e) {
      if (!(e instanceof ApiError) || (e.status !== 0 && e.status !== 200))
        throw e;
    }
  }
  throw new Error("未收到确认结果。连接恢复后请重试同一决定，不会重复确认。");
}
