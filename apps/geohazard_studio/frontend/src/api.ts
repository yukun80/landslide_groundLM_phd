export type Review = {
  status: string;
  scene: string;
  reviewer: string;
  hard: boolean;
  notes: string;
  abstention_type: string | null;
  answers: Record<string, string>;
};
export type Sample = {
  id: string;
  key: string;
  width: number;
  height: number;
  revision: number;
  source: string;
  split: string;
  review: Review;
  fraction: number;
  crs: string;
  available_modalities: string[];
  layers: Record<string, any>;
  warnings: string[];
  footprint: number[];
  window?: number[];
};
export type Settings = {
  roots: Record<string, string>;
  sam: boolean;
  providers: Record<string, boolean>;
};
export type Point = [number, number];
export type Notify = (message: string, error?: boolean) => void;
export async function api<T = any>(
  path: string,
  method = "GET",
  data?: unknown,
): Promise<T> {
  const form = data instanceof FormData;
  const reply = await fetch("/api" + path, {
    method,
    headers: form ? {} : { "Content-Type": "application/json" },
    body: form ? data : JSON.stringify(data),
  });
  const payload = await reply
    .json()
    .catch(() => ({ detail: "服务未返回有效结果" }));
  if (!reply.ok)
    throw Error(
      Array.isArray(payload.detail)
        ? payload.detail.map((e: any) => e.msg).join(" · ")
        : payload.detail,
    );
  return payload;
}
export const pathOf = (s: Sample) => "/samples/" + s.id;
export const url = (s: Sample, layer: string, scale = 0) =>
  "/api" +
  pathOf(s) +
  "/view/" +
  layer +
  "?scale=" +
  scale +
  "&v=" +
  s.revision;
export const labels: Record<string, string> = {
  Pending: "待审核",
  Edit: "修订中",
  Approved: "已通过",
  Rejected: "已剔除",
  Abstain: "拒答",
  RGB: "光学",
  Before: "灾前",
  DEM: "山体阴影",
  slope: "坡度",
  relative: "局部高差",
  InSAR: "形变",
  IR: "红外",
  SAR: "雷达",
  MS: "多光谱",
  regular: "常规滑坡",
  hidden_conflict: "隐蔽 / 活动滑坡",
  negative_confusion: "混淆负例",
  evidence_insufficient: "证据不足",
  quality_occlusion: "质量 / 遮挡",
  modality_overreach: "缺少观测",
  train: "训练",
  test: "测试",
  val: "验证",
  road: "道路",
  building: "建筑",
  water: "水系",
  facility: "设施",
};
export const statuses = ["Pending", "Approved", "Edit", "Rejected", "Abstain"];
export function name(s: Sample) {
  return s.key
    .replace("gdcld_train_future_gansu_jishishan_loess_eq_", "积石山 · ")
    .replace("gdcld_test_test_lushan_", "芦山 · ")
    .replace("_asc_", " · ")
    .replace("_patch_", " · ")
    .replaceAll("_", " ");
}
export const fraction = (s: Sample) => (s.fraction * 100).toFixed(2) + "%";
