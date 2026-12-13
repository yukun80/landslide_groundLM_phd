export type Review = {
  status: string;
  scene: string;
  reviewer: string;
  hard: boolean;
  notes: string;
  abstention_type: string | null;
  answers: Record<string, string>;
};
export type Shape = Point[][][];
export type Instance = {
  instance_id: number;
  source: string;
  label: string;
  polygon: Shape;
  bbox: number[];
  area_px: number;
  confidence: number | null;
  replaced_from_raw: boolean;
};
export type Candidate = { candidate?: string; mask?: string; polygon?: Shape };
export type EditAction = {
  action: string;
  instance_id?: number;
  label?: string;
  polygon?: Shape;
  candidate?: string;
};
export type Sample = {
  hazard_type: string;
  hazard_types: string[];
  hazard_revision: number | null;
  image_flags: string[];
  quality_metrics: Record<string, number | boolean>;
  quality_reason: string;
  triage_status: string;
  quality_checked: boolean;
  prompt_template_id: string;
  prompt_template_version: number;
  prompt_hash: string;
  working_instances: Instance[];
  candidate: string;
  mask_revision_hash: string;
  version: number;
  undo: number[];
  redo: number[];
  derived: Record<
    string,
    { stale: boolean; based_on_mask_hash: string; revision: number }
  >;
  stale: boolean;
  quality_flags: string[];
  needs_review_priority: number;
  mask_quality_score: number;
  text_warning: string;
  simulated: boolean;
  osm_status: string;
  provider: string;
  replaced_from_raw: boolean;
  declaration?: { region: string; reviewer: string };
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
  cohorts: import("./Cohorts").Cohort[];
  hazards: Record<string, Hazard>;
  sources: {
    id: string;
    name: string;
    split: string;
    root: string;
    hazard_type: string;
  }[];
  adapters: string[];
  adapter_roots: Record<string, string>;
  offline: boolean;
  test_profile: boolean;
  deepseek: string[];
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
  regular: "常规灾害",
  hidden_conflict: "隐蔽 / 活动灾害",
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

export const providers: Record<string, string> = {
  local: "本地事实模板",
  qwen_deepseek: "本地 Qwen + DeepSeek",
  xiaomi_deepseek: "本地 Xiaomi + DeepSeek",
  qwen: "纯本地 · Qwen3.5-4B",
  xiaomi: "纯本地 · Xiaomi-Lens-0",
  gemini: "云端 · Gemini",
  openai: "云端 · Qwen-VL / OpenAI 兼容",
};
export const priorities = ["", "标注异常", "观测冲突", "文字预警", "常规抽检"];
export function stale(s: Sample) {
  return Object.entries(s.derived)
    .filter(
      ([, d]) =>
        d.stale ||
        d.based_on_mask_hash !== s.mask_revision_hash ||
        d.revision !== (s.hazard_revision ?? s.revision),
    )
    .map(([k]) => k);
}
export type Hazard = {
  code: string;
  name: string;
  english: string;
  color: string;
  group: string;
};
export const disposition: Record<string, string> = {
  quarantined: "待隔离审核",
  active: "正常样本",
  excluded_invalid: "已排除",
  valid_negative: "有效负样本",
  abstain_quality: "质量拒答",
};
export const flagNames: Record<string, string> = {
  uniform: "单一像素",
  blurry: "模糊",
  noisy: "噪点过多",
  striped: "条带异常",
  non_target_suspected: "疑似无目标",
  corrupted: "文件损坏",
  too_small: "尺寸过小",
  high_nodata: "有效区过小",
  mask_area: "掩码面积异常",
  fragmented: "碎片过多",
  mask_unmatched: "掩码未匹配",
  unmapped_class: "未映射类别",
  unrelated: "无关图像",
};
