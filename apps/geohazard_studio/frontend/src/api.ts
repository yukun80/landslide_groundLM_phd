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
export type FragmentPreview = {
  minimum_area_px: number;
  before: number;
  retained: number;
  removed_pixels: number;
  protected: number;
  preview_hash: string;
  mask: string;
  removed_mask?: string;
};
export type Candidate = {
  candidate?: string;
  mask?: string;
  polygon?: Shape;
  cleanup?: FragmentPreview;
};
export type EditAction = {
  action: string;
  instance_id?: number;
  instance_ids?: number[];
  fragment_min_area_px?: number;
  preview_hash?: string;
  label?: string;
  polygon?: Shape;
  candidate?: string;
};
export type Finding = {
  views?: Record<string, { answer: Record<string, string> }>;
  differences?: string[];
  answers?: Record<string, string>;
};
export type Sample = {
  source_id?: string;
  running?: boolean;
  mask_state?: string;
  refinement?: { key?: string; risk?: string };
  mask_confirmation?: {
    decision?: string;
    revision?: number;
    reviewer?: string;
  };
  original_missing?: boolean;
  drafting?: string;
  review_queue?: string;
  policy_role?: string;
  assessment?: Finding & { proposal?: Finding };
  manual_text?: boolean;
  hazard_type: string;
  hazard_types: string[];
  protected_hazards?: string[];
  hazard_revision: number | null;
  image_flags: string[];
  historical_review?: {
    id?: string;
    original_split?: string;
    defect_tags?: string[];
    screening_iou?: number;
    priority?: string;
  };
  quality_metrics: Record<string, number | boolean>;
  quality_reason: string;
  triage_status: string;
  quality_checked: boolean;
  prompt_template_id: string;
  prompt_template_version: number;
  prompt_hash: string;
  working_instances: Instance[];
  instance_labels: Record<number, string>;
  label_points: Record<number, Point>;
  legacy_numbers: boolean;
  answer_numbers?: Record<number, number> | null;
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
  atomic_evidence?: {
    schema_version?: string;
    resolution_tier?: string;
    policy_role?: string;
    scene_hint?: string;
    diagnostic_tags?: string[];
    visual?: {
      surface_cover: string;
      tone_contrast: string;
      plan_shape: string;
      boundary_clarity: string;
      micro_features: string[];
      confusion_risk: string;
      optical_visibility: string;
      visual_summary: string;
    } | null;
  } | null;
  gate_report?: {
    passed?: boolean;
    attempts?: number;
    review_queue?: string;
    hard_errors?: string[];
    soft_flags?: string[];
    diagnostic_tags?: string[];
  } | null;
  text_schema_version?: string;
  simulated: boolean;
  osm_status: string;
  provider: string;
  replaced_from_raw: boolean;
  declaration?: {
    region: string;
    prefix: string;
    evidence: string;
    reviewer: string;
  };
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
export type ProfileSummary = {
  name: string;
  label: string;
  model: string;
  base_url: string;
  is_paid: boolean;
  max_image_edge: number;
  available: boolean;
  is_default: boolean;
};
export type Settings = {
  cohort_api_version?: number;
  refinement_version?: number;
  assessment_version?: number;
  interactive_limit?: number;
  default_profile?: string;
  profiles?: ProfileSummary[];
  provider_labels?: Record<string, string>;
  slot_enums?: Record<string, Record<string, string>>;
  cohorts: import("./Cohorts").Cohort[];
  hazards: Record<string, Hazard>;
  sources: import("./SourceImport").Directory[];
  adapters: string[];
  adapter_roots: Record<string, string>;
  offline: boolean;
  test_profile: boolean;
  test_profile_id: string;
  roots: Record<string, string>;
  sam: boolean;
  providers: Record<string, boolean>;
};
export type Point = [number, number];
export type Notify = (message: string, error?: boolean) => void;
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
  toString() {
    return this.message;
  }
}

export const cohortUpdate =
  "页面和后台的工作集版本不一致。请保存修改，重启工作台后刷新页面。";
export function cohortCompatible(config: Pick<Settings, "cohort_api_version">) {
  return config.cohort_api_version === 2;
}

// 页面打开后后台可能已被替换。提交前重新确认，避免向旧服务发送写入请求。
export async function checkCohortVersion() {
  if (!cohortCompatible(await api<Settings>("/settings")))
    throw new ApiError(0, cohortUpdate);
}

export async function api<T = any>(
  path: string,
  method = "GET",
  data?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const form = data instanceof FormData;
  const reply = await fetch("/api" + path, {
    method,
    signal,
    cache: "no-store",
    headers: form ? {} : { "Content-Type": "application/json" },
    body: form ? data : JSON.stringify(data),
  }).catch(() => {
    throw new ApiError(0, "暂时无法连接工作台，请检查后台是否运行。");
  });
  const payload = await reply.json().catch(() => {
    throw new ApiError(reply.status, "服务未返回有效结果");
  });
  if (!reply.ok)
    throw new ApiError(
      reply.status,
      Array.isArray(payload?.detail)
        ? payload.detail.map((e: any) => e.msg).join(" · ")
        : payload?.detail || "服务未返回有效结果",
    );
  return payload;
}
export const pathOf = (s: Sample) => "/samples/" + s.id;
export const observationPath = (s: Sample, kind: "gis" | "som") =>
  pathOf(s) +
  "/" +
  kind +
  "?v=" +
  s.version +
  "&hazard=" +
  encodeURIComponent(s.hazard_type);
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
  local: "本地确定性模板 · 不调用视觉模型",
  bailian_qwen4_max: "阿里云百炼 · qwen4-max（默认）",
  dual_local: "历史本地双模型（已停用）",
  qwen: "历史本地 Qwen（已停用）",
  xiaomi: "历史本地 Xiaomi（已停用）",
  deepseek_vision: "历史 DeepSeek（已停用）",
};
export function activeProviders(config: Settings): Record<string, string> {
  return config.provider_labels || { local: providers.local };
}
export function providerLabel(config: Settings, key: string): string {
  return config.provider_labels?.[key] || providers[key] || key;
}
export function isPaidProvider(config: Settings, key: string): boolean {
  if (key === "local") return false;
  const matched = config.profiles?.find((p) => p.name === key);
  return matched ? matched.is_paid : true;
}
export const draftLabels: Record<string, string> = {
  ready: "文本已就绪",
  attention: "冲突 / 告警（需关注）",
  manual: "已人工修订",
  empty: "待生成",
  stale: "需更新",
  running: "生成中",
  template: "基础模板",
  disputed: "需重点关注",
  suggested: "有对照建议",
  verified: "专家已核验",
};
export function sampleBadge(s: Sample): { label: string; tone: string } {
  if (s.review.status === "Rejected") return { label: "已剔除", tone: "Rejected" };
  if (s.review.status === "Abstain") return { label: "已拒答", tone: "Abstain" };
  if (s.stale) return { label: "需更新", tone: "warn" };
  const queue = s.review_queue || s.gate_report?.review_queue || "";
  if (queue === "gate_failed") return { label: "门禁拦截", tone: "Rejected" };
  if (queue === "high_value_conflict") return { label: "隐蔽冲突", tone: "conflict" };
  if (queue === "soft_flagged") return { label: "云影复核", tone: "warn" };
  if (s.drafting === "manual" || s.manual_text) return { label: "已修订", tone: "manual" };
  if (s.drafting === "verified" || s.review.status === "Approved")
    return { label: "已核验", tone: "Approved" };
  if (
    s.drafting === "ready" ||
    s.drafting === "template" ||
    s.drafting === "disputed" ||
    Boolean(s.review.answers?.T5)
  )
    return { label: "已就绪", tone: "ready" };
  return { label: "待生成", tone: "pending" };
}
export function preferred(config: Settings) {
  const def = config.default_profile || "bailian_qwen4_max";
  return config.providers[def] || config.test_profile ? def : "local";
}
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
  historical_review: "历史待复核",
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
