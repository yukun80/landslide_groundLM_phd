import { api, labels, Settings } from "./api";

export type Directory = {
  id: string;
  name: string;
  root: string;
  rgb_glob: string;
  mask_pattern: string;
  no_mask: boolean;
  split: string;
  hazard_type: string;
  split_mode?: "uniform" | "manifest" | "ratio";
  split_manifest?: string;
  review_manifest?: string;
  ratios?: number[];
  seed?: number;
  preserve_train?: boolean;
  modalities: Record<string, string>;
  class_map: Record<string, string>;
  thresholds: Record<string, number>;
};
export type Preview = {
  images: number;
  masks: number;
  crs: number;
  corrupted: number;
  modalities: Record<string, number>;
  examples: Record<string, string>[];
  imported: number;
  remaining: number;
  blocked: number;
  frozen: number;
  protected_train: number;
  historical: number;
  splits: Record<string, number>;
  split_percent: Record<string, number>;
  historical_splits: Record<string, number>;
  registered_splits: Record<string, number>;
  issues: Record<string, number>;
  preview_key: string;
};
export type Receipt = {
  job: string;
  background: boolean;
  total: number;
  added: number;
  quarantined: number;
  duplicates: number;
  failed: number;
  errors: { error: string }[];
};
export const splits = ["train", "val", "test"];
export const initialRange = {
  all_items: false,
  offset: 0,
  count: 20,
  minimum_area_px: 1,
};
type Range = typeof initialRange;

export function sourceSplit(s: Directory) {
  if (s.split_mode === "manifest") return "沿用清单";
  if (s.split_mode === "ratio")
    return (
      (s.preserve_train ? "保留训练 · " : "重新划分 · ") + s.ratios?.join(" / ")
    );
  return labels[s.split];
}

export function FreshSplitNotice() {
  return (
    <div className="note">
      从头划分可能把旧训练图分到验证或测试组。如果要评估用旧图训练过的模型，请沿用原划分或保留已知训练样本。
    </div>
  );
}

export function SourceOptions({
  sources,
  adapters,
}: {
  sources: Directory[];
  adapters: string[];
}) {
  return (
    <>
      {sources.length > 0 && (
        <optgroup label="已登记数据源">
          {sources.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </optgroup>
      )}
      <optgroup label="内置数据格式">
        {adapters
          .filter((k) => k !== "demo")
          .map((k) => (
            <option key={k}>{k}</option>
          ))}
      </optgroup>
      {adapters.includes("demo") && (
        <optgroup label="示例">
          <option value="demo">首轮样本 · 3 个来源，共 12 例</option>
        </optgroup>
      )}
    </>
  );
}
export function DirectorySummary({
  item,
  config,
}: {
  item: Directory;
  config: Settings;
}) {
  return (
    <div className="sourceSummary">
      <strong>
        {item.name} · {config.hazards[item.hazard_type]?.name} ·{" "}
        {sourceSplit(item)}
      </strong>
      {item.split_mode === "ratio" && item.preserve_train === false && (
        <FreshSplitNotice />
      )}
      <code>{item.root}</code>
      <div>
        原图 {item.rgb_glob}　掩码{" "}
        {item.no_mask ? "后续生成" : item.mask_pattern}
      </div>
      {Object.entries(item.modalities).map(([k, v]) => (
        <div key={k}>
          {k}　{v}
        </div>
      ))}
      <details>
        <summary>查看划分、类别与质检设置</summary>
        {item.split_mode === "ratio" && <div>随机种子 {item.seed}</div>}
        {item.split_manifest && <div>划分清单　{item.split_manifest}</div>}
        {item.review_manifest && <div>待复核清单　{item.review_manifest}</div>}
        <div>
          类别　
          {Object.entries(item.class_map)
            .map(([n, h]) => n + " → " + (config.hazards[h]?.name || h))
            .join(" · ") || "二值掩码"}
        </div>
        <div>
          质检阈值　
          {Object.entries(item.thresholds)
            .map(([k, v]) => k + " " + v)
            .join(" · ")}
        </div>
      </details>
    </div>
  );
}
const issues: Record<string, string> = {
  ambiguous: "重名无法确定",
  duplicates: "重复",
  invalid_split: "划分无效",
  unmatched: "缺少划分",
  conflicts: "划分冲突",
};
export function PreviewSummary({ result: r }: { result: Preview }) {
  return (
    <div className="preview sourcePreview">
      <b>
        图像 {r.images} · 匹配掩码 {r.masks} · 有坐标 {r.crs} · 无法读取{" "}
        {r.corrupted}
      </b>
      <div>
        {Object.entries(r.modalities)
          .map(([k, n]) => k + " " + n)
          .join(" · ") || "未配置辅助图层"}
      </div>
      <div>
        已入库 {r.imported}（其中隔离或排除 {r.blocked}） · 尚未入库{" "}
        {r.remaining}
      </div>
      <div className="tableWrap">
        <table>
          <thead>
            <tr>
              <th>划分</th>
              <th>整目录</th>
              <th>占比</th>
              <th>历史待复核</th>
              <th>已入库</th>
            </tr>
          </thead>
          <tbody>
            {splits.map((k) => (
              <tr key={k}>
                <td>{labels[k]}</td>
                <td>{r.splits[k] || 0}</td>
                <td>{r.split_percent[k]}%</td>
                <td>{r.historical_splits[k] || 0}</td>
                <td>{r.registered_splits[k] || 0}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div>
        已固定 {r.frozen} 张 · 历史待复核 {r.historical} 张
        {r.protected_train > 0 && " · 原训练集 " + r.protected_train + " 张"}
      </div>
      {!r.images && (
        <b className="danger">没有匹配图像，请检查光学图像规则。</b>
      )}
      {Object.keys(r.issues).length > 0 && (
        <b className="danger">
          请先修正清单　
          {Object.entries(r.issues)
            .map(([k, v]) => issues[k] + " " + v)
            .join(" · ")}
        </b>
      )}
      <details>
        <summary>查看配对示例</summary>
        <pre>
          {r.examples.map((x) => Object.values(x).join(" → ")).join("\n")}
        </pre>
      </details>
    </div>
  );
}
export function ImportRange({
  value: v,
  change,
  preview,
}: {
  value: Range;
  change: (v: Range) => void;
  preview?: Preview;
}) {
  const n = preview
    ? v.all_items
      ? preview.images
      : Math.max(0, Math.min(v.count, preview.images - v.offset))
    : undefined;
  return (
    <>
      <div className="actions importRange">
        <label>
          导入范围
          <select
            aria-label="导入范围"
            value={v.all_items ? "all" : "range"}
            onChange={(e) =>
              change({ ...v, all_items: e.target.value === "all" })
            }
          >
            <option value="range">指定范围</option>
            <option value="all">全部图像</option>
          </select>
        </label>
        {!v.all_items && (
          <>
            <label>
              起始序号
              <input
                type="number"
                min="0"
                value={v.offset}
                onChange={(e) => change({ ...v, offset: +e.target.value })}
              />
            </label>
            <label>
              本次张数
              <input
                type="number"
                min="1"
                max="1000000"
                value={v.count}
                onChange={(e) => change({ ...v, count: +e.target.value })}
              />
            </label>
          </>
        )}
        <label>
          最小实例面积（像素）
          <input
            type="number"
            min="1"
            value={v.minimum_area_px}
            onChange={(e) => change({ ...v, minimum_area_px: +e.target.value })}
          />
        </label>
      </div>
      <small>
        {n !== undefined && "本次扫描 " + n + " 张。"}
        {v.all_items || v.count > 500
          ? "在后台仅入库质检，可暂停续导，不调用模型。"
          : "起始序号从 0 开始。重复导入保留已有审核记录。"}
        首次确认会固定整目录的划分，含待复核图像。
      </small>
    </>
  );
}
export function canImport(p: Preview | undefined, v: Range) {
  return (
    !!p &&
    !!p.images &&
    !Object.keys(p.issues).length &&
    Number.isInteger(v.minimum_area_px) &&
    v.minimum_area_px >= 1 &&
    (v.all_items ||
      (Number.isInteger(v.offset) &&
        v.offset >= 0 &&
        v.offset < p.images &&
        Number.isInteger(v.count) &&
        v.count > 0 &&
        v.count <= 1000000))
  );
}
export function importRegistered(id: string, v: Range, p: Preview) {
  const query = new URLSearchParams({
    all_items: String(v.all_items),
    count: String(v.all_items ? 20 : v.count),
    offset: String(v.all_items ? 0 : v.offset),
    minimum_area_px: String(v.minimum_area_px),
    preview_key: p.preview_key,
  });
  return api<Receipt>("/sources/" + id + "/import?" + query, "POST");
}
export function receiptText(r: Receipt) {
  return (
    "新增 " +
    r.added +
    " 张 · 重复 " +
    r.duplicates +
    " 张 · 其中隔离 " +
    r.quarantined +
    " 张 · 失败 " +
    r.failed +
    " 张"
  );
}
