import { useState } from "react";
import { api, labels } from "./api";
import type { ToolProps } from "./StudioTools";
import { splits } from "./SourceImport";

type Preview = {
  available: Record<string, number>;
  shortages: Record<string, number>;
  by_region: Record<string, number>;
  skipped_spatial: number;
  selected: number;
  recipe: null | { datasets: { selected_rgb: string[] }[] };
};

export function IntakePreview({
  id,
  busy,
  wait,
  notify,
  imported,
}: Pick<ToolProps, "notify" | "imported"> & {
  id: string;
  busy: boolean;
  wait: (value: boolean) => void;
}) {
  const [counts, setCounts] = useState<Record<string, number>>({
    train: 16,
    val: 2,
    test: 2,
  });
  const [seed, setSeed] = useState(42);
  const [spatial, setSpatial] = useState(false);
  const [balance, setBalance] = useState(false);
  const [result, setResult] = useState<Preview>();
  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  async function run(commit: boolean) {
    wait(true);
    try {
      if (commit && result?.recipe) {
        const job = await api("/jobs", "POST", {
          recipe: JSON.stringify(result.recipe),
        });
        setResult(undefined);
        imported({
          job: job.id,
          background: true,
          total: job.total,
          added: 0,
          failed: 0,
          duplicates: 0,
          quarantined: 0,
          errors: [],
        });
      } else {
        setResult(
          await api("/sources/" + id + "/intake-preview", "POST", {
            counts,
            seed,
            spatial,
            balance_prefix: balance,
          }),
        );
      }
    } catch (e) {
      setResult(undefined);
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <details>
      <summary>分散补样 · 只选未入库图像</summary>
      <fieldset
        className="sourceForm"
        disabled={busy}
        onChange={() => setResult(undefined)}
      >
        <small>
          每轮最多 200
          张。按已保存的划分抽样，首次导入将固定整目录归属。只做入库质检。
        </small>
        <div className="fields">
          {splits.map((k) => (
            <label key={k}>
              {labels[k]}补入张数
              <input
                type="number"
                min={0}
                max={200}
                value={counts[k]}
                onChange={(e) =>
                  setCounts({ ...counts, [k]: Number(e.target.value) })
                }
              />
            </label>
          ))}
          <label>
            补样随机种子
            <input
              type="number"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
            />
          </label>
        </div>
        <label className="inline">
          <input
            type="checkbox"
            checked={balance}
            onChange={(e) => setBalance(e.target.checked)}
          />
          按文件名首个下划线前的区域名均衡抽取
        </label>
        <label className="inline">
          <input
            type="checkbox"
            checked={spatial}
            onChange={(e) => setSpatial(e.target.checked)}
          />
          只选有坐标且空间分散的图像
        </label>
        <button
          disabled={
            total < 1 ||
            total > 200 ||
            Object.values(counts).some((n) => !Number.isInteger(n) || n < 0)
          }
          onClick={() => run(false)}
        >
          预演补样（{total} 张）
        </button>
        {result && (
          <div className="preview">
            <b>
              预计补入 {result.selected} 张 · 空间筛选跳过{" "}
              {result.skipped_spatial} 张
            </b>
            <p>
              {splits
                .map(
                  (k) =>
                    labels[k] +
                    "可选 " +
                    (result.available[k] || 0) +
                    "，缺 " +
                    (result.shortages[k] || 0),
                )
                .join(" · ")}
            </p>
            <p>
              {Object.entries(result.by_region)
                .map(([k, n]) => k + " " + n)
                .join(" · ")}
            </p>
            {result.recipe && (
              <>
                <details>
                  <summary>查看补样清单</summary>
                  <pre>{result.recipe.datasets[0].selected_rgb.join("\n")}</pre>
                </details>
                <button className="primary" onClick={() => run(true)}>
                  按清单补入
                </button>
              </>
            )}
          </div>
        )}
      </fieldset>
    </details>
  );
}
