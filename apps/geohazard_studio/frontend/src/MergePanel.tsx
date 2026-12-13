import { useState, useEffect } from "react";
import { ScopeExport } from "./Cohorts";
import { api } from "./api";
import type { ToolProps } from "./StudioTools";
export function MergePanel({ notify, go, config }: ToolProps) {
  const [jobs, setJobs] = useState<any[]>([]),
    [job, pick] = useState(""),
    [result, show] = useState<any>(),
    [busy, wait] = useState(false);
  useEffect(() => {
    api("/jobs?annotations_only=true")
      .then(setJobs)
      .catch((e) => notify(String(e), true));
  }, []);
  async function merge(form: HTMLFormElement, preview: boolean) {
    wait(true);
    show(undefined);
    try {
      const data = Object.fromEntries(new FormData(form)) as Record<
        string,
        string
      >;
      show(
        await api("/merge", "POST", {
          ...data,
          job,
          preview,
          downgrade: !!data.downgrade,
          base_mapping: JSON.parse(data.base_mapping || "{}"),
          incoming_mapping: JSON.parse(data.incoming_mapping || "{}"),
        }),
      );
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <ScopeExport config={config} notify={notify} />
      <div className="toolLayout">
        <section>
          <h3>已有版本</h3>
          <p>合并会生成独立目录，保留基座与原始文件。新清单仍引用本机图像。</p>
          <button onClick={() => go(3)}>导出当前工作区</button>
          <p>
            仅完整的工作台记录进入任务子集。原开发集保留用途，跨划分冲突直接隔离。
          </p>
        </section>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            merge(
              e.currentTarget,
              (e.nativeEvent as SubmitEvent).submitter?.id === "preview",
            );
          }}
        >
          <section>
            <h3>合并到已有本地 Benchmark</h3>
            <label>
              基座目录或文件
              <input name="base" required placeholder="目录、JSONL 或 JSON" />
            </label>
            <label>
              新增来源
              <select value={job} onChange={(e) => pick(e.target.value)}>
                <option value="">另一份本地清单</option>
                {jobs
                  .filter((j) => j.state === "completed")
                  .map((j) => (
                    <option key={j.id} value={j.id}>
                      已完成批次 · {j.id}
                    </option>
                  ))}
              </select>
            </label>
            {job ? (
              <label>
                金标对应的 v1 快照编号（留空生成银标）
                <input name="parent" />
              </label>
            ) : (
              <label>
                新增目录或文件
                <input name="incoming" required />
              </label>
            )}
            <label>
              冲突处理
              <select name="strategy">
                <option value="quarantine_conflict">冲突送审</option>
                <option value="skip_existing">保留已有记录</option>
                <option value="prefer_newer">优先可验证的新版本</option>
              </select>
            </label>
            <details>
              <summary>字段与文件路径映射</summary>
              <p>
                {
                  '例 {"fields":{"sample_id":"uid","rgb":"images.0"},"root":"本地根目录","paths":{"旧前缀":"新前缀"}}'
                }
              </p>
              <label>
                基座映射
                <textarea name="base_mapping" />
              </label>
              <label>
                新增映射
                <textarea name="incoming_mapping" />
              </label>
            </details>
            <label className="inline">
              <input type="checkbox" name="downgrade" />
              明确降为 v1 混合池，允许加入未核验记录
            </label>
            <div className="actions">
              <button id="preview" disabled={busy}>
                检查冲突
              </button>
              <button className="primary" disabled={busy}>
                生成新版本
              </button>
            </div>
            {result && (
              <div className="preview">
                <b>
                  {result.preview ? "预检" : "已生成"} · {result.records} 条 ·
                  新增 {result.added} · 替换 {result.replaced} · 跳过{" "}
                  {result.skipped} · 隔离 {result.quarantined}
                </b>
                <pre>
                  {result.output || ""}
                  {"\n"}
                  {Object.keys(result.reasons).length
                    ? JSON.stringify(result.reasons)
                    : "无待审冲突"}
                </pre>
              </div>
            )}
          </section>
        </form>
      </div>
    </>
  );
}
