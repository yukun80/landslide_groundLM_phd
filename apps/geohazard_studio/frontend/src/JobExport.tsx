import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { api, Notify } from "./api";

export function JobExport({
  jobs,
  notify,
}: {
  jobs: { id: string }[];
  notify: Notify;
}) {
  const [job, selectJob] = useState(""),
    [parents, versions] = useState<string[] | null>(null),
    [parent, base] = useState("");
  const [busy, wait] = useState(false),
    [result, output] = useState<any>();
  useEffect(() => {
    let active = true;
    api("/releases?job=" + encodeURIComponent(job))
      .then((ids) => {
        if (!active) return;
        versions(ids);
        base(ids[0] || "");
      })
      .catch((e) => {
        if (!active) return;
        versions([]);
        notify(String(e), true);
      });
    return () => {
      active = false;
    };
  }, [job]);
  async function pack(mode: string) {
    wait(true);
    output(undefined);
    try {
      const r = await api(
        "/export?mode=" +
          mode +
          "&job=" +
          job +
          "&parent=" +
          (mode === "benchmark_v2" ? parent : ""),
        "POST",
      );
      if (mode === "benchmark_v1") {
        versions((ids) => [r.id, ...(ids || []).filter((id) => id !== r.id)]);
        base(r.id);
      }
      output(r);
      notify("已生成 " + r.views + " 个视图");
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <section>
      <h3>
        <Download />
        批次导出与预览
      </h3>
      <p>
        按已完成批次或整个工作区打包，金标与所选银标快照对比。预览可含未核验内容。
      </p>
      <label>
        导出范围
        <select
          aria-label="导出范围"
          disabled={busy}
          value={job}
          onChange={(e) => {
            base("");
            versions(null);
            selectJob(e.target.value);
            output(undefined);
          }}
        >
          <option value="">当前工作区</option>
          {jobs.map((j) => (
            <option key={j.id} value={j.id}>
              批次 {j.id}
            </option>
          ))}
        </select>
      </label>
      <button className="wide" disabled={busy} onClick={() => pack("preview")}>
        生成预览包
      </button>
      <button
        className="wide primary"
        disabled={busy || !parents}
        onClick={() => pack("benchmark_v1")}
      >
        导出 v1 银标池
      </button>
      <label>
        对应的 v1 快照
        <select
          aria-label="对应的 v1 快照"
          disabled={busy}
          value={parent}
          onChange={(e) => base(e.target.value)}
        >
          {!parents?.length && (
            <option value="">{parents ? "请先导出 v1" : "读取中…"}</option>
          )}
          {parents?.map((id) => (
            <option key={id}>{id}</option>
          ))}
        </select>
      </label>
      <button
        className="wide primary"
        disabled={busy || !parent}
        onClick={() => pack("benchmark_v2")}
      >
        导出 v2 金标集
      </button>
      {busy && <p>正在复查并整理文件…</p>}
      {result?.test_only && <p className="danger">测试包 · 禁止用作科研金标</p>}
      {result?.quarantined > 0 && (
        <p>隔离 {result.quarantined} 例，详见包内审计记录。</p>
      )}
      {result && (
        <a className="download" href={result.download}>
          <Download />
          下载
          {result.mode === "preview"
            ? "预览"
            : result.mode === "benchmark_v1"
              ? "v1 银标"
              : "v2 金标"}
          包 · {result.samples} 例 / {result.views} 视图
        </a>
      )}
    </section>
  );
}
