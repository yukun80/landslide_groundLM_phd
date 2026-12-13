import { useEffect, useState } from "react";
import {
  BookOpen,
  Download,
  Plus,
  Save,
  Trash2,
  ShieldCheck,
  AlertCircle,
} from "lucide-react";
import {
  KnowledgeMedia,
  KnowledgePublish,
  DirectoryImport,
} from "./KnowledgeMedia";
import { api, Notify, Settings } from "./api";
export function Knowledge({
  notify,
  config,
}: {
  notify: Notify;
  config: Settings;
}) {
  const [store, set] = useState<any>(),
    [kind, tab] = useState("rules"),
    [selected, pick] = useState<any>(),
    [search, filter] = useState(""),
    [busy, wait] = useState(false),
    [result, output] = useState<any>();
  const [jobs, setJobs] = useState<{ id: string }[]>([]),
    [job, selectJob] = useState(""),
    [parents, versions] = useState<string[]>([]),
    [parent, base] = useState("");
  useEffect(() => {
    api("/jobs?annotations_only=true")
      .then(setJobs)
      .catch((e) => notify(String(e), true));
  }, []);
  useEffect(() => {
    let active = true;
    api("/releases?job=" + job)
      .then((ids) => {
        if (!active) return;
        versions(ids);
        base(ids[0] || "");
      })
      .catch((e) => notify(String(e), true));
    return () => {
      active = false;
    };
  }, [job, result]);
  const rule = kind === "rules",
    idKey = rule ? "rule_id" : "case_id",
    textKey = rule ? "rule_text" : "summary_text",
    title = rule ? "title" : "case_type";
  const load = async () => {
    const r = await api("/knowledge");
    set(r);
    return r;
  };
  useEffect(() => {
    load()
      .then((r) => pick(r.rules[0]))
      .catch((e) => notify(String(e), true));
  }, []);
  if (!store) return <main>正在核对样本与知识库…</main>;
  const change = (key: string, value: any) =>
    pick({ ...selected, [key]: value });
  const save = async (remove = false) => {
    if (remove && !confirm("仅移除 Studio 副本中的条目？")) return;
    try {
      const k = selected[idKey];
      if (!k || k.includes("/")) throw Error("请输入有效编号");
      if (
        !remove &&
        selected.new &&
        store[kind].some((item: any) => item[idKey] === k)
      )
        throw Error("编号重复");
      const card = { ...selected };
      if (rule) {
        card.structured_tables = await Promise.all(
          (selected.structured_tables || []).map(async (t: any) => ({
            ...t,
            ...(await api("/knowledge/tables/parse", "POST", {
              text: t.markdown_table,
            })),
          })),
        );
      }
      delete card.new;
      await api(
        "/knowledge/" + kind + "/" + encodeURIComponent(k),
        remove ? "DELETE" : "PUT",
        remove ? undefined : card,
      );
      const r = await load();
      pick(remove ? r[kind][0] : r[kind].find((v: any) => v[idKey] === k));
      notify(remove ? "已移除" : "已保存");
    } catch (e) {
      notify(String(e), true);
    }
  };
  async function pack(mode: string) {
    wait(true);
    try {
      const r = await api(
        "/export?mode=" + mode + "&job=" + job + "&parent=" + parent,
        "POST",
      );
      output(r);
      notify("已生成 " + r.views + " 个视图");
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  const report = store.audit;
  return (
    <main>
      <div className="heading">
        <div>
          <div className="eyebrow">KNOWLEDGE & EXPORT</div>
          <h1>知识库与导出</h1>
        </div>
        <div className="tabs">
          {["rules", "cases"].map((k) => (
            <button
              className={k === kind ? "on" : ""}
              key={k}
              onClick={() => {
                tab(k);
                pick(store[k][0]);
                filter("");
              }}
            >
              {k === "rules" ? "规则" : "案例"} · {store[k].length}
            </button>
          ))}
        </div>
      </div>
      {rule && (
        <DirectoryImport
          config={config}
          notify={notify}
          done={async (id) => {
            const r = await load();
            filter("");
            pick(r.rules.find((v: any) => v.rule_id === id));
          }}
        />
      )}
      <div className="knowledge">
        <section>
          <h3>
            <BookOpen />
            {rule ? "规则库" : "案例库"}
            {rule && (
              <button
                className="right"
                onClick={() =>
                  pick({ new: true, required_modalities: ["RGB"] })
                }
              >
                <Plus />
                新增
              </button>
            )}
          </h3>
          <input
            placeholder="搜索名称、编号或正文"
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
          <div className="scroll">
            {store[kind]
              .filter((item: any) =>
                (item[title] + item[textKey] + item[idKey]).includes(search),
              )
              .map((item: any) => (
                <button
                  key={item[idKey]}
                  className={
                    "item " + (item[idKey] === selected?.[idKey] ? "on" : "")
                  }
                  onClick={() => pick(item)}
                >
                  <small>
                    {item[idKey].split("_")[0]} ·{" "}
                    {item.stale
                      ? "已过期"
                      : item.route_reviewed
                        ? "已核对"
                        : "待核对"}
                  </small>
                  {item[title]}
                </button>
              ))}
          </div>
        </section>
        <section>
          {selected ? (
            <>
              <h3>{rule ? "规则编辑" : "案例编辑"}</h3>
              {[
                [idKey, "编号"],
                [title, rule ? "名称" : "类型"],
                ...(rule
                  ? [
                      ["source_pdf", "来源 PDF"],
                      ["source_section_or_page", "页码或条款"],
                    ]
                  : []),
              ].map(([k, n]) => (
                <label key={k}>
                  {n}
                  <input
                    disabled={k === idKey && !selected.new}
                    value={selected[k] || ""}
                    onChange={(e) => change(k, e.target.value)}
                  />
                </label>
              ))}
              <label>
                {rule ? "规则内容" : "案例摘要"}
                <textarea
                  rows={5}
                  value={selected[textKey] || ""}
                  onChange={(e) => change(textKey, e.target.value)}
                />
              </label>
              <strong>适用图层</strong>
              <div className="options">
                {["RGB", "DEM", "InSAR", "IR", "Before", "SAR", "MS"].map(
                  (m) => (
                    <label className="inline" key={m}>
                      <input
                        type="checkbox"
                        disabled={m === "RGB"}
                        checked={selected.required_modalities.includes(m)}
                        onChange={(e) =>
                          change(
                            "required_modalities",
                            e.target.checked
                              ? [...selected.required_modalities, m]
                              : selected.required_modalities.filter(
                                  (k: string) => k !== m,
                                ),
                          )
                        }
                      />
                      {m}
                    </label>
                  ),
                )}
              </div>
              {rule && (
                <KnowledgeMedia
                  key={selected.rule_id || "new"}
                  card={selected}
                  config={config}
                  notify={notify}
                  change={change}
                />
              )}
              <div className="row">
                <button disabled={selected.new} onClick={() => save(true)}>
                  <Trash2 />
                  移除
                </button>
                <button className="primary" onClick={() => save()}>
                  <Save />
                  核对并保存
                </button>
              </div>
            </>
          ) : (
            <p>可在研判页收录经审核的案例。</p>
          )}
        </section>
        <div>
          <KnowledgePublish notify={notify} />
          <section>
            <h3>
              <ShieldCheck />
              重复与空间隔离检查
            </h3>
            <div className="row">
              对照基准 <b>{report.reference_samples} 例</b>
            </div>
            <div className="row">
              疑似重叠 <b>{report.leaks_found}</b>
            </div>
            <div className="row">
              缺少核验依据 <b>{report.incomplete.length}</b>
            </div>
            {!report.spatial_isolation_verified && (
              <div className="note">
                <AlertCircle size={16} /> 全库有待核事项，导出时将逐项复查。
              </div>
            )}
            <details>
              <summary>查看详细报告</summary>
              <pre>{JSON.stringify(report, null, 2)}</pre>
            </details>
          </section>
          <section>
            <h3>
              <Download />
              导出数据包
            </h3>
            <p>
              包含
              T1–T6、同地点视图、审核记录及知识库。预览包含未审核内容，原始大图保留本地路径。
            </p>
            <label>
              导出范围
              <select
                aria-label="导出范围"
                value={job}
                onChange={(e) => {
                  base("");
                  versions([]);
                  selectJob(e.target.value);
                  output(undefined);
                }}
              >
                <option value="">当前工作区</option>
                {jobs.map((j) => (
                  <option key={j.id}>{j.id}</option>
                ))}
              </select>
            </label>
            <button
              className="wide"
              disabled={busy}
              onClick={() => pack("preview")}
            >
              生成预览包
            </button>
            <button
              className="wide primary"
              disabled={busy}
              onClick={() => pack("benchmark_v1")}
            >
              导出 v1 银标池
            </button>
            <label>
              对应的 v1 快照
              <select
                aria-label="对应的 v1 快照"
                value={parent}
                onChange={(e) => base(e.target.value)}
              >
                {!parents.length && <option value="">请先导出 v1</option>}
                {parents.map((id) => (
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
            {result?.test_only && (
              <p className="danger">测试包 · 禁止用作科研金标</p>
            )}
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
        </div>
      </div>
    </main>
  );
}
