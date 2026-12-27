import { useState, useEffect } from "react";
import { ImagePlus, Table2, FolderInput, PackageOpen, X } from "lucide-react";
import {
  api,
  isPaidProvider,
  providerLabel,
  Notify,
  Settings,
} from "./api";

type Common = { notify: Notify; config: Settings };
type Meta = { source_ref: string; source_page: string; verified: boolean };
type Figure = Meta & {
  figure_id: string;
  asset_rel_path: string;
  modality: string;
  hazard_type: string;
  caption: string;
  visual_cues: string;
};
type Table = Meta & {
  table_id: string;
  title: string;
  markdown_table: string;
  table_image_rel_path: string;
};
type Card = {
  rule_id: string;
  title: string;
  rule_text: string;
  source_pdf: string;
  source_section_or_page: string;
  hazard_types: string[];
  figure_examples: Figure[];
  structured_tables: Table[];
  issues?: string[];
};
const asset = (path: string) =>
  "/api/" + path.replace("knowledge_assets/", "knowledge/assets/");
function Upload({
  kind,
  notify,
  receive,
}: {
  kind: string;
  notify: Notify;
  receive: (path: string) => void;
}) {
  const [busy, wait] = useState(false);
  async function add(file?: File) {
    if (!file || busy) return;
    wait(true);
    try {
      const form = new FormData();
      form.append("file", file);
      receive((await api("/knowledge/assets/" + kind, "POST", form)).path);
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <div
      className="dropArea"
      tabIndex={0}
      onPaste={(e) => {
        const file = e.clipboardData.files[0];
        if (file) {
          e.preventDefault();
          add(file);
        }
      }}
    >
      <label>
        <ImagePlus />
        {busy ? "归档中…" : kind === "figures" ? "上传图谱" : "上传表格截图"}
        <input
          type="file"
          accept="image/png,image/jpeg,image/webp"
          onChange={(e) => {
            add(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </label>
      <small>点击此区域后按 Ctrl+V 粘贴图片</small>
    </div>
  );
}
function SourceFields({
  value,
  change,
}: {
  value: Meta;
  change: (m: Partial<Meta>) => void;
}) {
  return (
    <>
      <div className="fields">
        <label>
          附件来源
          <input
            value={value.source_ref}
            onChange={(e) => change({ source_ref: e.target.value })}
          />
        </label>
        <label>
          页码或条款
          <input
            value={value.source_page}
            onChange={(e) => change({ source_page: e.target.value })}
          />
        </label>
      </div>
      <label className="inline">
        <input
          type="checkbox"
          checked={value.verified}
          onChange={(e) => change({ verified: e.target.checked })}
        />
        已对照原文核验此附件
      </label>
    </>
  );
}
function TablePreview({ text }: { text: string }) {
  const [data, set] = useState<any>();
  useEffect(() => {
    let active = true;
    set(undefined);
    const timer = setTimeout(() => {
      if (text.trim())
        api("/knowledge/tables/parse", "POST", { text })
          .then((r) => {
            if (active) set(r);
          })
          .catch((e) => {
            if (active) set({ error: String(e) });
          });
    }, 200);
    return () => {
      clearTimeout(timer);
      active = false;
    };
  }, [text]);
  if (!data) return null;
  if (data.error) return <small className="danger">{data.error}</small>;
  return (
    <>
      <div className="tableWrap">
        <table>
          <thead>
            <tr>
              {data.headers.map((k: string) => (
                <th key={k}>{k}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.rows_json
              .slice(0, 25)
              .map((r: Record<string, string>, i: number) => (
                <tr key={i}>
                  {data.headers.map((h: string) => (
                    <td key={h}>{r[h]}</td>
                  ))}
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <details>
        <summary>共 {data.rows_json.length} 行 · 查看结构与检索文字</summary>
        <p>{data.linearized_text}</p>
        <pre>{JSON.stringify(data.rows_json, null, 2)}</pre>
      </details>
    </>
  );
}
function TableEditor({
  table,
  change,
  config,
  notify,
}: Common & { table: Table; change: (t: Partial<Table>) => void }) {
  const visionProfiles = config.profiles || [];
  const [provider, choose] = useState(
      config.default_profile || visionProfiles[0]?.name || "bailian_qwen4_max",
    ),
    [busy, wait] = useState(false);
  const active = config.test_profile || config.providers[provider];
  const paid = isPaidProvider(config, provider);
  async function convert() {
    if (
      !config.test_profile &&
      paid &&
      !confirm(
        "将发送此截图和提示词至 " +
          providerLabel(config, provider) +
          " 并按额度计费，继续？",
      )
    )
      return;
    wait(true);
    try {
      const r = await api("/knowledge/tables/draft", "POST", {
        provider,
        confirm_upload: paid,
        path: table.table_image_rel_path,
        simulate: config.test_profile,
      });
      change({ markdown_table: r.markdown_table, verified: false });
      notify("已生成草稿，请逐项核对");
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <label>
        表格标题
        <input
          value={table.title}
          onChange={(e) => change({ title: e.target.value })}
        />
      </label>
      <Upload
        kind="tables"
        notify={notify}
        receive={(path) => change({ table_image_rel_path: path })}
      />
      {table.table_image_rel_path && (
        <>
          <img src={asset(table.table_image_rel_path)} alt="表格截图" />
          <div className="actions">
            <select
              aria-label="表格转录方式"
              value={provider}
              onChange={(e) => choose(e.target.value)}
            >
              {(visionProfiles.length
                ? visionProfiles.map((p) => p.name)
                : ["bailian_qwen4_max"]
              ).map((p) => (
                <option key={p} value={p}>
                  {providerLabel(config, p)}
                </option>
              ))}
            </select>
            <button disabled={!active || busy} onClick={convert}>
              {config.test_profile ? "模拟转表" : "截图转表草稿"}
            </button>
            <button onClick={() => change({ table_image_rel_path: "" })}>
              取消附图
            </button>
          </div>
          {!active && <small>服务未配置或已禁用，请粘贴表格文字。</small>}
        </>
      )}
      <label>
        Markdown 或 CSV
        <textarea
          rows={5}
          value={table.markdown_table}
          onChange={(e) => change({ markdown_table: e.target.value })}
        />
      </label>
      <TablePreview text={table.markdown_table} />
      <SourceFields value={table} change={change} />
    </>
  );
}
export function KnowledgeMedia({
  card,
  change,
  config,
  notify,
}: Common & { card: Card; change: (k: string, value: any) => void }) {
  const figs = card.figure_examples || [],
    tables = card.structured_tables || [];
  const meta = {
    source_ref: card.source_pdf || "",
    source_page: card.source_section_or_page || "",
    verified: false,
  };
  const hazards = Object.values(config.hazards);
  const codes = card.hazard_types || [];
  return (
    <div className="mediaEditor">
      <strong>适用灾种 · 留空表示通用</strong>
      <div className="options">
        {hazards.map((h) => (
          <label key={h.code} className="inline">
            <input
              type="checkbox"
              checked={codes.includes(h.code)}
              onChange={(e) =>
                change(
                  "hazard_types",
                  e.target.checked
                    ? [...codes, h.code]
                    : codes.filter((c) => c !== h.code),
                )
              }
            />
            {h.name}
          </label>
        ))}
      </div>
      <h3>
        <ImagePlus />
        图谱示例 · {figs.length}
      </h3>
      <Upload
        notify={notify}
        kind="figures"
        receive={(path) =>
          change("figure_examples", [
            ...figs,
            {
              ...meta,
              figure_id: crypto.randomUUID(),
              asset_rel_path: path,
              caption: "",
              visual_cues: "",
              modality: "RGB",
              hazard_type: codes[0] || "landslide",
            },
          ])
        }
      />
      {figs.map((f, i) => {
        function edit(patch: Partial<Figure>) {
          change(
            "figure_examples",
            figs.map((v) =>
              v === f ? { ...f, verified: false, ...patch } : v,
            ),
          );
        }
        return (
          <div key={f.figure_id} className="mediaCard">
            <img src={asset(f.asset_rel_path)} alt={f.caption || "图谱示例"} />
            <label>
              图注
              <input
                value={f.caption}
                onChange={(e) => edit({ caption: e.target.value })}
              />
            </label>
            <label>
              判读要点
              <textarea
                value={f.visual_cues}
                onChange={(e) => edit({ visual_cues: e.target.value })}
              />
            </label>
            <div className="fields">
              <label>
                图谱模态
                <select
                  value={f.modality}
                  onChange={(e) => edit({ modality: e.target.value })}
                >
                  {["RGB", "InSAR", "DEM", "schematic"].map((m) => (
                    <option value={m} key={m}>
                      {m === "schematic" ? "示意图" : m}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                图谱灾种
                <select
                  value={f.hazard_type}
                  onChange={(e) => edit({ hazard_type: e.target.value })}
                >
                  {hazards.map((h) => (
                    <option value={h.code} key={h.code}>
                      {h.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <SourceFields value={f} change={edit} />
            <button
              onClick={() =>
                change(
                  "figure_examples",
                  figs.filter((_, n) => n !== i),
                )
              }
            >
              移除此图
            </button>
          </div>
        );
      })}
      <h3>
        <Table2 />
        结构化表格 · {tables.length}
      </h3>
      {tables.map((t, i) => (
        <div className="mediaCard" key={t.table_id}>
          <TableEditor
            table={t}
            notify={notify}
            config={config}
            change={(patch) =>
              change(
                "structured_tables",
                tables.map((v) =>
                  v === t ? { ...v, verified: false, ...patch } : v,
                ),
              )
            }
          />
          <button
            onClick={() =>
              change(
                "structured_tables",
                tables.filter((_, n) => n !== i),
              )
            }
          >
            移除此表
          </button>
        </div>
      ))}
      <button
        onClick={() =>
          change("structured_tables", [
            ...tables,
            {
              ...meta,
              title: "",
              markdown_table: "",
              table_id: crypto.randomUUID(),
              table_image_rel_path: "",
            },
          ])
        }
      >
        添加表格
      </button>
    </div>
  );
}

export function KnowledgePublish({ notify }: { notify: Notify }) {
  const [result, set] = useState<any>(),
    [busy, wait] = useState(false);
  async function pack(tier: string) {
    wait(true);
    set(undefined);
    try {
      set(await api("/knowledge/packs?pack_tier=" + tier, "POST"));
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <section>
      <h3>
        <PackageOpen />
        多模态知识包
      </h3>
      <p>正式包仅收录已核验内容。预览包包含待审条目，禁止用于正式实验。</p>
      <button disabled={busy} onClick={() => pack("preview")}>
        导出预览知识包
      </button>
      <button
        disabled={busy}
        className="primary"
        onClick={() => pack("official")}
      >
        导出正式知识包
      </button>
      {result && (
        <div className="mediaEditor">
          <b>
            {result.pack_tier} · {result.chunks} 条知识
          </b>
          <small>
            纯文 {result.text_only} · 含图 {result.with_figures} · 含表{" "}
            {result.with_tables} · 案例 {result.cases} · 图片 {result.assets} ·
            拦截案例 {Object.keys(result.leakage.excluded).length}
          </small>
          <a className="download" href={result.download}>
            下载{result.pack_tier === "official" ? "正式包" : "预览包"}
            {result.test_only ? " · 仅供测试" : ""}
          </a>
        </div>
      )}
    </section>
  );
}

export function DirectoryImport({
  config,
  notify,
  done,
}: Common & { done: (id: string) => void }) {
  const [opened, toggle] = useState(false),
    [directory, path] = useState(""),
    [source_pdf, source] = useState(""),
    [hazard_type, hazard] = useState("landslide");
  const [items, list] = useState<(Card & { chosen?: boolean })[]>([]),
    [busy, wait] = useState(false);
  async function act(save: boolean) {
    wait(true);
    try {
      if (!save) {
        const drafts = await api("/knowledge/import/preview", "POST", {
          directory,
          source_pdf,
          hazard_type,
        });
        list(drafts);
        if (!drafts.length) notify("未找到可用 Markdown 章节", true);
      } else {
        const r = await api(
          "/knowledge/import/confirm",
          "POST",
          items
            .filter((i) => i.chosen)
            .map(({ chosen, issues, ...rest }) => rest),
        );
        toggle(false);
        list([]);
        done(r.ids[0]);
        notify("已收录 " + r.added + " 条待核验规则");
      }
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <button onClick={() => toggle(true)}>
        <FolderInput />
        导入 MinerU Markdown 目录
      </button>
      {opened && (
        <div className="backdrop">
          <section
            className="bookDialog mediaEditor"
            role="dialog"
            aria-label="导入离线知识"
          >
            <div className="row">
              <h3>导入 MinerU / Docling 解析目录</h3>
              <button aria-label="关闭目录导入" onClick={() => toggle(false)}>
                <X />
              </button>
            </div>
            <label>
              本地 Markdown 目录
              <input
                value={directory}
                onChange={(e) => {
                  path(e.target.value);
                  list([]);
                }}
              />
            </label>
            <div className="fields">
              <label>
                来源 PDF
                <input
                  placeholder="默认使用同名 PDF"
                  value={source_pdf}
                  onChange={(e) => {
                    source(e.target.value);
                    list([]);
                  }}
                />
              </label>
              <label>
                默认灾种
                <select
                  value={hazard_type}
                  onChange={(e) => {
                    hazard(e.target.value);
                    list([]);
                  }}
                >
                  {Object.values(config.hazards).map((h) => (
                    <option key={h.code} value={h.code}>
                      {h.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <button disabled={busy || !directory} onClick={() => act(false)}>
              扫描章节与图表
            </button>
            {items.map((r, i) => {
              const patch = (v: Partial<typeof r>) =>
                list(items.map((x) => (x === r ? { ...r, ...v } : x)));
              return (
                <div className="mediaCard" key={i}>
                  <label className="inline">
                    <input
                      type="checkbox"
                      checked={!!r.chosen}
                      onChange={(e) => patch({ chosen: e.target.checked })}
                    />
                    {r.title}
                  </label>
                  {r.issues?.map((m, j) => (
                    <span className="danger" key={j}>
                      {m}
                    </span>
                  ))}
                  <div className="fields">
                    <label>
                      编号
                      <input
                        value={r.rule_id}
                        onChange={(e) => patch({ rule_id: e.target.value })}
                      />
                    </label>
                    <label>
                      页码或条款
                      <input
                        value={r.source_section_or_page}
                        onChange={(e) =>
                          patch({ source_section_or_page: e.target.value })
                        }
                      />
                    </label>
                  </div>
                  <textarea
                    aria-label="章节正文"
                    value={r.rule_text}
                    onChange={(e) => patch({ rule_text: e.target.value })}
                  />
                  {r.figure_examples.map((f) => (
                    <img
                      loading="lazy"
                      alt={f.caption}
                      key={f.figure_id}
                      src={asset(f.asset_rel_path)}
                    />
                  ))}
                  {r.structured_tables.map((t) => (
                    <TablePreview key={t.table_id} text={t.markdown_table} />
                  ))}
                </div>
              );
            })}
            <button
              className="primary"
              disabled={busy || !items.some((i) => i.chosen)}
              onClick={() => act(true)}
            >
              收录勾选章节为待审规则
            </button>
          </section>
        </div>
      )}
    </>
  );
}
