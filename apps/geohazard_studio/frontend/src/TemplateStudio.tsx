import { useState, useEffect, useRef } from "react";
import { api, Hazard } from "./api";
import type { ToolProps } from "./StudioTools";

const names: Record<string, string> = {
  local_visual_obs: "本地视觉观察",
  deepseek_synthesis: "旧配方 · DeepSeek 文字合成",
  cloud_vlm_direct: "DeepSeek 看图",
  t1_t4_qa: "T1 至 T4 问答",
  t5_report: "T5 规范报告",
};
export function TemplateStudio({ config, notify, reload }: ToolProps) {
  const [code, pick] = useState("landslide"),
    [phase, choose] = useState("local_visual_obs"),
    [library, load] = useState<any>(),
    [text, edit] = useState(""),
    [custom, set] = useState<Hazard>(),
    [create, add] = useState(false);
  const area = useRef<HTMLTextAreaElement>(null);
  const item = library?.items[code]?.[phase];
  const hazard = config.hazards[code];
  async function fetchTemplates() {
    try {
      load(await api("/templates"));
    } catch (e) {
      notify(String(e), true);
    }
  }
  useEffect(() => {
    fetchTemplates();
  }, []);
  useEffect(() => {
    edit(item?.body || "");
  }, [item, phase, code]);
  function safe() {
    return !item || text === item.body || confirm("放弃尚未保存的模板文字？");
  }
  async function save(method: string, file?: File) {
    try {
      if (
        method === "DELETE" &&
        !confirm("恢复当前环节的默认引导？已有标注将保留。")
      )
        return;
      const url = "/templates/" + code + "/" + phase;
      if (file)
        await api("/templates/import", "POST", JSON.parse(await file.text()));
      else
        await api(url, method, method === "PUT" ? { body: text } : undefined);
      await fetchTemplates();
      notify("模板已更新，既有标注保持不变");
    } catch (e) {
      notify(String(e), true);
    }
  }
  function insert(key: string) {
    const el = area.current!;
    const token = "{{" + key + "}}",
      pos = el.selectionStart;
    edit(text.slice(0, pos) + token + text.slice(el.selectionEnd));
    requestAnimationFrame(() => {
      el.focus();
      el.setSelectionRange(pos + token.length, pos + token.length);
    });
  }
  const values: Record<string, string> = {
    hazard_name: hazard?.name || "待判读灾种",
    modalities: "RGB",
    atomic_facts: "已标注 2 处，未提供地形和形变",
    instance_summary: "1、2",
    rag_rules: "无适用条款",
  };
  async function saveHazard() {
    if (!custom) return;
    try {
      await api(
        create ? "/hazards" : "/hazards/" + code,
        create ? "POST" : "PUT",
        custom,
      );
      reload();
      await fetchTemplates();
      pick(custom.code);
      set(undefined);
      notify("已保存灾种");
    } catch (e) {
      notify(String(e), true);
    }
  }
  return (
    <div className="toolLayout">
      <section>
        <div className="row">
          <h3>灾种字典</h3>
          <button
            onClick={() => {
              if (safe()) {
                add(true);
                set({
                  code: "",
                  name: "",
                  english: "",
                  group: "generic",
                  color: "#ec4899",
                });
              }
            }}
          >
            新增灾种
          </button>
        </div>
        {["generic", ...Object.keys(config.hazards)].map((k) => (
          <button
            key={k}
            className={"sourceItem " + (k === code ? "active" : "")}
            onClick={() => {
              if (safe()) {
                pick(k);
                set(undefined);
              }
            }}
          >
            <span>
              <i
                style={{
                  background: config.hazards[k]?.color || "var(--muted)",
                }}
              />{" "}
              {config.hazards[k]?.name || "通用引导"}
            </span>
          </button>
        ))}
        {hazard && (
          <button
            onClick={() => {
              add(false);
              set(hazard);
            }}
          >
            编辑当前灾种
          </button>
        )}
        {custom && (
          <>
            <label>
              唯一编号
              <input
                disabled={!create}
                value={custom.code}
                onChange={(e) => set({ ...custom, code: e.target.value })}
              />
            </label>
            <label>
              中文名
              <input
                value={custom.name}
                onChange={(e) => set({ ...custom, name: e.target.value })}
              />
            </label>
            <label>
              英文名
              <input
                value={custom.english}
                onChange={(e) => set({ ...custom, english: e.target.value })}
              />
            </label>
            <label>
              轮廓颜色
              <input
                type="color"
                value={custom.color}
                onChange={(e) => set({ ...custom, color: e.target.value })}
              />
            </label>
            <label>
              默认提示词组
              <select
                value={custom.group}
                onChange={(e) => set({ ...custom, group: e.target.value })}
              >
                <option value="generic">通用</option>
                {Object.values(config.hazards).map((h) => (
                  <option key={h.code} value={h.code}>
                    {h.name}
                  </option>
                ))}
              </select>
            </label>
            <button className="primary" onClick={saveHazard}>
              保存灾种
            </button>
          </>
        )}
      </section>
      <section>
        <div className="row">
          <h3>
            {hazard?.name || "通用"} · {hazard?.english || "Fallback"}
          </h3>
          <select
            aria-label="生成环节"
            value={phase}
            onChange={(e) => {
              if (safe()) choose(e.target.value);
            }}
          >
            {Object.entries(names).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </div>
        {item && (
          <>
            <small>
              {item.id} · 第 {item.version} 版 ·{" "}
              {item.custom ? "自定义" : "出厂默认"}
            </small>
            <label>
              业务引导 · 可编辑
              <textarea
                aria-label="业务引导"
                rows={6}
                value={text}
                ref={area}
                onChange={(e) => edit(e.target.value)}
              />
            </label>
            <div className="actions chips">
              {library.variables.map((k: string) => (
                <button key={k} onClick={() => insert(k)}>
                  {"{{" + k + "}}"}
                </button>
              ))}
            </div>
            <div className="preview">
              <b>实时预览 · 纯光学示例</b>
              <p>
                {text.replace(
                  /{{\s*(\w+)\s*}}/g,
                  (_, k) => values[k] || "［未知变量］",
                )}
              </p>
            </div>
            <div className="guard">
              <b>系统护栏 · 只读</b>
              <p>
                {library.guard}
                {library.format}
              </p>
              {phase === "local_visual_obs" && (
                <p>双模型的观察环节改用以下格式。{library.observation}</p>
              )}
            </div>
            <div className="actions">
              <button
                disabled={text === item.body}
                className="primary"
                onClick={() => save("PUT")}
              >
                保存模板
              </button>
              <button onClick={() => save("DELETE")}>恢复出厂默认</button>
              <a
                className="button"
                href="/api/templates/export"
                download="prompt_templates.json"
              >
                导出模板
              </a>
              <label className="button">
                导入模板
                <input
                  hidden
                  type="file"
                  accept=".json"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file && safe()) save("POST", file);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>
            <small>
              模板变更后，可在样本库筛选使用旧模板的记录，逐条决定是否重新生成。
            </small>
          </>
        )}
      </section>
    </div>
  );
}
