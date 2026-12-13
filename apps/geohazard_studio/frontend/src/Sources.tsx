import { useState } from "react";
import { api, labels } from "./api";
import type { ToolProps } from "./StudioTools";
export function Sources({ config, notify, reload }: ToolProps) {
  const blank = {
    id: "",
    name: "",
    root: "",
    rgb_glob: "rgb/**/*",
    mask_pattern: "mask/{stem}.png",
    no_mask: false,
    split: "train",
    hazard_type: "landslide",
    region: "",
    evidence: "",
    reviewer: "",
    prefix: "",
    class_map: "{}",
    modalities: "{}",
    thresholds: "{}",
  };
  const [form, set] = useState(blank),
    [result, show] = useState<any>(),
    [busy, wait] = useState(false),
    [count, limit] = useState(20),
    [offset, start] = useState(0);
  function change(p: Partial<typeof blank>) {
    set({ ...form, ...p });
    show(undefined);
  }
  function input(k: keyof typeof blank, title: string, placeholder = "") {
    return (
      <label>
        {title}
        <input
          value={String(form[k])}
          placeholder={placeholder}
          onChange={(e) => change({ [k]: e.target.value })}
        />
      </label>
    );
  }
  function load(r: any) {
    set({
      ...blank,
      ...r,
      ...r.declaration,
      region: r.declaration?.region || "",
      modalities: JSON.stringify(r.modalities),
      class_map: JSON.stringify(r.class_map),
      thresholds: JSON.stringify(r.thresholds),
    });
    show(undefined);
  }
  async function act(action: string) {
    wait(true);
    try {
      const {
        id,
        name,
        root,
        split,
        hazard_type,
        no_mask,
        rgb_glob,
        mask_pattern,
        region,
        evidence,
        reviewer,
        prefix,
      } = form;
      const url = "/sources/" + id;
      if (action === "remove") {
        if (!confirm("移除登记？已导入的样本与原文件均保留。")) return;
        await api(url, "DELETE");
        set(blank);
        show(undefined);
        reload();
        notify("已移除登记");
        return;
      }
      const payload = {
        name,
        root,
        split,
        hazard_type,
        no_mask,
        rgb_glob,
        mask_pattern: no_mask ? "" : mask_pattern,
        class_map: no_mask ? {} : JSON.parse(form.class_map),
        modalities: JSON.parse(form.modalities),
        thresholds: JSON.parse(form.thresholds),
        declaration: region
          ? {
              source: name,
              split,
              region,
              evidence,
              reviewer,
              prefix,
              confirmed: true,
            }
          : null,
      };
      if (action === "preview") {
        show(await api("/sources/preview", "POST", payload));
        return;
      }
      const r = await api(id ? url : "/sources", id ? "PUT" : "POST", payload);
      load(r);
      reload();
      if (action === "save") {
        notify("已保存目录，批量任务中可以直接选择");
        return;
      }
      const res = await api(
        "/sources/" + r.id + "/import?count=" + count + "&offset=" + offset,
        "POST",
      );
      notify("新增 " + res.added + " 张，扫描 " + res.total + " 张");
      reload();
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="toolLayout">
      <section>
        <div className="row">
          <h3>已登记 · {config.sources.length}</h3>
          <button
            onClick={() => {
              set(blank);
              show(undefined);
            }}
          >
            新增目录
          </button>
        </div>
        {config.sources.map((item) => (
          <button
            className={"sourceItem " + (item.id === form.id ? "active" : "")}
            key={item.id}
            onClick={() => load(item)}
          >
            {item.name}
            <small>
              {labels[item.split]} · {config.hazards[item.hazard_type]?.name}
            </small>
          </button>
        ))}
        <p>
          支持本机可读目录。预检只统计匹配和坐标信息，入库时才检查图像质量。
        </p>
        <p>
          可用变量包括文件名 {"{name}"}、无扩展名的 {"{stem}"}、相对父目录{" "}
          {"{parent}"} 和相对路径 {"{rel}"}。
        </p>
      </section>
      <section>
        <h3>目录与配对规则</h3>
        <div className="fields">
          {input("name", "数据源名称", "例 · 河谷灾后调查")}
          {input("root", "本地根目录", "绝对路径")}
          {input("rgb_glob", "光学图像匹配规则")}
          {!form.no_mask && input("mask_pattern", "原始掩码配对规则")}
          <label>
            默认灾种
            <select
              value={form.hazard_type}
              onChange={(e) => change({ hazard_type: e.target.value })}
            >
              {Object.values(config.hazards).map((h) => (
                <option key={h.code} value={h.code}>
                  {h.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            数据划分
            <select
              value={form.split}
              onChange={(e) => change({ split: e.target.value })}
            >
              {["train", "val", "test"].map((k) => (
                <option key={k} value={k}>
                  {labels[k]}
                </option>
              ))}
            </select>
          </label>
        </div>
        <label className="inline">
          <input
            type="checkbox"
            checked={form.no_mask}
            onChange={(e) => change({ no_mask: e.target.checked })}
          />
          无原始掩码，后续生成候选
        </label>
        <details>
          <summary>多类别与辅助图层</summary>
          {!form.no_mask && (
            <label>
              像元值与灾种（留空对象即二值）
              <input
                aria-label="像元映射"
                value={form.class_map}
                onChange={(e) => change({ class_map: e.target.value })}
              />
              <small>{'例 {"1":"debris_flow","2":"talus_slope"}'}</small>
            </label>
          )}
          <label>
            辅助模态配对
            <input
              aria-label="辅助映射"
              value={form.modalities}
              onChange={(e) => change({ modalities: e.target.value })}
            />
            <small>
              {
                '例 {"DEM":"dem/{stem}.tif","Before":"before/{name}"}，也支持 InSAR、IR 和 valid。'
              }
            </small>
          </label>
        </details>
        <details>
          <summary>图像质检阈值与来源区域声明</summary>
          {input("thresholds", "本目录阈值")}
          <small>
            {
              '例 {"min_blur":40,"max_noise":0.24,"min_valid":0.5}。只影响新入库图像。'
            }
          </small>
          <div className="fields">
            {input("region", "确认来源区域（可选）")}
            {input("evidence", "核查依据")}
            {input("reviewer", "确认人")}
            {input("prefix", "适用文件前缀")}
          </div>
        </details>
        <div className="actions">
          <button disabled={busy} onClick={() => act("preview")}>
            预检预览
          </button>
          <button disabled={busy} onClick={() => act("save")}>
            保存登记
          </button>
          {form.id && (
            <button
              className="danger"
              disabled={busy}
              onClick={() => act("remove")}
            >
              移除登记
            </button>
          )}
        </div>
        {result && (
          <div className="preview">
            <b>
              图像 {result.images} · 匹配掩码 {result.masks} · 有坐标{" "}
              {result.crs} · 无法读取 {result.corrupted}
            </b>
            <pre>
              {Object.keys(result.modalities).length
                ? Object.entries(result.modalities)
                    .map(([k, n]) => k + " " + n)
                    .join(" · ")
                : "未配置辅助图层"}
              {"\n"}
              {result.examples
                .map((x: any) => Object.values(x).join(" → "))
                .join("\n")}
            </pre>
          </div>
        )}
        <div className="actions">
          <label>
            起始序号
            <input
              type="number"
              min="0"
              value={offset}
              onChange={(e) => start(+e.target.value)}
            />
          </label>
          <label>
            本次张数
            <input
              type="number"
              min="1"
              max="500"
              value={count}
              onChange={(e) => limit(+e.target.value)}
            />
          </label>
          <button
            disabled={busy}
            className="primary"
            onClick={() => act("import")}
          >
            {busy ? "处理中…" : "保存并导入"}
          </button>
        </div>
      </section>
    </div>
  );
}
