import { IntakePreview } from "./IntakePreview";
import { useEffect, useState } from "react";
import { api, labels } from "./api";
import type { ToolProps } from "./StudioTools";
import {
  FreshSplitNotice,
  initialRange,
  ImportRange,
  Preview,
  PreviewSummary,
  sourceSplit,
  importRegistered,
  canImport,
  splits,
} from "./SourceImport";
export function Sources({
  config,
  notify,
  reload,
  imported,
  editId,
}: ToolProps) {
  const blank = {
    id: "",
    name: "",
    root: "",
    rgb_glob: "rgb/**/*",
    mask_pattern: "mask/{stem}.png",
    no_mask: false,
    split: "train",
    split_mode: "uniform",
    split_manifest: "",
    review_manifest: "",
    ratios: [80, 10, 10],
    preserve_train: true,
    seed: 42,
    hazard_type: "landslide",
    region: "",
    evidence: "",
    declaredBy: "",
    attested: false,
    originalBasis: "",
    prefix: "",
    class_map: "{}",
    modalities: "{}",
    thresholds: "{}",
  };
  const scopeFields = [
    "name",
    "root",
    "split",
    "split_mode",
    "rgb_glob",
    "split_manifest",
    "review_manifest",
    "ratios",
    "seed",
    "preserve_train",
  ] as const;
  function declarationBasis(
    data: typeof blank,
    region: string,
    evidence: string,
    prefix: string,
  ) {
    return JSON.stringify([
      ...scopeFields.map((k) => data[k]),
      region,
      evidence,
      prefix,
    ]);
  }
  const [form, set] = useState(blank),
    [result, show] = useState<Preview>(),
    [busy, wait] = useState(false),
    [range, setRange] = useState(initialRange);
  useEffect(() => {
    if (editId)
      api("/sources/" + editId)
        .then(load)
        .catch((e) => notify(String(e), true));
  }, [editId]);
  const [dirty, markDirty] = useState(false);
  function change(p: Partial<typeof blank>) {
    markDirty(true);
    const basisChanged = [...scopeFields, "region", "evidence", "prefix"].some(
      (k) => k in p,
    );
    set({ ...form, ...p, ...(basisChanged ? { attested: false } : {}) });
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
    markDirty(false);
    setRange(initialRange);
    set({
      ...blank,
      ...r,
      declaredBy: r.declaration?.reviewer || "",
      originalBasis: r.declaration
        ? declarationBasis(
            r,
            r.declaration.region,
            r.declaration.evidence,
            r.declaration.prefix,
          )
        : "",
      evidence: r.declaration?.evidence || "",
      prefix: r.declaration?.prefix || "",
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
      const unchanged =
        form.originalBasis === declarationBasis(form, region, evidence, prefix);
      if (
        action !== "preview" &&
        !unchanged &&
        (region || evidence || prefix || form.originalBasis || form.attested) &&
        !form.attested
      )
        throw new Error("请核实来源区域及隔离证明后明确确认声明变更");
      if (form.attested && region && !evidence.trim())
        throw new Error("请填写隔离证明依据");
      if (
        form.attested &&
        !region.trim() &&
        (!form.originalBasis || evidence.trim() || prefix.trim())
      )
        throw new Error("请填写来源区域");
      const payload = {
        name,
        root,
        split,
        hazard_type,
        split_mode: form.split_mode,
        split_manifest:
          form.split_mode === "uniform" ? "" : form.split_manifest,
        review_manifest: form.review_manifest,
        ratios: form.ratios,
        seed: form.seed,
        preserve_train: form.preserve_train,
        no_mask,
        rgb_glob,
        mask_pattern: no_mask ? "" : mask_pattern,
        class_map: no_mask ? {} : JSON.parse(form.class_map),
        modalities: JSON.parse(form.modalities),
        thresholds: JSON.parse(form.thresholds),
        declaration:
          (unchanged || form.attested) && region
            ? {
                source: name,
                split,
                region,
                evidence,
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
        notify(
          "已保存登记。可在样本库的导入数据或批量任务中选择，尚未导入图像。",
        );
        return;
      }
      if (result) imported(await importRegistered(r.id, range, result));
    } catch (e) {
      show(undefined);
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
            disabled={busy}
            onClick={() => {
              set(blank);
              setRange(initialRange);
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
            disabled={busy}
            onClick={() => load(item)}
          >
            {item.name}
            <small>
              {sourceSplit(item)} · {config.hazards[item.hazard_type]?.name}
            </small>
          </button>
        ))}
        <p>
          预检只读，保存登记只保存规则。确认导入后，样本才会进入样本库和隔离审核区。
        </p>
        <p>
          可用变量包括文件名 {"{name}"}、无扩展名的 {"{stem}"}、相对父目录{" "}
          {"{parent}"} 和相对路径 {"{rel}"}。
        </p>
      </section>
      <section>
        <h3>目录与配对规则</h3>
        <fieldset disabled={busy} className="sourceForm">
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
              划分方式
              <select
                aria-label="划分方式"
                value={form.split_mode}
                onChange={(e) => change({ split_mode: e.target.value })}
              >
                <option value="uniform">统一划分</option>
                <option value="manifest">沿用划分清单</option>
                <option value="ratio">按比例划分</option>
              </select>
            </label>
            {form.split_mode === "uniform" && (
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
            )}
          </div>
          {form.split_mode === "ratio" && (
            <>
              <label>
                划分用途
                <select
                  aria-label="划分用途"
                  value={form.preserve_train ? "keep" : "fresh"}
                  onChange={(e) =>
                    change({ preserve_train: e.target.value === "keep" })
                  }
                >
                  <option value="keep">保留已知训练样本，再分配剩余图像</option>
                  <option value="fresh">从头划分，忽略原清单的分组</option>
                </select>
              </label>
              {!form.preserve_train && <FreshSplitNotice />}
              <div className="actions">
                {splits.map((k, i) => (
                  <label key={k}>
                    {labels[k]}比例（%）
                    <input
                      type="number"
                      min={0}
                      max={100}
                      step="any"
                      value={form.ratios[i]}
                      onChange={(e) =>
                        change({
                          ratios: form.ratios.map((v, n) =>
                            n === i ? +e.target.value : v,
                          ),
                        })
                      }
                    />
                  </label>
                ))}
                <label>
                  随机种子
                  <input
                    type="number"
                    value={form.seed}
                    onChange={(e) => change({ seed: +e.target.value })}
                  />
                </label>
                <b
                  className={
                    Math.abs(form.ratios.reduce((a, b) => a + b) - 100) < 1e-8
                      ? ""
                      : "danger"
                  }
                >
                  合计 {Number(form.ratios.reduce((a, b) => a + b).toFixed(6))}%
                </b>
              </div>
              <small>
                以整目录原图为分母，含历史待复核。已固定的图像不会移动，实际占比以预检为准。
              </small>
            </>
          )}
          {form.split_mode !== "uniform" && (
            <label>
              划分清单{form.split_mode === "ratio" && "（可选）"}
              <textarea
                rows={2}
                value={form.split_manifest}
                onChange={(e) => change({ split_manifest: e.target.value })}
                placeholder="包含 train、val、test 清单的目录，或每行一个 JSONL / TXT 文件路径"
              />
            </label>
          )}
          {input(
            "review_manifest",
            "历史待复核清单（可选）",
            "待复核目录或 review_queue.jsonl，命中后先进入隔离审核区",
          )}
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
              {form.split_mode !== "uniform" && (
                <label>
                  区域声明仅适用
                  <select
                    aria-label="区域声明划分"
                    value={form.split}
                    onChange={(e) => change({ split: e.target.value })}
                  >
                    {splits.map((k) => (
                      <option key={k} value={k}>
                        {labels[k]}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {input("region", "确认来源区域（可选）")}
              {input("evidence", "核查依据")}
              {form.declaredBy && <small>原声明人 · {form.declaredBy}</small>}
              {input("prefix", "适用文件前缀")}
            </div>
            <label className="inline">
              <input
                type="checkbox"
                checked={form.attested}
                onChange={(e) => change({ attested: e.target.checked })}
              />
              {form.originalBasis && !form.region
                ? "确认移除此登记的区域声明"
                : "确认已核实来源区域、适用范围和隔离证明"}
            </label>
            <small>
              仅用于后续导入。已入库图片的声明请在空间与研判中单独核实。
            </small>
          </details>
        </fieldset>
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
        {form.id && !dirty && (
          <IntakePreview
            key={form.id}
            id={form.id}
            busy={busy}
            wait={wait}
            notify={notify}
            imported={imported}
          />
        )}
        {result && <PreviewSummary result={result} />}
        <ImportRange value={range} change={setRange} preview={result} />
        <button
          disabled={busy || !canImport(result, range)}
          className="primary"
          onClick={() => act("import")}
        >
          {busy ? "处理中…" : result ? "保存并导入" : "请先预检"}
        </button>
      </section>
    </div>
  );
}
