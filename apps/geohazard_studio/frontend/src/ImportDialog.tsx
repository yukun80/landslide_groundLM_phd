import { useState, useEffect } from "react";
import { ArrowRight, X } from "lucide-react";
import { api, Notify, Settings } from "./api";
import {
  SourceOptions,
  DirectorySummary,
  Preview,
  PreviewSummary,
  canImport,
  ImportRange,
  initialRange,
  importRegistered,
  Receipt,
} from "./SourceImport";

export function ImportDialog({
  config,
  notify,
  close,
  manage,
  imported,
  refresh,
}: {
  config: Settings;
  notify: Notify;
  close: () => void;
  manage: (id: string) => void;
  imported: (r: Receipt) => void;
  refresh: () => void;
}) {
  const [sources, setSources] = useState<Settings["sources"]>();
  const [adapter, setAdapter] = useState("");
  const [busy, wait] = useState(false);
  const [error, message] = useState("");
  const [preview, show] = useState<Preview>();
  const [range, setRange] = useState(initialRange);
  const item = sources?.find((s) => s.id === adapter);
  useEffect(() => {
    let active = true;
    api<Settings["sources"]>("/sources")
      .then((list) => {
        if (active) {
          setSources(list);
          setAdapter(
            list[0]?.id || config.adapters.find((k) => k !== "demo") || "demo",
          );
        }
      })
      .catch((e) => {
        if (active) message(String(e));
      });
    return () => {
      active = false;
    };
  }, []);
  async function inspect() {
    wait(true);
    message("");
    show(undefined);
    try {
      const next = await api("/sources/" + adapter + "/preview", "POST");
      setSources((prev) =>
        prev?.map((s) => (s.id === adapter ? next.directory : s)),
      );
      show(next);
    } catch (e) {
      message(String(e));
    } finally {
      wait(false);
    }
  }
  async function submit(form: HTMLFormElement) {
    if (!adapter || busy) return;
    wait(true);
    message("");
    try {
      if (item) {
        if (preview && canImport(preview, range))
          imported(await importRegistered(item.id, range, preview));
        return;
      }
      const res = await api(
        "/datasets/import",
        "POST",
        Object.fromEntries(new FormData(form)),
      );
      refresh();
      close();
      notify(
        "已新增 " + res.added + " 例 · 跳过重复记录 " + (res.total - res.added),
      );
    } catch (e) {
      show(undefined);
      message(String(e));
    } finally {
      wait(false);
    }
  }
  return (
    <div className="backdrop">
      <form
        className="modal tools importDialog"
        role="dialog"
        aria-label="导入数据"
        onSubmit={(e) => {
          e.preventDefault();
          submit(e.currentTarget);
        }}
      >
        <div className="row">
          <h2>导入数据</h2>
          <button
            type="button"
            aria-label="关闭导入"
            disabled={busy}
            onClick={close}
          >
            <X />
          </button>
        </div>
        <div className="actions">
          <label>
            数据来源
            <select
              aria-label="数据来源"
              name="source"
              disabled={busy || !sources}
              value={adapter}
              onChange={(e) => {
                setAdapter(e.target.value);
                setRange(initialRange);
                show(undefined);
                message("");
              }}
            >
              {sources ? (
                <SourceOptions sources={sources} adapters={config.adapters} />
              ) : (
                <option>读取登记中…</option>
              )}
            </select>
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={() => manage(item?.id || "")}
          >
            {item ? "编辑登记" : "登记任意本地目录"}
          </button>
        </div>
        {error && (
          <div role="alert" className="danger">
            {error}
          </div>
        )}
        {item ? (
          <>
            <DirectorySummary item={item} config={config} />
            {(!item.split_mode || item.split_mode === "uniform") &&
              (!preview || !preview.frozen) && (
                <div className="note">
                  当前采用统一划分。如需沿用清单或设置比例，请先点“编辑登记”。试导也会固定整目录的归属。
                </div>
              )}
            <button type="button" onClick={inspect} disabled={busy}>
              预检预览
            </button>
            {preview && <PreviewSummary result={preview} />}
            <ImportRange value={range} change={setRange} preview={preview} />
          </>
        ) : (
          adapter && (
            <div className="builtinFields" key={adapter}>
              {adapter === "demo" ? (
                <div className="note">
                  GDCLD 纯光学、多源滑坡及 GVLM 灾前灾后各 4
                  例。仅使用本机文件。
                </div>
              ) : (
                <>
                  <label>
                    本地目录（.env）
                    <code>
                      {config?.roots[
                        config.adapter_roots[adapter] || "IMPORT_ROOT"
                      ] || "尚未设置 IMPORT_ROOT"}
                    </code>
                  </label>
                  {["GeoTIFF", "LabelMe", "COCO", "GVLM"].includes(adapter) && (
                    <label>
                      清单或标注文件
                      <input
                        name="index"
                        placeholder={
                          adapter === "GVLM"
                            ? "留空使用四个预设区域"
                            : "相对目录内的文件名，如 sample.json"
                        }
                        required={adapter !== "GVLM"}
                      />
                    </label>
                  )}
                  <div className="row">
                    {adapter !== "GVLM" && (
                      <label>
                        划分
                        <select name="split">
                          <option value="train">训练</option>
                          <option value="val">验证</option>
                          {adapter !== "mm-dataset" && (
                            <option value="test">测试</option>
                          )}
                        </select>
                      </label>
                    )}
                    <label>
                      起始序号
                      <input
                        type="number"
                        defaultValue="0"
                        min="0"
                        name="offset"
                      />
                    </label>
                    <label>
                      读取数量
                      <input
                        type="number"
                        name="count"
                        min="1"
                        max="20"
                        defaultValue="4"
                      />
                    </label>
                  </div>
                </>
              )}
              <label>
                最小实例面积（像素）
                <input
                  type="number"
                  name="minimum_area_px"
                  defaultValue="1"
                  min="1"
                />
              </label>
            </div>
          )
        )}
        <button
          className="primary"
          disabled={busy || !adapter || (!!item && !canImport(preview, range))}
        >
          {busy ? "正在处理…" : item && !preview ? "请先预检" : "确认导入"}
          <ArrowRight />
        </button>
      </form>
    </div>
  );
}
