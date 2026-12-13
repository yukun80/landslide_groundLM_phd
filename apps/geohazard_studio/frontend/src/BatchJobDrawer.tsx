import { useEffect, useState } from "react";
import { Layers, Plus, Trash2, X, Play, Pause, RotateCcw } from "lucide-react";
import { api, providers, Settings, Notify } from "./api";
import { CohortOptions } from "./Cohorts";
const states: Record<string, string> = {
  queued: "等待中",
  running: "运行中",
  paused: "已暂停",
  budget_stop: "额度已用尽",
  partial: "有失败项",
  completed: "已完成",
  interrupted: "已中断",
};
const defaults = {
  source: "",
  source_id: "",
  hazard_type: "",
  split: "train",
  root: "",
  enable_osm: false,
  auto_replace_low_quality: false,
  mask_policy: "candidate",
  count: 4,
  offset: 0,
  index: "",
};
export function BatchJobDrawer({
  config,
  notify,
  close,
}: {
  config: Settings;
  notify: Notify;
  close: () => void;
}) {
  const adapters = config.adapters.filter((k) => k !== "demo");
  const initial = {
    ...defaults,
    source: adapters[0],
    mask_policy: config.test_profile ? "candidate" : "keep",
  };
  const [list, set] = useState([{ ...initial }]);
  const [pauseBeforeText, switchStage] = useState(false);
  const [mode, choose] = useState(
    config.test_profile || config.providers.qwen_deepseek
      ? "qwen_deepseek"
      : "local",
  );
  const [limit, cap] = useState(24),
    [budget, allow] = useState(0),
    [simulate, mock] = useState(config.test_profile);
  const [jobs, show] = useState<{ id: string; state: string }[]>([]),
    [id, pick] = useState(""),
    [job, display] = useState<any>(),
    [busy, wait] = useState(false);
  const [text, load] = useState(""),
    [custom, toggle] = useState(false);
  const [scope, setScope] = useState("datasets"),
    [cid, chooseCohort] = useState(""),
    [only, quality] = useState(false);
  const directories = scope === "datasets",
    check = scope === "check";
  const formatted = JSON.stringify(
    {
      datasets: directories ? list : [],
      scope_mode: check ? "datasets" : scope,
      catalog_only: check || (directories && only),
      cohort_id: scope === "cohort" ? cid : "",
      options:
        directories || check
          ? {}
          : {
              enable_osm: list[0].enable_osm,
              mask_policy: list[0].mask_policy,
              auto_replace_low_quality: list[0].auto_replace_low_quality,
            },
      provider: mode,
      max_samples: directories ? limit : undefined,
      max_paid_calls: budget,
      pause_before_text: pauseBeforeText,
      simulate,
    },
    null,
    2,
  );
  function update(i: number, v: Partial<typeof defaults>) {
    set(list.map((d, n) => (n === i ? { ...d, ...v } : d)));
  }
  useEffect(() => {
    api("/jobs")
      .then((r) => {
        show(r);
        if (r.length) pick(r[0].id);
      })
      .catch((e) => notify(String(e), true));
  }, []);
  useEffect(() => {
    if (!id) return;
    let active = true;
    const poll = () =>
      api("/jobs/" + id)
        .then((r) => {
          if (active) display(r);
        })
        .catch((e) => notify(String(e), true));
    poll();
    const handle = setInterval(poll, 1300);
    return () => {
      active = false;
      clearInterval(handle);
    };
  }, [id]);
  async function send(action: string) {
    wait(true);
    try {
      if (
        !action &&
        !config.offline &&
        !confirm("将按当前配方及预算调用所选服务，确认启动？")
      )
        return;
      const r = await api(
        action ? "/jobs/" + id + "/" + action : "/jobs",
        "POST",
        action ? undefined : { recipe: custom ? text : formatted },
      );
      display(r);
      pick(r.id);
      show(await api("/jobs"));
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait(false);
    }
  }
  return (
    <div className="backdrop drawer">
      <div className="drawerBody">
        <div className="row">
          <h2>
            <Layers size={20} /> 多路径批量任务
          </h2>
          <button title="关闭批量任务" onClick={close}>
            <X />
          </button>
        </div>
        <div className="drawerContent">
          {jobs.length > 0 && (
            <section>
              <div className="row">
                <h3>任务进度</h3>
                <select
                  aria-label="任务编号"
                  value={id}
                  onChange={(e) => pick(e.target.value)}
                >
                  {jobs.map((j) => (
                    <option key={j.id}>{j.id}</option>
                  ))}
                </select>
              </div>
              {job && (
                <>
                  <div className="row">
                    <b>{states[job.state]}</b>
                    <span>
                      {job.done} / {job.total} 例 · 付费调用 {job.spent} /{" "}
                      {job.recipe.max_paid_calls}
                    </span>
                  </div>
                  <div className="track">
                    <div
                      style={{ width: (job.done * 100) / job.total + "%" }}
                    />
                  </div>
                  <div className="row stages">
                    {["入库质检", "候选精修", "空间统计", "文字生成"].map(
                      (label, i) => (
                        <small key={label}>
                          {label} ·{" "}
                          {Object.entries(job.progress).reduce(
                            (sum, [k, v]) => sum + (+k > i ? Number(v) : 0),
                            0,
                          )}
                        </small>
                      ),
                    )}
                  </div>
                  {job.outcomes && (
                    <div className="preview">
                      已复用 {job.skipped_already_completed} 张 · 新处理{" "}
                      {job.processed} 张 · 仅质检 {job.outcomes.cataloged || 0}{" "}
                      张 · 待处理 {job.outcomes.pending_review || 0} 张 · 已拦截{" "}
                      {(job.outcomes.blocked || 0) +
                        (job.outcomes.conflict || 0)}{" "}
                      张
                    </div>
                  )}
                  {job.note && <p className="danger">{job.note}</p>}
                  {job.state === "budget_stop" && (
                    <button
                      disabled={busy || config.offline}
                      onClick={() => {
                        const value = prompt(
                          "请输入新的付费调用总上限，包含已用次数",
                          String(job.recipe.max_paid_calls),
                        );
                        if (
                          value &&
                          /^[0-9]+$/.test(value) &&
                          +value > job.spent &&
                          confirm("确认使用新上限 " + value + " 次并继续？")
                        )
                          send("resume?max_paid_calls=" + value);
                      }}
                    >
                      调整付费上限并继续
                    </button>
                  )}
                  <div className="row">
                    <button
                      disabled={busy || job.state !== "running"}
                      onClick={() => send("pause")}
                    >
                      <Pause />
                      暂停
                    </button>
                    <button
                      disabled={busy || job.state === "completed"}
                      onClick={() => send("resume")}
                    >
                      <Play />
                      继续
                    </button>
                    <button
                      disabled={busy || !job.failed.length}
                      onClick={() => send("retry")}
                    >
                      <RotateCcw />
                      重试失败项
                    </button>
                  </div>
                  {job.failed.map((f: any) => (
                    <div key={f.seq} className="row note">
                      <span>
                        序号 {f.seq} · {f.error}
                      </span>
                      <button onClick={() => send("retry?seq=" + f.seq)}>
                        重试此项
                      </button>
                    </div>
                  ))}
                </>
              )}
            </section>
          )}
          <div className="row">
            <h3>新建任务</h3>
            <button
              onClick={() => {
                if (!custom && !text) load(formatted);
                toggle(!custom);
              }}
            >
              {custom ? "表单配方" : "YAML / JSON 配方"}
            </button>
          </div>
          {config.offline && (
            <div className="note">
              离线工作区 · 禁用云端和在线地图。模拟结果仅供软件测试。
            </div>
          )}
          {custom ? (
            <>
              <input
                aria-label="读取配方"
                type="file"
                accept=".yaml,.yml,.json"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (file) load(await file.text());
                }}
              />
              <textarea
                aria-label="批量配方"
                rows={15}
                value={text}
                onChange={(e) => load(e.target.value)}
              />
            </>
          ) : (
            <>
              <label>
                批处理范围
                <select
                  value={scope}
                  onChange={(e) => {
                    setScope(e.target.value);
                    load("");
                  }}
                >
                  <option value="datasets">扫描目录</option>
                  <option value="check">补查旧样本</option>
                  <option value="cohort">指定工作集</option>
                  <option value="all_active">全量补标</option>
                </select>
              </label>
              {directories && (
                <label className="inline">
                  <input
                    type="checkbox"
                    checked={only}
                    onChange={(e) => quality(e.target.checked)}
                  />
                  只入库质检，不调用模型
                </label>
              )}
              {scope === "cohort" && (
                <label>
                  批处理工作集
                  <select
                    value={cid}
                    onChange={(e) => chooseCohort(e.target.value)}
                  >
                    <option value="">请选择工作集</option>
                    <CohortOptions plans={config.cohorts} />
                  </select>
                </label>
              )}
              {!directories && !check && (
                <p>从现有样本库续标。跳过已有有效成果，付费上限单独生效。</p>
              )}
              {!check &&
                (directories ? list : [list[0]]).map((d, i) => (
                  <section key={i}>
                    {directories && (
                      <>
                        <div className="row">
                          <strong>数据源 {i + 1}</strong>
                          <select
                            aria-label="适配器"
                            value={d.source_id || d.source}
                            onChange={(e) => {
                              const source = config.sources.find(
                                (v) => v.id === e.target.value,
                              );
                              update(i, {
                                source: source ? "generic_dir" : e.target.value,
                                source_id: source?.id || "",
                                split:
                                  source?.split ||
                                  (e.target.value === "GVLM"
                                    ? "test"
                                    : "train"),
                                root: source?.root || "",
                                hazard_type: "",
                                index: "",
                              });
                            }}
                          >
                            {config.sources.map((r) => (
                              <option key={r.id} value={r.id}>
                                {r.name}
                              </option>
                            ))}
                            {adapters.map((k) => (
                              <option key={k}>{k}</option>
                            ))}
                          </select>
                          <select
                            aria-label="划分"
                            value={d.split}
                            disabled={!!d.source_id || d.source === "GVLM"}
                            onChange={(e) =>
                              update(i, { split: e.target.value })
                            }
                          >
                            <option>train</option>
                            <option>val</option>
                            <option>test</option>
                          </select>
                          <button
                            title="移除目录"
                            disabled={list.length === 1}
                            onClick={() => set(list.filter((_, n) => n !== i))}
                          >
                            <Trash2 />
                          </button>
                        </div>
                        <label>
                          灾种
                          <select
                            value={d.hazard_type}
                            onChange={(e) =>
                              update(i, { hazard_type: e.target.value })
                            }
                          >
                            <option value="">沿用数据源</option>
                            {Object.values(config.hazards).map((h) => (
                              <option key={h.code} value={h.code}>
                                {h.name}
                              </option>
                            ))}
                          </select>
                        </label>
                        <input
                          readOnly={!!d.source_id}
                          aria-label={"数据目录 " + (i + 1)}
                          value={d.root}
                          onChange={(e) => update(i, { root: e.target.value })}
                          placeholder={
                            config.roots[
                              config.adapter_roots[d.source] || "IMPORT_ROOT"
                            ] || "输入本地数据目录"
                          }
                        />
                        {!d.source_id && d.source !== "GVLM" && (
                          <input
                            aria-label="清单文件"
                            value={d.index}
                            placeholder="清单相对路径，内置数据源可留空"
                            onChange={(e) =>
                              update(i, { index: e.target.value })
                            }
                          />
                        )}
                      </>
                    )}
                    <div className="row">
                      {directories && (
                        <>
                          <label>
                            起始序号
                            <input
                              type="number"
                              min={0}
                              value={d.offset}
                              onChange={(e) =>
                                update(i, { offset: +e.target.value })
                              }
                            />
                          </label>
                          <label>
                            样本数量
                            <input
                              type="number"
                              min={1}
                              value={d.count}
                              onChange={(e) =>
                                update(i, { count: +e.target.value })
                              }
                            />
                          </label>
                        </>
                      )}
                      <label>
                        掩码策略
                        <select
                          value={d.mask_policy}
                          onChange={(e) =>
                            update(i, { mask_policy: e.target.value })
                          }
                        >
                          <option value="candidate">生成候选</option>
                          <option value="keep">保留现状</option>
                          <option value="required">必须有原标注</option>
                        </select>
                      </label>
                    </div>
                    <div className="row">
                      <label className="inline">
                        <input
                          type="checkbox"
                          checked={d.enable_osm}
                          onChange={(e) =>
                            update(i, { enable_osm: e.target.checked })
                          }
                        />
                        可选 OSM
                      </label>
                      <label className="inline">
                        <input
                          type="checkbox"
                          disabled={d.mask_policy !== "candidate"}
                          checked={d.auto_replace_low_quality}
                          onChange={(e) =>
                            update(i, {
                              auto_replace_low_quality: e.target.checked,
                            })
                          }
                        />
                        自动替换低分标注
                      </label>
                    </div>
                  </section>
                ))}
              {directories && (
                <button onClick={() => set([...list, initial])}>
                  <Plus />
                  添加目录
                </button>
              )}
              <label>
                文字生成方式
                <select value={mode} onChange={(e) => choose(e.target.value)}>
                  {Object.entries(providers).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <div className="row">
                {directories && (
                  <label>
                    总样本上限
                    <input
                      type="number"
                      value={limit}
                      min={1}
                      onChange={(e) => cap(+e.target.value)}
                    />
                  </label>
                )}
                <label>
                  付费调用上限
                  <input
                    type="number"
                    min={0}
                    value={budget}
                    disabled={config.offline || simulate}
                    onChange={(e) => allow(+e.target.value)}
                  />
                </label>
              </div>
              <label className="inline">
                <input
                  type="checkbox"
                  checked={pauseBeforeText}
                  onChange={(e) => switchStage(e.target.checked)}
                />
                文字生成前自动暂停，便于单卡切换模型
              </label>
              <label className="inline">
                <input
                  type="checkbox"
                  disabled={!config.test_profile}
                  checked={simulate}
                  onChange={(e) => mock(e.target.checked)}
                />
                使用模拟服务（仅限隔离测试）
              </label>
            </>
          )}
        </div>
        <button
          className="primary launch"
          disabled={busy || (!custom && scope === "cohort" && !cid)}
          onClick={() => send("")}
        >
          <Play />
          启动批处理
        </button>
      </div>
    </div>
  );
}
