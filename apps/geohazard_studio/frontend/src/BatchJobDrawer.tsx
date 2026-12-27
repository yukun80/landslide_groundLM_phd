import { useEffect, useRef, useState } from "react";
import { Layers, Plus, Trash2, X, Play } from "lucide-react";
import {
  activeProviders,
  api,
  checkCohortVersion,
  cohortCompatible,
  cohortUpdate,
  isPaidProvider,
  providerLabel,
  preferred,
  Settings,
  Notify,
} from "./api";
import { SourceOptions, DirectorySummary } from "./SourceImport";
import { CohortOptions } from "./Cohorts";
import { JobProgress, Job } from "./JobProgress";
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
  all_items: false,
  offset: 0,
  index: "",
};
export function BatchJobDrawer({
  config,
  notify,
  close,
  initialJob,
  currentCohort,
  openSource,
  openItem,
  viewJob,
}: {
  initialJob: string;
  currentCohort: string;
  openSource: (cid?: string, job?: string, source?: string) => void;
  openItem: (sid: string, item: import("./SourceReview").ReceiptItem) => void;
  viewJob: (id: string, masks?: boolean, cohort_id?: string) => void;
  config: Settings;
  notify: Notify;
  close: () => void;
}) {
  const adapters = config.adapters.filter((k) => k !== "demo");
  const initial = {
    ...defaults,
    source: config.sources.length ? "generic_dir" : adapters[0],
    source_id: config.sources[0]?.id || "",
    root: config.sources[0]?.root || "",
    split: config.sources[0]?.split || "train",
    count: config.sources.length ? 20 : 4,
    mask_policy: config.test_profile ? "candidate" : "keep",
  };
  const [list, set] = useState([{ ...initial }]);
  const [pauseBeforeText, switchStage] = useState(false);
  const [mode, choose] = useState("local");
  const [task, setTask] = useState("text"),
    [regenerate, setRegenerate] = useState(false);
  const previewBox = useRef<HTMLDivElement>(null);
  const progressBox = useRef<HTMLElement>(null);
  const [checking, setChecking] = useState(false);
  const [estimate, setEstimate] = useState<{
    recipe: string;
    total: number;
    targets: number;
    conflicts: number;
    counts: Record<string, number>;
    pending_masks?: number;
  }>();
  const [limit, cap] = useState(24),
    [budget, allow] = useState(0),
    [simulate, mock] = useState(config.test_profile);
  const [jobs, show] = useState<{ id: string; state: string }[]>([]),
    [id, pick] = useState(initialJob),
    [job, display] = useState<Job>(),
    [busy, wait] = useState(false);
  const [text, load] = useState(""),
    [custom, toggle] = useState(false);
  const [scope, setScope] = useState("datasets"),
    [cid, chooseCohort] = useState(currentCohort),
    [only, quality] = useState(false);
  const directories = scope === "datasets",
    check = scope === "check";
  const catalog = check || (directories && only);
  const assess = task === "text";
  const refine = !directories && !check && task === "mask";
  const useAssessment = !directories && !check && assess;
  const needsPreview = !custom && !directories && !check;
  const providerList = activeProviders(config);
  const upload =
    isPaidProvider(config, mode) && !simulate && !catalog && !refine;
  const formatted = JSON.stringify(
    {
      datasets: directories
        ? list.map((d) =>
            catalog
              ? {
                  ...d,
                  mask_policy: "keep",
                  enable_osm: false,
                  auto_replace_low_quality: false,
                }
              : d,
          )
        : [],
      scope_mode: check ? "datasets" : scope,
      catalog_only: catalog,
      cohort_id: scope === "cohort" ? cid : "",
      refinement_only: refine,
      assessment_only: useAssessment,
      regenerate: useAssessment && regenerate,
      confirm_upload: false,
      options:
        directories || check || useAssessment || refine
          ? {}
          : {
              enable_osm: list[0].enable_osm,
              mask_policy: list[0].mask_policy,
              auto_replace_low_quality: list[0].auto_replace_low_quality,
            },
      provider: refine ? "local" : mode,
      max_samples: directories ? (only ? 1000000 : limit) : undefined,
      max_paid_calls: upload ? budget : 0,
      pause_before_text: !refine && pauseBeforeText,
      simulate: catalog ? false : simulate,
    },
    null,
    2,
  );
  const ready = estimate?.recipe === formatted;
  useEffect(() => setEstimate(undefined), [formatted, custom]);
  useEffect(() => {
    // 历史任务可能在预检之后才加载，撑高上方内容。
    if (!estimate) return;
    const frame = requestAnimationFrame(() =>
      previewBox.current?.scrollIntoView({ block: "center" }),
    );
    return () => cancelAnimationFrame(frame);
  }, [estimate, job?.id]);
  async function preflight() {
    wait(true);
    setChecking(true);
    try {
      const result = await api("/jobs/preview", "POST", { recipe: formatted });
      setEstimate({ ...result, recipe: formatted });
    } catch (e) {
      notify(String(e), true);
    } finally {
      setChecking(false);
      wait(false);
    }
  }
  const lostCohort = !!cid && !config.cohorts.some((c) => c.cohort_id === cid);
  const needsCohort = custom || scope === "cohort";
  const blocked = needsCohort && !cohortCompatible(config);
  useEffect(() => {
    if (lostCohort) {
      chooseCohort("");
      notify("批处理工作集已移除，请重新选择", true);
    }
  }, [lostCohort]);
  function update(i: number, v: Partial<typeof defaults>) {
    set(list.map((d, n) => (n === i ? { ...d, ...v } : d)));
  }
  useEffect(() => {
    api("/jobs")
      .then((r) => {
        show(r);
        if (r.length && !initialJob) pick(r[0].id);
      })
      .catch((e) => notify(String(e), true));
  }, []);
  useEffect(() => {
    if (!id || busy) return;
    let active = true;
    const poll = () =>
      api("/jobs/" + id + "?compact=true")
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
  }, [id, busy]);
  async function send(action: string) {
    wait(true);
    try {
      if (!action ? needsCohort : action !== "pause" && job?.recipe.cohort_id)
        await checkCohortVersion();
      let recipe = custom ? text : formatted;
      if (!action && !custom && upload) {
        if (
          !confirm(
            "向 " +
              providerLabel(config, mode) +
              " 发送所选范围的纯光学轮廓图与视觉填槽提示词。上限 " +
              budget +
              " 次，确认上传？",
          )
        )
          return;
        recipe = JSON.stringify({
          ...JSON.parse(formatted),
          confirm_upload: true,
        });
      }
      if (
        !action &&
        custom &&
        !config.offline &&
        !confirm("请核对配方的云端发送范围及付费上限，确认启动？")
      )
        return;
      if (!action) display(undefined);
      const r = await api(
        action ? "/jobs/" + id + "/" + action : "/jobs",
        "POST",
        action ? undefined : { recipe },
      );
      display(r);
      pick(r.id);
      show(await api("/jobs"));
      if (!action)
        requestAnimationFrame(() =>
          progressBox.current?.scrollIntoView({ block: "start" }),
        );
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
          <button
            className="wide auditStart"
            disabled={busy || lostCohort}
            onClick={() =>
              openSource(
                scope === "cohort"
                  ? cid
                  : scope === "all_active"
                    ? "*"
                    : undefined,
              )
            }
          >
            按来源精修
          </button>
          {initialJob && !jobs.length && <p>正在读取任务进度…</p>}
          {jobs.length > 0 && (
            <section ref={progressBox}>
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
              {job && job.id === id && (
                <JobProgress
                  job={job}
                  openSource={openSource}
                  openItem={openItem}
                  compatible={cohortCompatible(config)}
                  busy={busy}
                  offline={config.offline}
                  send={send}
                  viewJob={viewJob}
                />
              )}
            </section>
          )}
          {!initialJob && (
            <>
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
              {blocked && (
                <div className="note" role="alert">
                  {cohortUpdate}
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
                        choose(
                          ["cohort", "all_active"].includes(e.target.value) &&
                            assess
                            ? preferred(config)
                            : "local",
                        );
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
                        onChange={(e) => {
                          quality(e.target.checked);
                          set(list.map((d) => ({ ...d, all_items: false })));
                        }}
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
                    <div className="readings">
                      {!config.refinement_version && (
                        <small className="danger">
                          请重启工作台并刷新页面后再预检。
                        </small>
                      )}
                      <label>
                        任务类型
                        <select
                          value={task}
                          onChange={(e) => {
                            setTask(e.target.value);
                            choose(
                              e.target.value === "text"
                                ? preferred(config)
                                : "local",
                            );
                          }}
                        >
                          <option value="mask">SAM-2 批量精修原始掩膜</option>
                          <option value="text">批量研判 · 只处理文字</option>
                          <option value="pipeline">
                            统计与文字 · 原批处理
                          </option>
                        </select>
                      </label>
                      {refine ? (
                        <small>
                          仅在本机生成建议，逐图核对后再批量起草。保留原图、掩膜与已有文字。
                        </small>
                      ) : assess ? (
                        <>
                          <small>
                            自动补齐基础草稿，保留已有掩码。人工修订只给建议，已核验的跳过。
                          </small>
                          <label className="inline">
                            <input
                              type="checkbox"
                              checked={regenerate}
                              onChange={(e) => setRegenerate(e.target.checked)}
                            />
                            重新处理已有模型草稿（相同请求复用结果）
                          </label>
                        </>
                      ) : (
                        <small>
                          按原流程处理掩码、统计和文字。已有有效成果将跳过。
                        </small>
                      )}
                    </div>
                  )}
                  {!check &&
                    !useAssessment &&
                    !refine &&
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
                                    source: source
                                      ? "generic_dir"
                                      : e.target.value,
                                    source_id: source?.id || "",
                                    split:
                                      source?.split ||
                                      (e.target.value === "GVLM"
                                        ? "test"
                                        : "train"),
                                    root: source?.root || "",
                                    hazard_type: "",
                                    index: "",
                                    all_items: false,
                                    count: source ? 20 : 4,
                                    offset: 0,
                                  });
                                }}
                              >
                                <SourceOptions
                                  sources={config.sources}
                                  adapters={adapters}
                                />
                              </select>
                              {!d.source_id && (
                                <select
                                  aria-label="划分"
                                  value={d.split}
                                  disabled={d.source === "GVLM"}
                                  onChange={(e) =>
                                    update(i, { split: e.target.value })
                                  }
                                >
                                  <option>train</option>
                                  <option>val</option>
                                  <option>test</option>
                                </select>
                              )}
                              <button
                                title="移除目录"
                                disabled={list.length === 1}
                                onClick={() =>
                                  set(list.filter((_, n) => n !== i))
                                }
                              >
                                <Trash2 />
                              </button>
                            </div>
                            {config.sources
                              .filter((s) => s.id === d.source_id)
                              .map((s) => (
                                <DirectorySummary
                                  key={s.id}
                                  item={s}
                                  config={config}
                                />
                              ))}
                            {!d.source_id && (
                              <>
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
                                  aria-label={"数据目录 " + (i + 1)}
                                  value={d.root}
                                  onChange={(e) =>
                                    update(i, { root: e.target.value })
                                  }
                                  placeholder={
                                    config.roots[
                                      config.adapter_roots[d.source] ||
                                        "IMPORT_ROOT"
                                    ] || "输入本地数据目录"
                                  }
                                />
                              </>
                            )}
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
                              {d.source_id && only && (
                                <label className="inline">
                                  <input
                                    type="checkbox"
                                    checked={d.all_items}
                                    onChange={(e) =>
                                      update(i, {
                                        all_items: e.target.checked,
                                        offset: 0,
                                      })
                                    }
                                  />
                                  全部图像
                                </label>
                              )}
                              {!d.all_items && (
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
                            </>
                          )}
                          {!catalog && (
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
                          )}
                        </div>
                        {!catalog && (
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
                        )}
                      </section>
                    ))}
                  {directories && (
                    <button onClick={() => set([...list, initial])}>
                      <Plus />
                      添加目录
                    </button>
                  )}
                  {refine ? (
                    <div className="readings">
                      <label className="inline">
                        <input
                          type="checkbox"
                          disabled={!config.test_profile}
                          checked={simulate}
                          onChange={(e) => mock(e.target.checked)}
                        />
                        模拟精修（仅隔离测试）
                      </label>
                      {!config.sam && !simulate && (
                        <small>未配置本机 SAM-2 权重</small>
                      )}
                      <button
                        disabled={
                          busy ||
                          !config.refinement_version ||
                          (!config.sam && !simulate) ||
                          (scope === "cohort" && !cid)
                        }
                        onClick={preflight}
                      >
                        {checking ? "正在检查…" : "预检精修任务"}
                      </button>
                      {estimate && ready && (
                        <div className="preview" role="status" ref={previewBox}>
                          共 {estimate.total} 张 · 待精修{" "}
                          {estimate.counts.refine || 0} 张 / {estimate.targets}{" "}
                          个实例
                          <br />
                          复用 {estimate.counts.reused || 0} 张 · 已确认{" "}
                          {estimate.counts.confirmed || 0} 张 · 人工处理{" "}
                          {estimate.counts.manual || 0} 张<br />
                          已拦截 {estimate.counts.blocked || 0} 张 ·
                          重复或空间冲突 {estimate.conflicts} 张
                        </div>
                      )}
                    </div>
                  ) : catalog ? (
                    <p>
                      仅检查图像和标注质量，按所选范围入库，不消耗模型额度。
                    </p>
                  ) : (
                    <>
                      <label>
                        文字生成方式
                        <select
                          value={mode}
                          onChange={(e) => choose(e.target.value)}
                        >
                          {Object.entries(providerList)
                            .filter(
                              ([k]) =>
                                useAssessment || !isPaidProvider(config, k),
                            )
                            .map(([k, v]) => (
                              <option
                                key={k}
                                value={k}
                                disabled={!simulate && !config.providers[k]}
                              >
                                {v}
                                {!simulate && !config.providers[k]
                                  ? " · 未配置"
                                  : ""}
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
                        {upload && (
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
                        )}
                      </div>
                      {needsPreview && (
                        <div className="readings">
                          {mode !== "local" && (
                            <small>
                              单次纯光学视觉填槽 → 4-Gate 硬校验重试 → 确定性双轨渲染入库。
                            </small>
                          )}
                          <button
                            disabled={busy || (scope === "cohort" && !cid)}
                            onClick={preflight}
                          >
                            {checking ? "正在核对成员与冲突…" : "预检研判任务"}
                          </button>
                          {estimate?.recipe === formatted && (
                            <div
                              className="preview"
                              role="status"
                              ref={previewBox}
                            >
                              {!!estimate.pending_masks && (
                                <p className="danger">
                                  还有 {estimate.pending_masks}{" "}
                                  张掩膜待确认。请先选择精修任务或回样本库逐张核对。
                                  <button
                                    onClick={() =>
                                      viewJob(
                                        "",
                                        true,
                                        scope === "cohort" ? cid : "",
                                      )
                                    }
                                  >
                                    查看待确认掩膜
                                  </button>
                                </p>
                              )}
                              {estimate.total} 张 · {estimate.targets}{" "}
                              个灾种任务
                              <br />
                              待完善 {estimate.counts.improve || 0} · 基础草稿{" "}
                              {estimate.counts.template || 0} · 仅给建议{" "}
                              {estimate.counts.protect || 0}
                              <br />
                              已核验 {estimate.counts.verified || 0} · 可复用{" "}
                              {estimate.counts.reused || 0} · 已拦截{" "}
                              {estimate.counts.blocked || 0}
                              <small>
                                重复或空间冲突 {estimate.conflicts}{" "}
                                张，已从任务数扣除。启动时重新核对。
                              </small>
                            </div>
                          )}
                        </div>
                      )}
                      {!useAssessment && (
                        <label className="inline">
                          <input
                            type="checkbox"
                            checked={pauseBeforeText}
                            onChange={(e) => switchStage(e.target.checked)}
                          />
                          文字生成前自动暂停，便于单卡切换模型
                        </label>
                      )}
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
                </>
              )}
            </>
          )}
        </div>
        {!initialJob && (
          <button
            className="primary launch"
            disabled={
              busy ||
              blocked ||
              (needsPreview &&
                (!ready ||
                  !!estimate?.pending_masks ||
                  !config.refinement_version)) ||
              (!custom &&
                !refine &&
                !catalog &&
                ((!simulate && !config.providers[mode]) ||
                  (upload && budget < 1) ||
                  (useAssessment && !config.assessment_version))) ||
              (!custom && scope === "cohort" && (!cid || lostCohort))
            }
            onClick={() => send("")}
          >
            <Play />
            启动批处理
          </button>
        )}
      </div>
    </div>
  );
}
