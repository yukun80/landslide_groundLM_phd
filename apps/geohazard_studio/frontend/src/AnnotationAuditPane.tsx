import { useEffect, useState } from "react";
import {
  MapPin,
  Download,
  Upload,
  Save,
  BookPlus,
  History,
  FileText,
  Pencil,
  X,
  RefreshCw,
} from "lucide-react";
import {
  Review,
  activeProviders,
  api,
  isPaidProvider,
  observationPath,
  pathOf,
  providerLabel,
  sampleBadge,
  labels,
  stale,
  statuses,
} from "./api";
import type { DeskProps, Runner } from "./Desk";
type Props = DeskProps & {
  run: Runner;
  reload: () => Promise<void>;
  geo: any;
  busy: string;
  provider: string;
  choose: (v: string) => void;
  simulate: boolean;
  mock: (v: boolean) => void;
  refresh: () => void;
  drawing: boolean;
  edited: boolean;
  mark: (v: boolean) => void;
};
const tasks = [
  "存在性与拒答",
  "形态与范围",
  "条件分割（无矢量留空）",
  "物理事实与边界",
  "三段式综合研判",
];
const slotTitles: Record<string, string> = {
  surface_cover: "地表覆盖",
  tone_contrast: "色调反差",
  plan_shape: "平面形态",
  boundary_clarity: "边界清晰度",
  confusion_risk: "混淆风险",
  optical_visibility: "光学可见度",
};
const queueLabels: Record<string, string> = {
  auto_pass_spotcheck: "4-Gate 自动通过 · 已就绪",
  high_value_conflict: "高价值光学—形变冲突（建议关注）",
  soft_flagged: "云影 / 遮挡软告警（建议关注）",
  gate_failed: "门禁拦截待人工修订",
};
export function AnnotationAuditPane({
  s,
  page,
  run,
  notify,
  update,
  config,
  reload,
  geo,
  busy,
  provider,
  choose,
  simulate,
  mock,
  refresh,
  drawing,
  edited,
  mark,
}: Props) {
  const finding = s.assessment?.proposal || s.assessment;
  const p = pathOf(s),
    current = geo?.facts,
    relation = current?.geo;
  const [review, write] = useState<Review>(s.review),
    [som, popup] = useState(false),
    [events, history] = useState<any[]>([]),
    [editing, setEditing] = useState(false);
  const [visualSlot, setVisualSlot] = useState(
    s.atomic_evidence?.visual || null,
  );
  useEffect(() => {
    setVisualSlot(s.atomic_evidence?.visual || null);
  }, [s.id, s.version]);
  useEffect(() => {
    setEditing(false);
  }, [s.id, s.hazard_type]);
  const providerList = activeProviders(config);
  const paid = isPaidProvider(config, provider);
  const badge = sampleBadge(s);
  const reportText = (review.answers.T5 || "").trim();
  function change(v: Partial<Review>) {
    write({ ...review, ...v });
    mark(true);
  }
  function closeEditor() {
    if (edited && !confirm("放弃未保存的人工修改？")) return;
    write(s.review);
    setVisualSlot(s.atomic_evidence?.visual || null);
    mark(false);
    setEditing(false);
  }
  useEffect(() => {
    if (!edited) write(s.review);
    let live = true;
    api(p + "/audit")
      .then((events) => {
        if (live) history(events);
      })
      .catch((e) => notify(String(e), true));
    return () => {
      live = false;
    };
  }, [s.version, edited]);
  function saveReview() {
    if (drawing) {
      notify("请先保存或取消绘制和候选", true);
      return;
    }
    if (review.status === "Abstain" && !review.abstention_type) {
      notify("请选择拒答分类", true);
      return;
    }
    run("保存人工修订", async () => {
      update(
        await api(p + "/review", "PUT", {
          revision: s.revision,
          version: s.version,
          review: { ...review, reviewer: undefined },
        }),
      );
      mark(false);
      setEditing(false);
      notify("已保存人工修订（已受防覆盖保护）");
    });
  }
  useEffect(() => {
    if (page !== 2) return;
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") popup(false);
      if (editing && (e.metaKey || e.ctrlKey) && e.key === "s") {
        e.preventDefault();
        if (!busy) saveReview();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  return (
    <>
      {page === 2 && s.prompt_hash && (
        <small
          className="draftSource"
          title={s.prompt_template_id + " · " + s.prompt_hash}
        >
          来源 · {providerLabel(config, s.provider)}
          {s.text_schema_version ? " · " + s.text_schema_version : ""} ·{" "}
          {s.prompt_hash.slice(0, 8)}
        </small>
      )}
      {!!s.warnings.length && (
        <div className="note">{s.warnings.join(" · ")}</div>
      )}
      {page === 2 && (
        <>
          <section className="v5ReportCard">
            <div className="row sidehead">
              <h3>
                <FileText size={16} />
                影像解译描述
              </h3>
              <span className={"status " + badge.tone}>{badge.label}</span>
            </div>
            {s.gate_report?.review_queue && (
              <div className="note">
                {queueLabels[s.gate_report.review_queue] ||
                  s.gate_report.review_queue}
                {!!s.gate_report.soft_flags?.length &&
                  " · " + s.gate_report.soft_flags.join(" / ")}
                {!!s.gate_report.hard_errors?.length && (
                  <p className="danger">
                    {s.gate_report.hard_errors.join("；")}
                  </p>
                )}
              </div>
            )}
            {!editing ? (
              <>
                {reportText ? (
                  <div className="v5ReportBody">
                    {reportText.split("\n").map((line, idx) => (
                      <p key={idx}>{line}</p>
                    ))}
                  </div>
                ) : (
                  <p>
                    当前样本尚未生成文字描述，可在下方展开“重新生成草稿”或点人工修订填写。
                  </p>
                )}
                {visualSlot && config.slot_enums && (
                  <div className="slotChips">
                    {Object.entries(slotTitles).map(([key, title]) => {
                      const rawVal = (visualSlot as Record<string, any>)[key];
                      const displayVal =
                        config.slot_enums?.[key]?.[rawVal] || rawVal;
                      return displayVal ? (
                        <span key={key} title={title}>
                          <b>{title}</b> {displayVal}
                        </span>
                      ) : null;
                    })}
                  </div>
                )}
                <button
                  type="button"
                  className="wide primary"
                  disabled={!!busy}
                  onClick={() => setEditing(true)}
                >
                  <Pencil size={15} />
                  人工修订 / 编辑描述
                </button>
              </>
            ) : (
              <div className="editModeBar">
                <div className="row sidehead">
                  <b>人工修订模式</b>
                  <button
                    type="button"
                    disabled={!!busy}
                    onClick={closeEditor}
                  >
                    <X size={14} />
                    返回只读
                  </button>
                </div>
                {visualSlot && config.slot_enums && (
                  <div className="readings">
                    <b>方式一 · 修改原子视觉槽位（自动重渲染，零幻觉）</b>
                    {Object.entries(slotTitles).map(([key, title]) => (
                      <label key={key}>
                        {title}
                        <select
                          disabled={!!busy}
                          value={(visualSlot as Record<string, any>)[key] || ""}
                          onChange={(e) =>
                            setVisualSlot({
                              ...visualSlot,
                              [key]: e.target.value,
                            })
                          }
                        >
                          {Object.entries(config.slot_enums?.[key] || {}).map(
                            ([optKey, optLabel]) => (
                              <option key={optKey} value={optKey}>
                                {optLabel}
                              </option>
                            ),
                          )}
                        </select>
                      </label>
                    ))}
                    <label>
                      纯光学视觉摘要（20–65 字）
                      <textarea
                        rows={2}
                        disabled={!!busy}
                        value={visualSlot.visual_summary || ""}
                        onChange={(e) =>
                          setVisualSlot({
                            ...visualSlot,
                            visual_summary: e.target.value,
                          })
                        }
                      />
                    </label>
                    <button
                      type="button"
                      className="wide accent"
                      disabled={!!busy || drawing}
                      onClick={() =>
                        run("保存原子槽位并重渲染", async () => {
                          const next = await api<DeskProps["s"]>(
                            p + "/evidence",
                            "PUT",
                            {
                              revision: s.revision,
                              version: s.version,
                              visual: visualSlot,
                            },
                          );
                          update(next);
                          mark(false);
                          setEditing(false);
                          notify("已按原子槽位重渲染并保护人工修订");
                        })
                      }
                    >
                      保存槽位并即时重渲染
                    </button>
                  </div>
                )}
                <div className="readings">
                  <b>方式二 · 直接编辑任务文本（T1–T5）</b>
                  {tasks.map((title, i) => {
                    const k = "T" + (i + 1);
                    return (
                      <label key={k}>
                        {k} · {title}
                        {finding?.answers?.[k] && (
                          <span className="draftSuggestion">
                            建议　{finding.answers[k]}
                          </span>
                        )}
                        <textarea
                          rows={i === 4 ? 6 : 2}
                          disabled={!!busy}
                          value={review.answers[k] || ""}
                          onChange={(e) =>
                            change({
                              answers: {
                                ...review.answers,
                                [k]: e.target.value,
                              },
                            })
                          }
                        />
                      </label>
                    );
                  })}
                  <details className="compactDetails">
                    <summary>
                      高级标注状态（场景 / 拒答 / 难例 / 专家金标 / 知识案例）
                    </summary>
                    <div className="compactBody">
                      <label>
                        场景
                        <select
                          disabled={!!busy}
                          value={review.scene}
                          onChange={(e) => change({ scene: e.target.value })}
                        >
                          {[
                            "regular",
                            "hidden_conflict",
                            "negative_confusion",
                            "evidence_insufficient",
                          ].map((k) => (
                            <option key={k} value={k}>
                              {labels[k]}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        审核状态
                        <select
                          aria-label="审核选择"
                          disabled={!!busy}
                          value={review.status}
                          onChange={(e) => change({ status: e.target.value })}
                        >
                          {statuses.map((k) => (
                            <option key={k} value={k}>
                              {labels[k]}
                            </option>
                          ))}
                        </select>
                      </label>
                      {review.status === "Abstain" && (
                        <select
                          aria-label="拒答原因"
                          disabled={!!busy}
                          value={review.abstention_type || ""}
                          onChange={(e) =>
                            change({ abstention_type: e.target.value || null })
                          }
                        >
                          <option value="">选择拒答原因</option>
                          <option value="quality_occlusion">质量 / 遮挡</option>
                          <option value="modality_overreach">缺少观测</option>
                        </select>
                      )}
                      <label className="inline">
                        <input
                          type="checkbox"
                          disabled={!!busy}
                          checked={review.hard}
                          onChange={(e) => change({ hard: e.target.checked })}
                        />
                        标为难例
                      </label>
                      <textarea
                        aria-label="审核备注"
                        placeholder="修订备注或证据位置（可选）"
                        disabled={!!busy}
                        value={review.notes}
                        onChange={(e) => change({ notes: e.target.value })}
                      />
                      <button
                        type="button"
                        className="wide"
                        disabled={edited || !!busy}
                        onClick={() =>
                          run("检查入库条件", async () => {
                            await api(
                              "/knowledge/cases/C-" +
                                s.id +
                                (s.hazard_type === "landslide"
                                  ? ""
                                  : "-" + s.hazard_type),
                              "PUT",
                              {
                                sample_id: s.id,
                                required_modalities: s.available_modalities,
                                case_type:
                                  review.abstention_type || review.scene,
                                summary_text:
                                  review.answers.T5 || review.notes,
                              },
                            );
                            await reload();
                            notify("已收录案例");
                          })
                        }
                      >
                        <BookPlus size={14} />
                        {s.derived.rag_case_sync
                          ? "更新知识案例"
                          : "收录为知识案例"}
                      </button>
                    </div>
                  </details>
                  <button
                    type="button"
                    className="wide primary"
                    disabled={
                      !!busy ||
                      drawing ||
                      (review.status === "Abstain" && !review.abstention_type)
                    }
                    onClick={() => saveReview()}
                  >
                    <Save size={15} />
                    保存人工修订
                  </button>
                </div>
              </div>
            )}
            {s.assessment?.proposal && (
              <div className="readings">
                <b>对照建议 · 已保留人工文字</b>
                <button
                  type="button"
                  className="wide"
                  disabled={!!busy || edited}
                  onClick={() => {
                    if (
                      confirm("将当前文字替换为本次建议并保留历史，确认采用？")
                    )
                      run("采用建议", async () => {
                        await api(p + "/adopt?version=" + s.version, "POST");
                        await reload();
                        notify("已采用最新模型建议");
                      });
                  }}
                >
                  采用建议
                </button>
              </div>
            )}
            {stale(s).includes("annotations") &&
              s.answer_numbers &&
              Object.keys(s.answer_numbers).length > 0 && (
                <details className="numberCheck">
                  <summary>旧文字编号对照 · 请按轮廓复核</summary>
                  <small>
                    请对照新图逐项核对。号码相同，边界也可能已变化。
                  </small>
                  <div>
                    {Object.entries(s.answer_numbers).map(([no, id]) => (
                      <span key={no}>
                        旧 #{no} → <b>{s.instance_labels[id] || "已移除"}</b>
                      </span>
                    ))}
                  </div>
                </details>
              )}
            {s.manual_text && stale(s).includes("annotations") && (
              <button
                type="button"
                className="wide"
                disabled={!!busy || edited}
                title={edited ? "请先保存修订" : "确认后清除过期提示"}
                onClick={() => {
                  if (
                    confirm(
                      "已对照当前标注核对 T1–T5，确认沿用原人工文字？",
                    )
                  )
                    run("重新校对", async () => {
                      update(
                        await api<DeskProps["s"]>(
                          p +
                            "/recheck?confirmed_numbers=true&version=" +
                            s.version,
                          "POST",
                        ),
                      );
                      notify("已沿用人工文字");
                    });
                }}
              >
                已按新标注校对，沿用人工文字
              </button>
            )}
            {finding?.views && (
              <details className="compactDetails">
                <summary>历史双模型判读（只读留档）</summary>
                <div className="compactBody">
                  {Object.entries(finding.views).map(([key, v]) => (
                    <details key={key}>
                      <summary>
                        {providerLabel(config, key)} · {v.answer.判断}
                      </summary>
                      {Object.entries(v.answer).map(([title, text]) => (
                        <p key={title}>
                          <b>{title}　</b>
                          {text}
                        </p>
                      ))}
                    </details>
                  ))}
                </div>
              </details>
            )}
          </section>

          {!editing && (
            <section>
              <details className="compactDetails">
                <summary>查看分任务投影（T1–T4）</summary>
                <div className="compactBody">
                  {tasks.slice(0, 4).map((title, i) => {
                    const k = "T" + (i + 1);
                    const val = (review.answers[k] || "").trim();
                    return (
                      <div key={k} className="taskPreview">
                        <small>
                          {k} · {title}
                        </small>
                        <p>{val || "（当前无适用内容）"}</p>
                      </div>
                    );
                  })}
                </div>
              </details>
              <details className="compactDetails">
                <summary>
                  <RefreshCw size={14} /> 重新生成草稿（单张）
                </summary>
                <div className="compactBody">
                  <select
                    aria-label="草稿来源"
                    value={provider}
                    onChange={(e) => choose(e.target.value)}
                  >
                    {Object.entries(providerList).map(([k, v]) => (
                      <option
                        key={k}
                        value={k}
                        disabled={!simulate && !config.providers[k]}
                      >
                        {v}
                        {!simulate && !config.providers[k] ? " · 未配置" : ""}
                      </option>
                    ))}
                  </select>
                  {config.test_profile && (
                    <label className="inline">
                      <input
                        type="checkbox"
                        checked={simulate}
                        onChange={(e) => mock(e.target.checked)}
                      />
                      模拟服务 · 不发送真实请求
                    </label>
                  )}
                  {paid && (
                    <small>
                      仅发送单张纯光学轮廓图 · 单张入口累计上限{" "}
                      {config.interactive_limit || 0} 次
                    </small>
                  )}
                  {s.manual_text && (
                    <small>已保留人工文字，将生成对照建议而不覆盖。</small>
                  )}
                  <button
                    type="button"
                    className="accent wide"
                    disabled={
                      !!busy ||
                      (!simulate && !config.providers[provider]) ||
                      ["Approved", "Abstain", "Rejected"].includes(
                        s.review.status,
                      ) ||
                      ["excluded_invalid", "quarantined"].includes(
                        s.triage_status,
                      )
                    }
                    onClick={refresh}
                  >
                    生成 v5 原子槽位与草稿
                  </button>
                </div>
              </details>
              <details className="compactDetails">
                <summary>
                  <MapPin size={14} /> 周边承灾体与观测事实
                </summary>
                <div className="compactBody">
                  <div className="row">
                    <button
                      type="button"
                      disabled={!s.crs || !!busy}
                      onClick={() =>
                        run("正在请求地图", async () => {
                          const r = await api(p + "/osm", "POST");
                          notify(
                            r.message || "地图要素 " + r.count + " 个",
                            r.status === "offline",
                          );
                          await reload();
                        })
                      }
                    >
                      <Download size={14} />
                      获取 OSM
                    </button>
                    <label className="button">
                      <Upload size={14} />
                      本地矢量
                      <input
                        type="file"
                        hidden
                        accept=".geojson,.json,.zip"
                        disabled={!s.crs || !!busy}
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (!file) return;
                          const body = new FormData();
                          body.append("file", file);
                          run("导入矢量", async () => {
                            await api(p + "/vectors", "POST", body);
                            await reload();
                            notify("已按本地文件更新统计");
                          });
                          e.target.value = "";
                        }}
                      />
                    </label>
                  </div>
                  <p>
                    {!s.crs
                      ? "缺少地理坐标，跳过地图分析"
                      : relation?.status === "ready"
                        ? relation.count + " 个要素 · " + relation.source
                        : relation?.status === "empty"
                          ? "查询结果为空，无法推定不存在"
                          : "尚未获取地图数据"}
                  </p>
                  {relation?.source === "local" && (
                    <button
                      type="button"
                      onClick={() =>
                        run("恢复地图", async () => {
                          await api(p + "/vectors", "DELETE");
                          await reload();
                        })
                      }
                    >
                      恢复 OSM 图层
                    </button>
                  )}
                  {s.crs && s.osm_status !== "disabled_by_config" && (
                    <button
                      type="button"
                      onClick={() =>
                        run("关闭地图", async () => {
                          await api(p + "/osm?enabled=false", "POST");
                          await reload();
                        })
                      }
                    >
                      关闭 OSM
                    </button>
                  )}
                  {Object.entries<any>(relation?.relationships || {}).map(
                    ([key, r]) => (
                      <div key={key} className="stat">
                        {labels[key]} · 最近 {r.distance_m.toFixed(1)} m <br />
                        50 / 100 / 500 m 内　
                        {Object.values(r.within_m).join(" / ")}
                      </div>
                    ),
                  )}
                  <button
                    type="button"
                    className="wide"
                    onClick={() => popup(true)}
                  >
                    查看编号提示图
                  </button>
                  {!s.crs && (
                    <details>
                      <summary>来源级区域声明</summary>
                      <form
                        className="declaration"
                        onChange={(event) => {
                          const box =
                            event.currentTarget.querySelector<HTMLInputElement>(
                              'input[type="checkbox"]',
                            );
                          if (box && event.nativeEvent.target !== box)
                            box.checked = false;
                        }}
                        onSubmit={(e) => {
                          e.preventDefault();
                          const form = e.currentTarget;
                          const data = Object.fromEntries(
                            new FormData(e.currentTarget),
                          );
                          run("保存来源声明", async () => {
                            const result = await api(
                              "/declarations?source_id=" +
                                encodeURIComponent(s.source_id || ""),
                              "POST",
                              {
                                ...data,
                                source: s.source,
                                split: s.split,
                                confirmed: true,
                              },
                            );
                            const box = form.querySelector<HTMLInputElement>(
                              'input[type="checkbox"]',
                            );
                            if (box) box.checked = false;
                            await reload();
                            notify(
                              "已核对 " +
                                result.count +
                                " 例的声明，依据变化的样本需复核",
                            );
                          });
                        }}
                      >
                        <p>
                          范围为 {s.source} · {labels[s.split]}{" "}
                          中匹配编号前缀的无坐标样本。留空将覆盖此来源与划分。
                        </p>
                        <label>
                          编号前缀
                          <input
                            name="prefix"
                            defaultValue={s.declaration?.prefix ?? s.key}
                          />
                        </label>
                        <label>
                          来源区域
                          <input
                            required
                            name="region"
                            defaultValue={s.declaration?.region}
                          />
                        </label>
                        <label>
                          隔离证明依据
                          <textarea
                            required
                            name="evidence"
                            defaultValue={s.declaration?.evidence}
                          />
                        </label>
                        <label className="inline">
                          <input type="checkbox" required />
                          确认来源区域已核实并与其他划分隔离
                        </label>
                        <button disabled={!!busy || edited} className="wide">
                          保存区域声明
                        </button>
                      </form>
                    </details>
                  )}
                  {s.declaration && (
                    <p>
                      已声明 · {s.declaration.region} · {s.declaration.reviewer}
                    </p>
                  )}
                  {current && (
                    <details>
                      <summary>查看观测事实 JSON</summary>
                      <pre>{JSON.stringify(current, null, 2)}</pre>
                    </details>
                  )}
                </div>
              </details>
            </section>
          )}
        </>
      )}
      <section>
        <details>
          <summary>
            <History size={15} /> 操作记录 · {events.length}
          </summary>
          <pre>{JSON.stringify(events, null, 2)}</pre>
        </details>
      </section>
      {som && (
        <div className="backdrop" onClick={() => popup(false)}>
          <img
            onError={() => {
              popup(false);
              notify("编号图加载失败，请刷新并核对当前图像与灾种", true);
            }}
            className="som"
            alt="编号提示图"
            src={"/api" + observationPath(s, "som")}
          />
        </div>
      )}
    </>
  );
}
