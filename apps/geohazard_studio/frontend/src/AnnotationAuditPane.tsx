import { useEffect, useState } from "react";
import {
  MapPin,
  Download,
  Upload,
  MousePointer2,
  Save,
  Check,
  BookPlus,
  History,
} from "lucide-react";
import {
  Review,
  api,
  observationPath,
  pathOf,
  labels,
  stale,
  statuses,
  providers,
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
const tasks = ["存在性与拒答", "实例形态", "条件分割", "空间问答", "综合研判"];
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
    [events, history] = useState<any[]>([]);
  function change(v: Partial<Review>) {
    write({ ...review, ...v });
    mark(true);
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
    run("保存审核", async () => {
      update(
        await api(p + "/review", "PUT", {
          revision: s.revision,
          version: s.version,
          review: { ...review, reviewer: undefined },
        }),
      );
      mark(false);
      notify("已保存审核记录");
    });
  }
  useEffect(() => {
    if (page !== 2) return;
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") popup(false);
      if ((e.metaKey || e.ctrlKey) && e.key === "s") {
        e.preventDefault();
        if (!busy) saveReview();
        return;
      }
      if (busy || drawing) return;
      if (
        !["INPUT", "TEXTAREA", "SELECT"].includes(
          (e.target as HTMLElement).tagName,
        ) &&
        /^[1-5]$/.test(e.key)
      )
        change({ status: statuses[Number(e.key) - 1] });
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
          文字来源 · {providers[s.provider] || s.provider} · 模板第{" "}
          {s.prompt_template_version} 版 · {s.prompt_hash.slice(0, 8)}
        </small>
      )}
      {!!s.warnings.length && (
        <div className="note">{s.warnings.join(" · ")}</div>
      )}
      {page === 2 && (
        <>
          <section>
            <h3>
              <MapPin />
              周边承灾体
            </h3>
            <div className="row">
              <button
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
                <Download />
                获取 OSM
              </button>
              <label className="button">
                <Upload />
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
            {s.crs && s.osm_status !== "disabled_by_config" && (
              <button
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
                  50 / 100 / 500 m 内　{Object.values(r.within_m).join(" / ")}
                </div>
              ),
            )}
            {current && (
              <details>
                <summary>查看观测事实 · {current.mask_pixels} 像素</summary>
                <pre>{JSON.stringify(current, null, 2)}</pre>
              </details>
            )}
          </section>
          <section>
            <h3>
              <MousePointer2 />
              辅助研判
            </h3>
            <button className="wide" onClick={() => popup(true)}>
              查看编号提示图
            </button>
            <select
              aria-label="草稿来源"
              value={provider}
              onChange={(e) => choose(e.target.value)}
            >
              {Object.entries(providers).map(([k, v]) => (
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
            <label className="inline">
              <input
                type="checkbox"
                disabled={!config.test_profile}
                checked={simulate}
                onChange={(e) => mock(e.target.checked)}
              />
              模拟服务 · 不发送真实请求
            </label>
            {provider === "deepseek_vision" ? (
              <small>
                DeepSeek Flash · 按量计费 · 单张入口累计上限{" "}
                {config.interactive_limit || 0} 次
              </small>
            ) : (
              provider === "dual_local" && (
                <small>
                  先分别看图，再由 Qwen 综合。
                  {config.managed_models
                    ? "按需加载，首次启动请耐心等待。"
                    : "请先启动本机服务。"}
                </small>
              )
            )}
            {s.manual_text && <small>将保留人工文字，生成对照建议。</small>}
            <button
              className="accent wide"
              disabled={
                !!busy ||
                (!simulate && !config.providers[provider]) ||
                ["Approved", "Abstain", "Rejected"].includes(s.review.status) ||
                ["excluded_invalid", "quarantined"].includes(s.triage_status)
              }
              onClick={refresh}
            >
              生成 T1–T5 草稿
            </button>
            {finding?.views && (
              <section className="readings">
                <b>独立判读 · 仅供复核</b>
                {Object.entries(finding.views).map(([key, v]) => (
                  <details key={key}>
                    <summary>
                      {providers[key]} · {v.answer.判断}
                    </summary>
                    {Object.entries(v.answer).map(([title, text]) => (
                      <p key={title}>
                        <b>{title}　</b>
                        {text}
                      </p>
                    ))}
                  </details>
                ))}
                {!!finding.differences?.length && (
                  <div className="note" role="alert">
                    判读分歧或证据不足，请人工核验
                    {finding.differences.map((v, i) => (
                      <p key={i}>{v}</p>
                    ))}
                  </div>
                )}
              </section>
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
                className="wide"
                disabled={!!busy || edited}
                title={edited ? "请先保存修订" : "沿用后仍需提交核验"}
                onClick={() => {
                  if (
                    confirm(
                      "已对照当前编号图逐项校对 T1–T5，确认每个号码都指向正确区域？沿用后仍需提交核验。",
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
                      notify("已沿用人工文字，请提交核验");
                    });
                }}
              >
                已按新标注校对，沿用人工文字
              </button>
            )}
            {s.assessment?.proposal && (
              <div className="readings">
                <b>对照建议 · 已保留人工文字</b>
                <button
                  className="wide"
                  disabled={!!busy || edited}
                  onClick={() => {
                    if (
                      confirm("将当前文字替换为本次建议并保留历史，确认采用？")
                    )
                      run("采用建议", async () => {
                        await api(p + "/adopt?version=" + s.version, "POST");
                        await reload();
                        notify("已采用建议，请核验");
                      });
                  }}
                >
                  采用建议
                </button>
              </div>
            )}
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
                    rows={i === 4 ? 6 : 3}
                    disabled={!!busy}
                    value={review.answers[k] || ""}
                    onChange={(e) =>
                      change({
                        answers: { ...review.answers, [k]: e.target.value },
                      })
                    }
                  />
                </label>
              );
            })}
          </section>
          <section>
            <h3>
              <Check />
              人工审核
            </h3>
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
              审核状态 · 数字键 1–5
              <select
                aria-label="审核选择"
                disabled={!!busy}
                value={review.status}
                onChange={(e) => change({ status: e.target.value })}
              >
                {statuses.map((k, i) => (
                  <option key={k} value={k}>
                    {i + 1} · {labels[k]}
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
            {s.review.reviewer && <small>上次审核 · {s.review.reviewer}</small>}
            <textarea
              aria-label="审核备注"
              placeholder="审核备注或证据位置"
              disabled={!!busy}
              value={review.notes}
              onChange={(e) => change({ notes: e.target.value })}
            />
            <button
              className="wide primary"
              disabled={
                !!busy ||
                drawing ||
                (review.status === "Abstain" && !review.abstention_type)
              }
              onClick={() => saveReview()}
            >
              <Save />
              保存审核
            </button>
            <button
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
                      case_type: review.abstention_type || review.scene,
                      summary_text: review.answers.T5 || review.notes,
                    },
                  );
                  await reload();
                  notify("已收录案例");
                })
              }
            >
              <BookPlus />
              {s.derived.rag_case_sync ? "更新知识案例" : "收录为知识案例"}
            </button>
          </section>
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
