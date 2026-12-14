import { useEffect, useState } from "react";
import { ArrowRight, RefreshCw } from "lucide-react";
import {
  api,
  disposition,
  flagNames,
  Candidate,
  EditAction,
  Notify,
  pathOf,
  preferred,
  Sample,
  Settings,
  stale,
} from "./api";
import { RefinementPanel, Suggestion } from "./RefinementPanel";
import { MultiSourceCanvas } from "./MultiSourceCanvas";
import { InstanceListPanel } from "./InstanceListPanel";
import { AnnotationAuditPane } from "./AnnotationAuditPane";

export type DeskProps = {
  s: Sample;
  page: number;
  setPage: (p: number) => void;
  config: Settings;
  notify: Notify;
  update: (s: Sample) => void;
  nextMask: () => Promise<void>;
  setDirty: (v: boolean) => void;
};
export type Runner = (title: string, action: () => Promise<void>) => void;
const titles: Record<string, string> = {
  atomic_facts: "统计",
  som_preview: "编号图",
  annotations: "文字",
  rag_case_sync: "案例",
};
export function Desk(props: DeskProps) {
  const { s, page, setPage, update, notify, config, setDirty } = props;
  const [newLabel, label] = useState(s.hazard_type),
    [reason, note] = useState(""),
    [reviewer, sign] = useState(s.review.reviewer);
  const [differences, overlay] = useState<Suggestion[]>([]);
  const [selected, pick] = useState<number>(),
    [hidden, hide] = useState<number[]>([]),
    [original, compare] = useState(false);
  const [candidate, preview] = useState<Candidate>(),
    [draft, setDraft] = useState(false),
    [edited, mark] = useState(false);
  const [geo, locate] = useState<any>(),
    [busy, wait] = useState(""),
    [provider, choose] = useState(preferred(config));
  const [simulate, mock] = useState(s.simulated || config.test_profile);
  const p = pathOf(s),
    expired = stale(s);
  useEffect(() => {
    let alive = true;
    locate(undefined);
    api(p + "/gis")
      .then((v) => {
        if (alive) locate(v);
      })
      .catch((e) => notify(String(e), true));
    return () => {
      alive = false;
    };
  }, [s.version]);
  useEffect(() => {
    let alive = true;
    preview(undefined);
    pick(undefined);
    hide([]);
    if (s.candidate)
      api(p + "/candidate")
        .then((v) => {
          if (alive) preview({ mask: v.mask, candidate: s.candidate });
        })
        .catch((e) => notify(String(e), true));
    return () => {
      alive = false;
    };
  }, [s.revision, s.candidate]);
  useEffect(() => {
    setDirty(edited || draft || (!!candidate && !s.candidate));
  }, [edited, draft, candidate]);
  const run: Runner = async (title, fn) => {
    if (busy) return;
    wait(title);
    try {
      await fn();
    } catch (e) {
      notify(String(e), true);
    } finally {
      wait("");
    }
  };
  async function reload() {
    update(await api(p));
  }
  function edit(change: EditAction) {
    if (edited && !confirm("当前文字尚未保存，继续将放弃未保存内容。")) return;
    run("保存标注", async () => {
      const next = await api<Sample>(p + "/instances", "POST", {
        revision: s.revision,
        editor: s.review.reviewer,
        ...change,
      });
      preview(undefined);
      mark(false);
      update(next);
      notify("已保存第 " + next.revision + " 版 · 原始文件保持不变");
    });
  }
  function refresh() {
    if (edited) {
      notify("请先保存人工修订，再生成对照建议", true);
      return;
    }
    if (["Approved", "Abstain"].includes(s.review.status)) {
      notify("已核验，请先保存为修订中", true);
      return;
    }
    if (
      !simulate &&
      provider === "deepseek_vision" &&
      !confirm(
        "将向 DeepSeek 发送本张光学图、编号及辅助图层、提示词和观测事实，按量计费。确认发送？",
      )
    )
      return;
    run("刷新统计与文字", async () => {
      try {
        const result = await api<{ outcome: string }>(
          p +
            "/refresh?revision=" +
            s.revision +
            "&version=" +
            s.version +
            "&provider=" +
            provider +
            "&simulate=" +
            simulate +
            "&confirm_upload=" +
            (provider === "deepseek_vision"),
          "POST",
        );
        mark(false);
        notify(
          result.outcome === "suggested"
            ? "已保留人工文字，请对照新建议"
            : "草稿已生成，请逐项核验",
        );
      } finally {
        await reload();
      }
    });
  }
  return (
    <div className="desk">
      <MultiSourceCanvas
        key={s.id + "-" + s.revision}
        {...{
          s,
          busy,
          run,
          provider,
          simulate,
          geo,
          selected,
          pick,
          hidden,
          original,
          candidate,
          preview,
          edit,
          notify,
          setDraft,
          differences,
          config,
        }}
      />
      <aside>
        <div className="sidehead">
          <h2>{page === 1 ? "实例与精修" : "空间与研判"}</h2>
          <button onClick={() => setPage(page === 1 ? 2 : 1)}>
            {page === 1 ? "研判" : "精修"} <ArrowRight />
          </button>
        </div>
        <div className="hazardTools">
          <div className="row">
            <b>
              {config.hazards[s.hazard_type]?.name} ·{" "}
              {disposition[s.triage_status]}
            </b>
            {s.hazard_types.length > 1 && (
              <select
                aria-label="当前研判灾种"
                value={s.hazard_type}
                disabled={!!busy || edited || draft}
                onChange={(e) =>
                  run("切换灾种", async () =>
                    update(
                      await api(
                        p +
                          "/hazard?version=" +
                          s.version +
                          "&code=" +
                          e.target.value,
                        "PUT",
                      ),
                    ),
                  )
                }
              >
                {s.hazard_types.map((k) => (
                  <option key={k} value={k}>
                    {config.hazards[k]?.name}
                  </option>
                ))}
              </select>
            )}
          </div>
          {page === 1 && (
            <label className="inline">
              新实例类别
              <select
                aria-label="新实例类别"
                value={newLabel}
                onChange={(e) => label(e.target.value)}
              >
                {Object.values(config.hazards).map((h) => (
                  <option key={h.code} value={h.code}>
                    {h.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          {s.triage_status === "quarantined" && (
            <small>先在隔离审核区处置，才能生成文字与导出。</small>
          )}
          <details>
            <summary>排除此低质样本</summary>
            <div className="actions">
              <select
                aria-label="排除原因"
                value={reason}
                onChange={(e) => note(e.target.value)}
              >
                <option value="">选择原因</option>
                {Object.values(flagNames).map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
              <input
                aria-label="处理人"
                value={reviewer}
                placeholder="处理人"
                onChange={(e) => sign(e.target.value)}
              />
              <button
                className="danger"
                disabled={!!busy || !reason || !reviewer.trim()}
                onClick={() =>
                  run("排除", async () => {
                    await api("/triage", "POST", {
                      ids: [s.id],
                      versions: { [s.id]: s.version },
                      reason,
                      reviewer,
                      status: "excluded_invalid",
                    });
                    await reload();
                    notify("已排除，可在隔离审核区恢复");
                  })
                }
              >
                确认排除
              </button>
            </div>
          </details>
        </div>
        {s.simulated && <div className="note">含模拟结果 · 仅供流程测试</div>}
        {!!expired.length &&
          !["excluded_invalid", "quarantined"].includes(s.triage_status) && (
            <div className="note stale">
              <strong>
                已过期 · {expired.map((k) => titles[k]).join("、")}
              </strong>
              {expired.some((k) => k !== "rag_case_sync") ? (
                <button disabled={!!busy} onClick={refresh}>
                  <RefreshCw />
                  一键刷新
                </button>
              ) : (
                <p>重新审核后，请更新或移除关联案例。</p>
              )}
            </div>
          )}
        {!!s.text_warning && <div className="note">{s.text_warning}</div>}
        {page === 1 && s.triage_status !== "excluded_invalid" && (
          <>
            {config.refinement_version && (
              <RefinementPanel
                {...{
                  s,
                  selected,
                  pick,
                  update,
                  notify,
                  run,
                  simulate,
                  config,
                  overlay,
                }}
                next={props.nextMask}
                disabled={
                  !!busy || edited || draft || !!(candidate && !s.candidate)
                }
              />
            )}
            <InstanceListPanel
              hazards={config.hazards}
              newLabel={newLabel}
              {...{
                s,
                selected,
                pick,
                hidden,
                hide,
                original,
                compare,
                edit,
                busy,
                candidate,
                preview,
                testProfile: config.test_profile,
                simulate,
                mock,
              }}
            />
          </>
        )}
        <AnnotationAuditPane
          {...props}
          {...{
            run,
            reload,
            geo,
            busy,
            provider,
            choose,
            simulate,
            mock,
            refresh,
            edited,
            mark,
          }}
        />
      </aside>
    </div>
  );
}
