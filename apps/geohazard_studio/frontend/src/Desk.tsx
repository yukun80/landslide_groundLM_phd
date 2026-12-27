import { useEffect, useRef, useState } from "react";
import { ArrowRight } from "lucide-react";
import {
  api,
  disposition,
  flagNames,
  isPaidProvider,
  providerLabel,
  Candidate,
  EditAction,
  Notify,
  observationPath,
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
import { useFragments } from "./useFragments";

export type DeskProps = {
  s: Sample;
  page: number;
  setPage: (p: number) => void;
  config: Settings;
  notify: Notify;
  update: (s: Sample) => void;
  nextMask?: (action: "advance" | "skip") => Promise<void>;
  sourceReview?: import("./maskQueue").ReviewContext;
  setSaving: (v: boolean) => void;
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
    [reason, note] = useState("");
  const active = useRef(true),
    working = useRef(false);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  const [footer, footerRef] = useState<HTMLDivElement | null>(null);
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
  const fragments = useFragments(s, candidate);
  const [checked, check] = useState<Set<number>>(new Set());
  const [onlyChecked, isolate] = useState(false);
  const checking = checked.size > 0;
  useEffect(() => {
    check(new Set());
    isolate(false);
  }, [
    page,
    s.id,
    s.version,
    s.hazard_type,
    newLabel,
    candidate,
    fragments.area,
    fragments.enabled,
  ]);
  useEffect(() => {
    if (!checking) isolate(false);
  }, [checking]);
  const temporary =
    !!candidate && (!s.candidate || candidate.candidate !== s.candidate);
  const drawing = draft || temporary;
  const p = pathOf(s),
    expired = stale(s);
  useEffect(() => {
    let alive = true;
    locate(undefined);
    api(observationPath(s, "gis"))
      .then((v) => {
        if (alive) locate(v);
      })
      .catch((e) => {
        if (alive) notify(String(e), true);
      });
    return () => {
      alive = false;
    };
  }, [s.id, s.hazard_type, s.version]);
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
    setDirty(edited || drawing);
  }, [edited, drawing]);
  const run: Runner = async (title, fn) => {
    if (working.current) return;
    working.current = true;
    props.setSaving(true);
    wait(title);
    try {
      await fn();
    } catch (e) {
      notify(String(e), true);
    } finally {
      working.current = false;
      props.setSaving(false);
      wait("");
    }
  };
  async function reload() {
    update(await api(p));
  }
  function edit(change: EditAction) {
    if (checking && change.action !== "delete_many") return;
    if (edited && !confirm("当前文字尚未保存，继续将放弃未保存内容。")) return;
    run("保存标注", async () => {
      const next = await api<Sample>(p + "/instances", "POST", {
        revision: s.revision,
        version: s.version,
        ...change,
      });
      if (!active.current) return;
      preview(undefined);
      mark(false);
      update(next);
      notify(
        change.action === "delete_many"
          ? "已删除 " + change.instance_ids!.length + " 个实例，可一次撤销"
          : "已保存第 " + next.revision + " 版 · 原始文件保持不变",
      );
    });
  }
  const observeReason =
    busy ||
    (checking && "请先取消勾选或完成删除") ||
    (s.running
      ? "该图正在处理，请刷新后重试"
      : edited || draft
        ? "请先保存或取消编辑"
        : candidate || s.candidate
          ? "请先采用或取消候选"
          : ["quarantined", "excluded_invalid"].includes(s.triage_status) ||
              s.review.status === "Rejected"
            ? "请先完成隔离或拒绝状态处置"
            : ["Approved", "Abstain"].includes(s.review.status)
              ? "已核验，须先明确改为修订中"
              : s.original_missing &&
                  !s.working_instances.length &&
                  s.triage_status === "active"
                ? "请先补标或处置缺失掩膜"
                : "");
  function observe(renumber = false) {
    if (observeReason) return;
    if (
      renumber &&
      !confirm(
        "切换当前灾种的编号并更新统计和编号图？原文字会保留，引用的编号和关联案例需重新核对。",
      )
    )
      return;
    run("更新观测结果", async () => {
      const res = await api<{ sample: Sample; facts: { mask_pixels: number } }>(
        p + "/observations",
        "POST",
        {
          version: s.version,
          revision: s.revision,
          hazard_type: s.hazard_type,
          mask_revision_hash: s.mask_revision_hash,
          renumber,
        },
      );
      if (
        !active.current ||
        res.sample.id !== s.id ||
        res.sample.hazard_type !== s.hazard_type
      )
        return;
      update(res.sample);
      locate((g: any) => ({
        ...g,
        facts: res.facts,
        vectors: g?.vectors || [],
      }));
      notify("统计和编号图已更新 · " + res.facts.mask_pixels + " 像素");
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
    const paid = isPaidProvider(config, provider);
    if (
      !simulate &&
      paid &&
      !confirm(
        "将向 " +
          providerLabel(config, provider) +
          " 发送本张纯光学轮廓图与视觉填槽提示词，按配置计费。确认发送？",
      )
    )
      return;
    run("生成研判文字", async () => {
      try {
        const result = await api<{ outcome: string }>(
          p +
            "/draft?revision=" +
            s.revision +
            "&version=" +
            s.version +
            "&provider=" +
            encodeURIComponent(provider) +
            "&simulate=" +
            simulate +
            "&confirm_upload=" +
            paid,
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
        minimum={fragments.minimum}
        candidateMask={fragments.mask}
        checked={checked}
        onlyChecked={onlyChecked}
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
          {s.running && (
            <button
              disabled={!!busy || edited || draft || !!candidate}
              onClick={() => run("重读记录", reload)}
            >
              重读处理状态
            </button>
          )}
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
                disabled={
                  !!busy || edited || draft || !!candidate || !!s.candidate
                }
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
              <button
                className="danger"
                disabled={
                  !!busy ||
                  !reason ||
                  checking ||
                  drawing ||
                  edited ||
                  s.triage_status === "excluded_invalid"
                }
                onClick={() =>
                  run("排除", async () => {
                    await api("/triage", "POST", {
                      ids: [s.id],
                      versions: { [s.id]: s.version },
                      reason,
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
        {s.legacy_numbers && (
          <div className="note">
            当前灾种沿用旧图和原文的编号。
            {["Approved", "Abstain"].includes(s.review.status)
              ? "如需切换，请先改为修订中并保存。"
              : "可在实例列表下方切换为连续编号。"}
          </div>
        )}
        {!!expired.length &&
          !["excluded_invalid", "quarantined"].includes(s.triage_status) && (
            <div className="note stale">
              <strong>
                已过期 · {expired.map((k) => titles[k]).join("、")}
              </strong>
              {expired.includes("annotations") && (
                <p>
                  请在空间与研判起草或复核文字。
                  {Object.keys(s.review.answers).length > 0 &&
                    "旧文字中的同一号码可能已指向其他区域。"}
                </p>
              )}
              {expired.includes("rag_case_sync") && (
                <p>重新审核后，请更新或移除关联案例。</p>
              )}
            </div>
          )}
        {!!s.text_warning && <div className="note">{s.text_warning}</div>}
        {page === 1 && (
          <InstanceListPanel
            hazards={config.hazards}
            fragments={fragments}
            checked={checked}
            check={check}
            onlyChecked={onlyChecked}
            isolate={isolate}
            pendingEdit={draft || edited}
            observe={observe}
            observeReason={observeReason}
            discard={() =>
              s.candidate && !temporary
                ? run("取消候选", async () => {
                    update(
                      await api(
                        p +
                          "/candidate?version=" +
                          s.version +
                          "&key=" +
                          s.candidate,
                        "DELETE",
                      ),
                    );
                    preview(undefined);
                  })
                : s.candidate
                  ? run("还原已有候选", async () => {
                      const saved = await api(p + "/candidate");
                      preview({ mask: saved.mask, candidate: s.candidate });
                    })
                  : preview(undefined)
            }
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
          >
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
                sourceReview={props.sourceReview}
                next={props.nextMask}
                footer={footer}
                disabled={
                  !!busy || edited || drawing || checking || !!s.running
                }
              />
            )}
          </InstanceListPanel>
        )}
        <AnnotationAuditPane
          {...props}
          {...{
            run,
            reload,
            geo,
            drawing,
            busy: checking ? "正在勾选实例" : busy,
            provider,
            choose,
            simulate,
            mock,
            refresh,
            edited,
            mark,
          }}
        />
        {page === 1 && <div ref={footerRef} className="maskFooter" />}
      </aside>
    </div>
  );
}
