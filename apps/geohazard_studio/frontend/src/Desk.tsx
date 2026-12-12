import { useEffect, useState } from "react";
import { ArrowRight, RefreshCw } from "lucide-react";
import {
  api,
  Candidate,
  EditAction,
  Notify,
  pathOf,
  Sample,
  Settings,
  stale,
} from "./api";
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
  const [selected, pick] = useState<number>(),
    [hidden, hide] = useState<number[]>([]),
    [original, compare] = useState(false);
  const [candidate, preview] = useState<Candidate>(),
    [draft, setDraft] = useState(false),
    [edited, mark] = useState(false);
  const [geo, locate] = useState<any>(),
    [busy, wait] = useState(""),
    [provider, choose] = useState(s.provider);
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
    if (edited && !confirm("将替换表单中的未保存文字，继续？")) return;
    if (
      !simulate &&
      ["gemini", "openai", "qwen_deepseek", "xiaomi_deepseek"].includes(
        provider,
      ) &&
      !confirm(
        provider.endsWith("deepseek")
          ? "仅发送文字观察与事实给 DeepSeek，按额度计费。"
          : "将编号图和事实发往云端视觉服务，按额度计费。",
      )
    )
      return;
    run("刷新统计与文字", async () => {
      try {
        await api(
          p +
            "/refresh?revision=" +
            s.revision +
            "&provider=" +
            provider +
            "&simulate=" +
            simulate,
          "POST",
        );
        mark(false);
        notify("统计、编号图与文字已刷新，请重新核验");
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
        {s.simulated && <div className="note">含模拟结果 · 仅供流程测试</div>}
        {!!expired.length && (
          <div className="note stale">
            <strong>已过期 · {expired.map((k) => titles[k]).join("、")}</strong>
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
        {page === 1 && (
          <InstanceListPanel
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
