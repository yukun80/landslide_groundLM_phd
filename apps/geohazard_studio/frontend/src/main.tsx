import {
  lastQueue,
  membership,
  MaskQueue,
  progress,
  remember,
} from "./maskQueue";
import { usePageSize } from "./Paging";
import { SourceReview, ReviewEntry, ReceiptItem } from "./SourceReview";
import "./styles/solo.css";
import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  MountainSnow,
  Grid2x2,
  ScanLine,
  MapPinned,
  Library,
  Check,
  ChevronRight,
  ChevronLeft,
  AlertCircle,
  Layers,
} from "lucide-react";
import { SampleListPane, emptyFilters, Filters, Page } from "./SampleListPane";
import { ImportDialog } from "./ImportDialog";
import { Receipt, receiptText } from "./SourceImport";
import { BatchJobDrawer } from "./BatchJobDrawer";
import { api, labels, Sample, sampleBadge, Settings, name } from "./api";
import "./styles/tokens.css";
import { StudioTools, ToolNav } from "./StudioTools";
import { Desk } from "./Desk";
import { Knowledge } from "./Knowledge";
import "./style.css";

const nav = ["样本库", "标注工作台", "空间与研判", "知识库与导出"];
const icons = [Grid2x2, ScanLine, MapPinned, Library];
function App() {
  const [page, setPage] = useState(0),
    [sample, select] = useState<Sample>(),
    [drawer, draw] = useState(false),
    [config, configure] = useState<Settings>(),
    [modal, show] = useState(false),
    [jobId, focusJob] = useState(""),
    [lastImport, receipt] = useState<Receipt>(),
    [editId, edit] = useState(""),
    [toast, setToast] = useState({ text: "", error: false });
  const [size, resize] = usePageSize("library");
  const [queue, setQueue] = useState<MaskQueue>();
  const [saving, setSaving] = useState(false);
  const last =
    page === 0 && config ? lastQueue(config.test_profile_id) : undefined;
  const [entry, reviewSource] = useState<ReviewEntry>();
  const [undoReceipt, linkUndo] = useState<ReceiptItem & { sid: string }>();
  const navigation = useRef(0);
  // 重访暂跳列表时，区分此前跳过与本轮仍想稍后处理的图片。
  const deferred = useRef(new Set<string>());
  useEffect(() => {
    deferred.current.clear();
  }, [queue]);
  const [filters, filter] = useState(emptyFilters),
    [number, turn] = useState(1),
    [tick, refresh] = useState(0),
    [loadedTick, loaded] = useState(-1);
  const [result, setResult] = useState<Page>({
    page: 1,
    items: [],
    sources: {},
    counts: { total: 0, passed: 0 },
    total: 0,
  });
  // 工作台跨页与列表翻页同步清空旧卡片，避免回到列表时沿用上一页的编号和选择。
  function libraryPage(n: number) {
    setResult((r) => ({ ...r, page: n, items: [] }));
    turn(n);
  }
  const change = (key: keyof Filters, value: string) => {
    filter((f) => ({
      ...f,
      [key]: value,
      ...(key === "mask_filter" && value ? { sort: "mask" } : {}),
    }));
    libraryPage(1);
  };
  const fetchPage = (num: number, f = filters) =>
    api<Page>(
      "/samples?page=" +
        num +
        "&page_size=" +
        size +
        "&" +
        new URLSearchParams({ ...f, source: "", source_key: f.source }),
    );
  const [dirty, setDirty] = useState(false);
  const notify = (text: string, error = false) => setToast({ text, error });
  const init = () => refresh((k) => k + 1);
  const cohortVersion = config ? (config.cohort_api_version ?? 0) : null;
  const assessmentVersion = config?.assessment_version;
  const refinementVersion = config?.refinement_version;
  useEffect(() => {
    let live = true;
    async function reconnect() {
      try {
        const settings = await api<Settings>("/settings");
        if (
          live &&
          ((settings.cohort_api_version ?? 0) !== cohortVersion ||
            settings.assessment_version !== assessmentVersion ||
            settings.refinement_version !== refinementVersion)
        )
          init();
      } catch (e) {
        if (live) notify(String(e), true);
      }
    }
    window.addEventListener("focus", reconnect);
    window.addEventListener("online", reconnect);
    return () => {
      live = false;
      window.removeEventListener("focus", reconnect);
      window.removeEventListener("online", reconnect);
    };
  }, [cohortVersion, assessmentVersion, refinementVersion]);
  useEffect(() => {
    if (!("BroadcastChannel" in window)) return;
    const channel = new BroadcastChannel("studio-cohorts");
    channel.onmessage = init;
    return () => channel.close();
  }, []);
  const lostCohort = !!(
    config &&
    filters.cohort_id &&
    !config.cohorts.some((c) => c.cohort_id === filters.cohort_id)
  );
  useEffect(() => {
    if (!lostCohort) return;
    if (entry) return;
    if (page === 1 || page === 2) {
      notify("此工作集已移除。当前标注仍可保存，请返回样本库重新选择。", true);
    } else {
      change("cohort_id", "");
      notify("工作集已移除，已解除样本库的工作集筛选");
    }
  }, [lostCohort, page]);
  useEffect(() => {
    let live = true;
    Promise.all([
      api<Settings>("/settings"),
      api("/sources"),
      api("/hazards"),
      api("/cohorts"),
    ])
      .then(([settings, sources, hazards, cohorts]) => {
        if (!live) return;
        configure({ ...settings, sources, hazards, cohorts });
        loaded(tick);
      })
      .catch((e) => notify(String(e), true));
    return () => {
      live = false;
    };
  }, [tick]);
  useEffect(() => {
    // 刷新时先确认原工作集仍可用，避免向已移除的名单请求样本。
    if (lostCohort || loadedTick !== tick) return;
    let active = true;
    const timer = setTimeout(() => {
      fetchPage(number)
        .then((r) => {
          if (!active) return;
          const last = Math.max(1, Math.ceil(r.total / size));
          if (number > last) {
            libraryPage(last);
            return;
          }
          setResult(r);
        })
        .catch((e) => notify(String(e), true));
    }, 120);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [filters, number, tick, loadedTick, lostCohort, size]);
  useEffect(() => {
    const id = setTimeout(() => setToast({ text: "", error: false }), 5500);
    return () => clearTimeout(id);
  }, [toast]);
  useEffect(() => {
    const leave = (e: BeforeUnloadEvent) => {
      if (dirty) e.preventDefault();
    };
    window.addEventListener("beforeunload", leave);
    return () => window.removeEventListener("beforeunload", leave);
  }, [dirty]);
  const index = sample && queue ? queue.order.indexOf(sample.id) : -1;
  useEffect(() => {
    if (
      !sample ||
      entry ||
      queue ||
      undoReceipt ||
      config?.refinement_version !== 4
    )
      return;
    let live = true;
    const base = { filters, ids: [], workspace: config.test_profile_id };
    membership(base)
      .then((list) => {
        if (live && list.has(sample.id))
          setQueue({
            ...base,
            order: [...list.keys()],
            title: "样本库",
            group: "",
            risk: "",
          });
      })
      .catch((e) => {
        if (live) notify(String(e), true);
      });
    return () => {
      live = false;
    };
  }, [
    sample?.id,
    filters,
    entry,
    queue,
    undoReceipt,
    config?.refinement_version,
  ]);
  useEffect(() => {
    if (sample && queue && index >= 0) remember(queue, sample.id);
  }, [sample?.id, queue]);

  async function go(p: number, s?: Sample, confirmed = false) {
    if (saving && !confirmed) {
      notify("请等待当前操作完成", true);
      return;
    }
    if (p !== 4) edit("");
    if (page === 9 && !s && (p === 1 || p === 2)) {
      notify("请从一张差异图进入单图细修");
      return;
    }
    const next = s || sample || result.items[0];
    if (
      !confirmed &&
      dirty &&
      ((s && s.id !== sample?.id) || p === 0 || p >= 3) &&
      !confirm("尚有未保存的修改，确认离开？")
    )
      return;
    const request = ++navigation.current;
    try {
      if (p === 1 || p === 2) {
        if (!next) {
          show(true);
          return;
        }
        if (next.quality_metrics?.readable === false) {
          notify("文件无法读取，请在隔离审核区处置", true);
          return;
        }
        if (!sample || sample.id !== next.id || page === 0 || page >= 3) {
          const fresh = await api<Sample>("/samples/" + next.id);
          if (request !== navigation.current) return;
          select(fresh);
          setDirty(false);
        }
      } else {
        setDirty(false);
        init();
        select(undefined);
        setQueue(undefined);
        if (p !== 9) reviewSource(undefined);
        linkUndo(undefined);
      }
      setToast({ text: "", error: false });
      setPage(p);
      window.scrollTo(0, 0);
    } catch (e) {
      notify(String(e), true);
    }
  }
  function openSource(
    ids: string[] = [],
    cohort?: string,
    task?: string,
    source?: string,
  ) {
    if (dirty) {
      notify("请先保存或取消编辑", true);
      return;
    }
    if (config?.refinement_version !== 4) {
      notify("请先重启后台再使用按来源精修", true);
      return;
    }
    draw(false);
    const scope = task
      ? {
          ...emptyFilters,
          job: task,
          cohort_id: cohort || "*",
          source: source || "",
        }
      : { ...filters, cohort_id: cohort ?? filters.cohort_id };
    const keys = new Set(
      result.items
        .filter((i) => ids.includes(i.id))
        .map((i) => (i.source_id ? "id:" + i.source_id : "name:" + i.source)),
    );
    if (keys.size === 1) scope.source = Array.from(keys)[0];
    reviewSource({ filters: scope, ids, nonce: Date.now() });
    go(9);
  }
  async function startReview() {
    try {
      const r = await fetchPage(1, filters);
      if (!r.total) {
        notify("当前筛选范围暂无样本");
        return;
      }
      turn(1);
      setResult(r);
      const first = r.items[0];
      go(first.mask_state === "confirmed" ? 2 : 1, first);
    } catch (e) {
      notify(String(e), true);
    }
  }
  async function move(action: "advance" | "skip" | number) {
    if (!queue || !sample || index < 0) return;
    if (action !== "advance" && (dirty || saving)) {
      notify("请先完成或取消当前操作", true);
      return;
    }
    const seq = ++navigation.current;
    try {
      const members = await membership(queue);
      if (seq !== navigation.current) return;
      const { order } = queue;
      const skipped = new Set(
        progress(queue).skipped.filter(
          (id) => members.has(id) && members.get(id) !== "confirmed",
        ),
      );
      let id: string | undefined;
      if (typeof action === "number") {
        id = order[index + action];
        if (!id) return;
        if (!members.has(id)) {
          const previous = await api<Sample>("/samples/" + id);
          if (seq !== navigation.current) return;
          if (previous.mask_state !== "confirmed")
            throw Error("图片范围已变化，请返回列表重新核对");
        }
      } else {
        if (action === "skip") {
          skipped.add(sample.id);
          deferred.current.add(sample.id);
        } else {
          skipped.delete(sample.id);
          deferred.current.delete(sample.id);
        }
        const pending = order.filter(
          (sid) =>
            members.has(sid) &&
            !["blocked", "confirmed"].includes(members.get(sid)!),
        );
        const options = new Set(
          pending.filter(
            (sid) =>
              !(queue.group === "skipped" ? deferred.current : skipped).has(
                sid,
              ),
          ),
        );
        id = [...order.slice(index + 1), ...order.slice(0, index)].find((sid) =>
          options.has(sid),
        );
        remember(queue, id || sample.id, [...skipped]);
        if (!id) {
          await go(entry ? 9 : 0, undefined, true);
          notify(
            pending.length
              ? "本轮已结束，仍有 " +
                  pending.length +
                  " 张待核对，含暂时跳过的图片。"
              : "当前范围核对完毕",
          );
          return;
        }
      }
      if (!entry) {
        const position = [...members.keys()].indexOf(id);
        if (position >= 0) libraryPage(Math.floor(position / size) + 1);
      }
      await go(page, { id } as Sample, true);
    } catch (e) {
      notify(
        (action === "advance" ? "本图已确认，未能切换。" : "") + String(e),
        true,
      );
    }
  }
  function openJobs(id = "") {
    focusJob(id);
    init();
    draw(true);
  }
  function imported(r: Receipt) {
    show(false);
    init();
    if (r.background) {
      openJobs(r.job);
      return;
    }
    receipt(r);
    notify(receiptText(r), !!r.failed);
  }
  function viewJob(id: string, masks = false, cohort_id = "") {
    if (dirty && !confirm("尚有未保存的修改，确认离开？")) return;
    draw(false);
    receipt(undefined);
    filter({
      ...emptyFilters,
      job: id,
      cohort_id,
      ...(masks ? { sort: "mask", mask_filter: id ? "" : "pending" } : {}),
    });
    libraryPage(1);
    go(0, undefined, true);
  }
  return (
    <>
      <header>
        <div className="brand">
          <div className="logo">
            <MountainSnow size={25} />
          </div>
          GeoHazard <b>Studio</b>
        </div>
        <nav>
          {nav.map((n, i) => {
            const Icon = icons[i];
            return (
              <button
                key={n}
                className={page === i ? "active" : ""}
                onClick={() => go(i)}
              >
                <Icon size={17} />
                {n}
              </button>
            );
          })}
        </nav>
        <button className="batch" onClick={() => openJobs()}>
          <Layers />
          批量任务
        </button>
        <div className="conn">
          <i />
          {config?.test_profile
            ? "隔离测试"
            : config?.offline
              ? "离线工作区"
              : "本地工作区"}{" "}
          <small>V1.0</small>
        </div>
      </header>
      {(page === 0 || page >= 3) && <ToolNav page={page} go={go} />}
      {config && entry && (
        <div hidden={page !== 9}>
          <SourceReview
            key={entry.nonce}
            entry={entry}
            active={page === 9}
            config={config}
            notify={notify}
            reload={init}
            exit={() => go(0)}
            showJob={openJobs}
            open={(sid, scope) => {
              setQueue(scope);
              linkUndo(undefined);
              go(1, { id: sid } as Sample);
            }}
          />
        </div>
      )}
      {page === 9 ? null : page >= 4 ? (
        config && (
          <StudioTools
            page={page}
            editId={editId}
            imported={imported}
            config={config}
            reload={init}
            reviewCohort={(id) => {
              filter({ ...emptyFilters, cohort_id: id });
              libraryPage(1);
              go(0);
            }}
            go={go}
            notify={notify}
          />
        )
      ) : page === 0 ? (
        <>
          {lastImport && (
            <div className="receipt actions">
              <span>{receiptText(lastImport)}</span>
              <button onClick={() => viewJob(lastImport.job)}>
                查看本次样本
              </button>
              <button onClick={() => openJobs(lastImport.job)}>任务详情</button>
              <button onClick={() => receipt(undefined)}>收起</button>
            </div>
          )}
          {last && config?.refinement_version === 4 && (
            <div className="actions resumeQueue">
              <button
                onClick={() => {
                  reviewSource({ ...last, nonce: Date.now() });
                  go(9);
                }}
              >
                继续上次核对 · {last.title}
              </button>
              <small>
                {last.filters.cohort_id === "*"
                  ? "全库活跃样本"
                  : config.cohorts.find(
                      (c) => c.cohort_id === last.filters.cohort_id,
                    )?.name || "原工作集已移除"}{" "}
                · 返回原筛选范围
              </small>
            </div>
          )}
          <SampleListPane
            cohorts={config?.cohorts || []}
            hazards={config?.hazards || {}}
            result={result}
            filters={filters}
            change={change}
            size={size}
            refine={(ids) => openSource(ids)}
            resize={(n) => {
              resize(n);
              libraryPage(1);
            }}
            turn={(n) => {
              libraryPage(n);
              window.scrollTo(0, 0);
            }}
            open={(s) => go(1, s)}
            show={() => show(true)}
            reload={init}
            start={startReview}
          />
        </>
      ) : page === 3 ? (
        config && (
          <Knowledge config={config} notify={notify} openExport={() => go(7)} />
        )
      ) : (
        sample && (
          <>
            <div className="crumb">
              <button onClick={() => go(entry ? 9 : 0)}>
                {entry ? "返回来源精修" : "样本库"}
              </button>
              {undoReceipt?.sid === sample.id && (
                <button
                  className="danger"
                  disabled={
                    dirty || sample.version !== undoReceipt.after_version
                  }
                  title={
                    sample.version !== undoReceipt.after_version
                      ? "有后续操作，无法撤销本批决定"
                      : ""
                  }
                  onClick={async () => {
                    if (
                      !confirm(
                        "撤回本批对这张图的决定，仅采用建议时回退掩膜。继续吗？",
                      )
                    )
                      return;
                    try {
                      const saved = await api<Sample>(
                        "/jobs/" +
                          undoReceipt.job +
                          "/items/" +
                          undoReceipt.seq +
                          "/undo",
                        "POST",
                      );
                      select((cur) => (cur?.id === saved.id ? saved : cur));
                      linkUndo(undefined);
                      notify("已撤销本批精修，请重新核对");
                    } catch (e) {
                      notify(String(e), true);
                    }
                  }}
                >
                  {undoReceipt.decision === "keep"
                    ? "撤回本批确认"
                    : "撤销本批精修"}
                </button>
              )}
              <ChevronRight />
              <b>{sample.source}</b>
              <span title={sample.key}>{name(sample)}</span>
              {page === 1 ? (
                <span
                  className={
                    "status " +
                    (sample.mask_state === "confirmed" ? "Approved" : "Pending")
                  }
                >
                  {sample.mask_state === "confirmed"
                    ? "掩膜已确认"
                    : sample.mask_state === "blocked"
                      ? "掩膜已拦截"
                      : "掩膜待核对"}
                </span>
              ) : (
                (() => {
                  const badge = sampleBadge(sample);
                  return (
                    <span className={"status " + badge.tone}>
                      {badge.label}
                    </span>
                  );
                })()
              )}
              {queue && index >= 0 && (
                <div className="row">
                  {entry && <small>{queue.title}</small>}
                  <button
                    title="上一例"
                    disabled={saving || index === 0}
                    onClick={() => move(-1)}
                  >
                    <ChevronLeft />
                    上一张
                  </button>
                  <span title={queue.title}>
                    {index + 1} / {queue.order.length}
                  </span>
                  <button
                    title="下一例"
                    disabled={saving || index + 1 >= queue.order.length}
                    onClick={() => move(1)}
                  >
                    下一张
                    <ChevronRight />
                  </button>
                </div>
              )}
            </div>
            <Desk
              key={sample.id + "-" + sample.hazard_type}
              s={sample}
              page={page}
              setPage={go}
              config={config!}
              notify={notify}
              nextMask={queue && index >= 0 ? move : undefined}
              sourceReview={queue?.review}
              setSaving={(value) => {
                if (value) navigation.current++;
                setSaving(value);
              }}
              update={(fresh) =>
                select((cur) =>
                  cur?.id === fresh.id && cur.version <= fresh.version
                    ? fresh
                    : cur,
                )
              }
              setDirty={(value) => {
                if (value) navigation.current++;
                setDirty(value);
              }}
            />
          </>
        )
      )}
      {drawer && config && (
        <BatchJobDrawer
          initialJob={jobId}
          currentCohort={
            (entry?.filters.cohort_id === "*"
              ? ""
              : entry?.filters.cohort_id) ?? filters.cohort_id
          }
          openSource={(cid, task, source) => openSource([], cid, task, source)}
          openItem={(sid, item) => {
            if (dirty) {
              notify("请先保存编辑", true);
              return;
            }
            draw(false);
            setQueue(undefined);
            linkUndo(item ? { ...item, sid } : undefined);
            go(1, { id: sid } as Sample);
          }}
          viewJob={viewJob}
          config={config}
          notify={notify}
          close={() => {
            draw(false);
            init();
          }}
        />
      )}
      {modal && config && (
        <ImportDialog
          config={config}
          notify={notify}
          close={() => show(false)}
          refresh={init}
          imported={imported}
          manage={(id) => {
            show(false);
            edit(id);
            go(4);
          }}
        />
      )}
      {toast.text && (
        <div
          className={"toast " + (toast.error ? "error" : "")}
          onClick={() => notify("")}
        >
          {toast.error ? <AlertCircle /> : <Check />}
          {toast.text}
        </div>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
