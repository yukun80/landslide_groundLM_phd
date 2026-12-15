import { useState } from "react";
import { FragmentControls } from "./FragmentControls";
import type { Fragments } from "./useFragments";
import {
  Eye,
  EyeOff,
  Undo2,
  Redo2,
  RotateCcw,
  Trash2,
  Plus,
  Replace,
  Shapes,
} from "lucide-react";
import {
  stale,
  Hazard,
  Sample,
  EditAction,
  Candidate,
  priorities,
} from "./api";
const names: Record<string, string> = {
  raw: "原始导入",
  manual: "手绘",
  sam2: "SAM-2",
  auto_model: "模型候选",
};
type Props = {
  children?: React.ReactNode;
  s: Sample;
  hazards: Record<string, Hazard>;
  newLabel: string;
  selected?: number;
  pick: (id?: number) => void;
  hidden: number[];
  hide: (ids: number[]) => void;
  original: boolean;
  compare: (v: boolean) => void;
  edit: (a: EditAction) => void;
  busy: string;
  observe: (renumber?: boolean) => void;
  observeReason: string;
  discard: () => void;
  candidate?: Candidate;
  fragments: Fragments;
  checked: Set<number>;
  check: (ids: Set<number>) => void;
  onlyChecked: boolean;
  isolate: (value: boolean) => void;
  pendingEdit: boolean;
  testProfile: boolean;
  simulate: boolean;
  mock: (v: boolean) => void;
};
export function InstanceListPanel({
  children,
  s,
  selected,
  hazards,
  newLabel,
  pick,
  hidden,
  hide,
  original,
  compare,
  edit,
  busy,
  candidate,
  fragments,
  checked,
  check,
  onlyChecked,
  isolate,
  pendingEdit,
  observe,
  observeReason,
  discard,
  testProfile,
  simulate,
  mock,
}: Props) {
  const excluded = s.triage_status === "excluded_invalid";
  const obj = s.working_instances.find((o) => o.instance_id === selected);
  const [ascending, sortByArea] = useState(false);
  const interactive = !!candidate?.cleanup;
  const checking = checked.size > 0;
  const locked = (label: string) => s.protected_hazards?.includes(label);
  const cleanupReason =
    busy ||
    (s.running
      ? "该图正在处理，请稍后重读"
      : pendingEdit
        ? "请先保存或取消编辑"
        : s.triage_status !== "active" || s.image_flags.includes("corrupted")
          ? "请先完成样本处置"
          : s.candidate
            ? "请先采用或取消已有候选"
            : "");
  const blockSelection = !!cleanupReason || !!candidate;
  const applyReason =
    !candidate ||
    !!busy ||
    (interactive &&
      (!!cleanupReason ||
        locked(newLabel) ||
        !fragments.preview?.retained ||
        fragments.view !== "kept"));
  const lockedReplace = interactive && !!s.protected_hazards?.length;
  const current = s.working_instances.filter(
    (o) => o.label === s.hazard_type && !locked(o.label),
  );
  const small = current.filter(
    (o) => o.source === "sam2" && o.area_px < fragments.area,
  );
  const marked = s.working_instances.filter((o) => checked.has(o.instance_id));
  const remaining = s.working_instances.length - marked.length;
  const area = marked.reduce((v, o) => v + o.area_px, 0);
  const rows = checking && onlyChecked ? marked : s.working_instances;
  const displayed = ascending
    ? [...rows].sort((a, b) => a.area_px - b.area_px)
    : rows;
  function choose(ids: number[]) {
    const next = new Set(ids);
    check(next);
    hide(hidden.filter((id) => !next.has(id)));
  }
  function remove() {
    if (blockSelection || !marked.length || !remaining) return;
    const counts = new Map<string, number>();
    for (const o of marked) {
      const kind =
        (hazards[o.label]?.name || o.label) + " · " + names[o.source];
      counts.set(kind, (counts.get(kind) || 0) + 1);
    }
    const summary = Array.from(
      counts,
      ([kind, n]) => kind + " " + n + " 个",
    ).join("、");
    if (
      confirm(
        [
          "从这张图删除勾选的 " + marked.length + " 个实例？",
          summary +
            "，面积合计 " +
            area.toLocaleString() +
            " 像素，保留 " +
            remaining +
            " 个。",
          ...(small.some((o) => checked.has(o.instance_id))
            ? ["名单中可能有前景点保留的小目标，请确认蓝色区域都要删除。"]
            : []),
          "使用这张图的工作集将同步更改。掩膜需重新确认，涉及的统计、编号图、文字和案例需复核。可一次撤销。",
        ].join("\n"),
      )
    )
      edit({
        action: "delete_many",
        instance_ids: marked.map((o) => o.instance_id),
      });
  }
  const apply = (action: string) =>
    edit({
      action,
      ...(["append", "replace"].includes(action)
        ? {
            label: newLabel,
            ...(interactive
              ? {
                  fragment_min_area_px: fragments.minimum,
                  preview_hash: fragments.preview?.preview_hash,
                }
              : {}),
          }
        : { instance_id: selected }),
      ...(candidate?.candidate
        ? { candidate: candidate.candidate }
        : { polygon: candidate?.polygon }),
    });
  const candidateActions = (
    <>
      <button
        className="wide"
        disabled={!!applyReason}
        onClick={() => apply("append")}
      >
        <Plus />
        追加为新实例
      </button>
      <button
        className="wide primary"
        disabled={!!applyReason || lockedReplace}
        onClick={() => apply("replace")}
      >
        <Replace />
        一键替换原始掩码
      </button>
      {(candidate || s.candidate) && (
        <>
          <div className="row">
            <button
              disabled={
                !candidate ||
                !obj ||
                !!busy ||
                (interactive && fragments.view === "removed")
              }
              onClick={() => apply("union")}
            >
              补充选中
            </button>
            <button
              disabled={
                !candidate ||
                !obj ||
                !!busy ||
                (interactive && fragments.view === "removed")
              }
              onClick={() => apply("subtract")}
            >
              扣减选中
            </button>
          </div>
          <button disabled={!!busy} onClick={discard}>
            取消候选
          </button>
        </>
      )}
    </>
  );
  return (
    <>
      <section className="instanceTools">
        <div className="row">
          <h3>
            <Shapes />
            实例 · {s.working_instances.length}
          </h3>
          <small className={"risk r" + s.needs_review_priority}>
            {priorities[s.needs_review_priority]} ·{" "}
            {Math.round(s.mask_quality_score * 100)} 分
          </small>
        </div>
        {!!s.quality_flags.length && <p>{s.quality_flags.join(" · ")}</p>}
        {checking && (
          <div className="markedInstances">
            <div className="fragmentRow">
              <b>蓝色 · 已勾选 {marked.length} 个</b>
              <label className="inline">
                <input
                  type="checkbox"
                  checked={onlyChecked}
                  onChange={(e) => isolate(e.target.checked)}
                />
                只看勾选
              </label>
            </div>
            <small>
              面积合计 {area.toLocaleString()} 像素 · 保留 {remaining} 个
            </small>
            <button
              className="danger"
              disabled={!remaining || blockSelection}
              onClick={remove}
            >
              <Trash2 />
              删除勾选的 {marked.length} 个实例
            </button>
            {!remaining && (
              <small>如需整图清空，取消勾选后请用“清空全部实例”。</small>
            )}
          </div>
        )}
        {!excluded && (!candidate || interactive) && (
          <FragmentControls
            f={fragments}
            busy={!!busy}
            comparing={interactive}
          />
        )}
        {s.candidate && !interactive && !excluded && (
          <small>已有模型候选。采用或取消后可重新点框或勾选待删实例。</small>
        )}
        {interactive && !excluded && (
          <>
            {cleanupReason ? (
              <small className="fragmentWarning">{cleanupReason}</small>
            ) : (
              (locked(newLabel) || lockedReplace) && (
                <small className="fragmentWarning">
                  已核验或已拒绝的灾种受保护。请先明确改为修订中并保存。
                </small>
              )
            )}
            {candidateActions}
          </>
        )}
        {!candidate && !excluded && !!s.working_instances.length && (
          <>
            <div className="pickInstances">
              <button
                disabled={blockSelection || !small.length || !fragments.valid}
                onClick={() => choose(small.map((o) => o.instance_id))}
              >
                勾选小实例 · {small.length}
              </button>
              <button
                disabled={blockSelection || !current.length}
                onClick={() => choose(current.map((o) => o.instance_id))}
              >
                全选当前灾种
              </button>
              <button disabled={!checking || !!busy} onClick={() => choose([])}>
                取消勾选
              </button>
            </div>
            <small>
              {cleanupReason ||
                (locked(s.hazard_type)
                  ? "当前灾种已锁定，请先改为修订中并保存。"
                  : "小实例只选" +
                    (hazards[s.hazard_type]?.name || s.hazard_type) +
                    "中小于 " +
                    fragments.area +
                    " 像素的 SAM-2 实例。")}
            </small>
          </>
        )}
        <div className="fragmentRow">
          <label className="inline">
            <input
              type="checkbox"
              checked={original}
              onChange={(e) => compare(e.target.checked)}
            />
            叠加原始掩码 · 白色轮廓
          </label>
          <select
            aria-label="实例排序"
            value={ascending ? "area" : "number"}
            onChange={(e) => sortByArea(e.target.value === "area")}
          >
            <option value="number">按编号</option>
            <option value="area">面积从小到大</option>
          </select>
        </div>
        <div className="instances">
          {displayed.map((o) => (
            <div
              key={o.instance_id}
              className={
                "instance " +
                (selected === o.instance_id ? "active" : "") +
                (checked.has(o.instance_id) ? " marked" : "")
              }
            >
              {!excluded && (
                <input
                  type="checkbox"
                  aria-label={"勾选实例 " + s.instance_labels[o.instance_id]}
                  title={
                    locked(o.label)
                      ? "已核验或已拒绝，不能批量删除"
                      : "勾选待删"
                  }
                  disabled={blockSelection || locked(o.label)}
                  checked={checked.has(o.instance_id)}
                  onChange={(e) =>
                    choose(
                      e.target.checked
                        ? [...checked, o.instance_id]
                        : [...checked].filter((id) => id !== o.instance_id),
                    )
                  }
                />
              )}
              <button
                className="instancePick"
                aria-label={
                  "选择实例 " +
                  s.instance_labels[o.instance_id].replace("#", "")
                }
                onClick={() =>
                  pick(o.instance_id === selected ? undefined : o.instance_id)
                }
              >
                <b>{s.instance_labels[o.instance_id]}</b>
                {s.instance_labels[o.instance_id].startsWith("#") &&
                  hazards[o.label]?.name}
                <small>
                  {o.area_px.toLocaleString()} px · {names[o.source]}
                </small>
              </button>
              <button
                title="单实例显隐"
                disabled={checked.has(o.instance_id)}
                onClick={() =>
                  hide(
                    hidden.includes(o.instance_id)
                      ? hidden.filter((k) => k !== o.instance_id)
                      : [...hidden, o.instance_id],
                  )
                }
              >
                {hidden.includes(o.instance_id) ? <EyeOff /> : <Eye />}
              </button>
            </div>
          ))}
          {!s.working_instances.length && (
            <p>暂无实例，可点选、框选或绘制多边形。</p>
          )}
        </div>
        <div className="observations">
          <button
            className="wide"
            disabled={!!observeReason}
            onClick={() => observe()}
          >
            刷新统计和编号图
          </button>
          {s.legacy_numbers && (
            <button
              className="wide"
              disabled={!!observeReason}
              onClick={() => observe(true)}
            >
              切换为连续编号
            </button>
          )}
          <small>
            {observeReason ||
              ["atomic_facts", "som_preview"]
                .map(
                  (k, i) =>
                    (i ? "编号图" : "统计") +
                    " · " +
                    (!s.derived[k]
                      ? "尚未生成"
                      : stale(s).includes(k)
                        ? "待更新"
                        : "最新"),
                )
                .join("　")}
          </small>
        </div>
        {!excluded && obj && !checking && !interactive && (
          <div className="row">
            <select
              aria-label="实例类别"
              value={obj.label}
              disabled={!!busy}
              onChange={(e) =>
                edit({
                  action: "update",
                  instance_id: selected,
                  label: e.target.value,
                })
              }
            >
              {Object.keys(hazards).map((k) => (
                <option key={k} value={k}>
                  {hazards[k].name}
                </option>
              ))}
            </select>
            <button
              disabled={!!busy}
              className="danger"
              onClick={() => edit({ action: "delete", instance_id: selected })}
            >
              <Trash2 />
              删除选中
            </button>
          </div>
        )}
      </section>
      {children}
      {!excluded && (
        <section className="instanceTools">
          <div className="row">
            <h3>{candidate ? "候选已就绪" : "生成候选"}</h3>
            <label className="inline">
              <input
                type="checkbox"
                disabled={!testProfile}
                checked={simulate}
                onChange={(e) => mock(e.target.checked)}
              />
              模拟服务
            </label>
          </div>
          <p>
            用左侧工具点选、框选或手绘。选中实例后，可拖动顶点或用候选增减区域。
          </p>
          {!interactive && candidateActions}
          <div className="row">
            <button
              disabled={!s.undo.length || !!busy || checking}
              onClick={() => edit({ action: "undo" })}
            >
              <Undo2 />
              撤销
            </button>
            <button
              disabled={!s.redo.length || !!busy || checking}
              onClick={() => edit({ action: "redo" })}
            >
              <Redo2 />
              重做
            </button>
          </div>
          <button
            disabled={!!busy || checking}
            onClick={() => edit({ action: "restore" })}
          >
            <RotateCcw />
            恢复原始导入掩码
          </button>
          <button
            className="danger"
            disabled={!s.working_instances.length || !!busy || checking}
            onClick={() => {
              if (confirm("清空全部工作实例并转为负样本？可以撤销。"))
                edit({ action: "clear" });
            }}
          >
            <Trash2 />
            清空全部实例
          </button>
        </section>
      )}
    </>
  );
}
