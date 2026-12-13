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
import { Hazard, Sample, EditAction, Candidate, priorities } from "./api";
const names: Record<string, string> = {
  raw: "原始导入",
  manual: "手绘",
  sam2: "SAM-2",
  auto_model: "模型候选",
};
type Props = {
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
  candidate?: Candidate;
  preview: (v?: Candidate) => void;
  testProfile: boolean;
  simulate: boolean;
  mock: (v: boolean) => void;
};
export function InstanceListPanel({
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
  preview,
  testProfile,
  simulate,
  mock,
}: Props) {
  const obj = s.working_instances.find((o) => o.instance_id === selected);
  const apply = (action: string) =>
    edit({
      action,
      ...(["append", "replace"].includes(action) ? { label: newLabel } : {}),
      ...(candidate?.candidate
        ? { candidate: candidate.candidate }
        : { polygon: candidate?.polygon }),
      instance_id: selected,
    });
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
        <label className="inline">
          <input
            type="checkbox"
            checked={original}
            onChange={(e) => compare(e.target.checked)}
          />
          叠加原始掩码 · 白色轮廓
        </label>
        <div className="instances">
          {s.working_instances.map((o) => (
            <div
              key={o.instance_id}
              className={
                "instance " + (selected === o.instance_id ? "active" : "")
              }
            >
              <button
                aria-label={"选择实例 " + o.instance_id}
                onClick={() =>
                  pick(o.instance_id === selected ? undefined : o.instance_id)
                }
              >
                <b>#{o.instance_id}</b>
                {hazards[o.label]?.name}
                <small>
                  {o.area_px.toLocaleString()} px · {names[o.source]}
                </small>
              </button>
              <button
                title="单实例显隐"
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
        {obj && (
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
        <button
          className="wide"
          disabled={!candidate || !!busy}
          onClick={() => apply("append")}
        >
          <Plus />
          追加为新实例
        </button>
        <button
          className="wide primary"
          disabled={!candidate || !!busy}
          onClick={() => apply("replace")}
        >
          <Replace />
          一键替换原始掩码
        </button>
        {candidate && (
          <>
            <div className="row">
              <button disabled={!obj || !!busy} onClick={() => apply("union")}>
                补充选中
              </button>
              <button
                disabled={!obj || !!busy}
                onClick={() => apply("subtract")}
              >
                扣减选中
              </button>
            </div>
            <button onClick={() => preview(undefined)}>取消候选</button>
          </>
        )}
        <div className="row">
          <button
            disabled={!s.undo.length || !!busy}
            onClick={() => edit({ action: "undo" })}
          >
            <Undo2 />
            撤销
          </button>
          <button
            disabled={!s.redo.length || !!busy}
            onClick={() => edit({ action: "redo" })}
          >
            <Redo2 />
            重做
          </button>
        </div>
        <button disabled={!!busy} onClick={() => edit({ action: "restore" })}>
          <RotateCcw />
          恢复原始导入掩码
        </button>
        <button
          className="danger"
          disabled={!s.working_instances.length || !!busy}
          onClick={() => {
            if (confirm("清空全部工作实例并转为负样本？可以撤销。"))
              edit({ action: "clear" });
          }}
        >
          <Trash2 />
          清空全部实例
        </button>
      </section>
    </>
  );
}
