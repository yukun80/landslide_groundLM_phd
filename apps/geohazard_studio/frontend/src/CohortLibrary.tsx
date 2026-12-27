import { useEffect, useRef, useState } from "react";
import { Layers, RotateCcw, Trash2 } from "lucide-react";
import {
  api,
  ApiError,
  checkCohortVersion,
  cohortCompatible,
  cohortUpdate,
} from "./api";
import type { Cohort } from "./Cohorts";
import type { ToolProps } from "./StudioTools";

type Archived = Pick<
  Cohort,
  "name" | "cohort_id" | "created" | "total" | "revision"
> & {
  deleted_at: string;
};
type Impact = Pick<
  Cohort,
  "name" | "cohort_id" | "total" | "reviewed" | "drafted"
> & {
  jobs: Record<string, number>;
  linked: { cohort_id: string; name: string; relation: "within" | "exclude" }[];
  can_delete: boolean;
  fingerprint: string;
};
type Action = { remove: Impact } | { restore: Archived };
function date(value: string) {
  if (!value || !Number.isFinite(Date.parse(value))) return "时间未知";
  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

function actionError(error: unknown) {
  if (error instanceof ApiError && [404, 405].includes(error.status))
    return cohortUpdate;
  return String(error);
}

function Confirmation({
  action,
  plans,
  close,
  changed,
}: {
  action: Action;
  plans: Cohort[];
  close: () => void;
  changed: (message: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [busy, wait] = useState(false);
  const [error, fail] = useState("");
  const remove = "remove" in action ? action.remove : null;
  const restore = "restore" in action ? action.restore : null;
  const [name, rename] = useState(restore?.name || "");
  const collision = !!restore && plans.some((p) => p.name === name.trim());
  const disabled =
    busy || (remove ? !remove.can_delete : collision || !name.trim());
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  async function submit() {
    if (disabled) return;
    wait(true);
    try {
      await checkCohortVersion();
      if (remove) {
        await api(
          "/cohorts/" + remove.cohort_id + "?fingerprint=" + remove.fingerprint,
          "DELETE",
        );
        changed("已将 " + remove.name + " 移入回收站，样本和标注均已保留");
      } else if (restore) {
        await api("/cohorts/" + restore.cohort_id + "/restore", "POST", {
          revision: restore.revision,
          name: name.trim(),
        });
        changed("已恢复 " + name.trim() + "，未启动任何任务");
      }
    } catch (e) {
      fail(actionError(e));
      wait(false);
    }
  }
  return (
    <dialog
      ref={dialog}
      className="cohortConfirm"
      aria-labelledby="cohortTitle"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) close();
      }}
    >
      <h2 id="cohortTitle">{remove ? "确认删除工作集？" : "恢复工作集"}</h2>
      {remove && (
        <>
          <div className="preview">
            <b>{remove.name}</b>
            <p>
              共 {remove.total} 张 · 已有草稿 {remove.drafted} 张 · 已核验{" "}
              {remove.reviewed} 张
            </p>
            <p>
              关联批量任务{" "}
              {Object.values(remove.jobs).reduce((a, b) => a + b, 0)} 次
            </p>
          </div>
          <p>
            只移除这份名单。原图、样本、标注、审核记录和导出文件都会保留。可随时从回收站恢复。
          </p>
          {remove.linked.length > 0 && (
            <div className="guard">
              <b>以下工作集保留原成员</b>
              {remove.linked.map((item) => (
                <p key={item.cohort_id}>
                  {item.name} ·{" "}
                  {item.relation === "within"
                    ? "从此名单抽取"
                    : "抽样时排除此名单"}
                </p>
              ))}
            </div>
          )}
          {!remove.can_delete ? (
            <p role="alert">
              有运行或排队中的批次。请先暂停或等待完成，再重新打开此窗口。
            </p>
          ) : (
            Object.keys(remove.jobs).some((k) => k !== "completed") && (
              <p>未完成的批次会保留进度，需先恢复名单才可继续或重试。</p>
            )
          )}
        </>
      )}
      {restore && (
        <>
          <p>
            恢复 {restore.total}{" "}
            张原成员及原顺序。保留最新标注和排除决定，暂停的任务不会自动继续。
          </p>
          <label>
            恢复名称
            <input
              maxLength={100}
              value={name}
              disabled={busy}
              onChange={(e) => {
                rename(e.target.value);
                fail("");
              }}
            />
          </label>
          {collision && <p role="alert">已有同名工作集，请改名后恢复。</p>}
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <div className="actions">
        <button disabled={busy} onClick={close}>
          取消
        </button>
        <button
          className={remove ? "danger" : "primary"}
          disabled={disabled}
          onClick={submit}
        >
          {remove ? "移入回收站" : "确认恢复"}
        </button>
      </div>
    </dialog>
  );
}

export function CohortLibrary({
  config,
  reload,
  changed,
  reviewCohort,
}: Pick<ToolProps, "config" | "reload" | "reviewCohort"> & {
  changed: (message: string) => void;
}) {
  const compatible = cohortCompatible(config);
  const [trash, setTrash] = useState<Archived[]>();
  const [trashError, setTrashError] = useState("");
  const [previewError, setPreviewError] = useState("");
  const [recycling, toggle] = useState(false);
  const [action, open] = useState<Action>();
  const [busy, wait] = useState(false);
  useEffect(() => {
    setTrash(undefined);
    setTrashError("");
    setPreviewError("");
    if (!compatible) {
      open(undefined);
      return;
    }
    let live = true;
    api<Archived[]>("/cohorts/trash")
      .then((items) => {
        if (!Array.isArray(items)) throw new ApiError(0, cohortUpdate);
        if (live) setTrash(items);
      })
      .catch((e) => {
        if (live)
          setTrashError(
            e instanceof ApiError && e.status === 422
              ? cohortUpdate
              : actionError(e),
          );
      });
    return () => {
      live = false;
    };
  }, [config.cohorts, compatible]);
  async function preview(id: string) {
    setPreviewError("");
    wait(true);
    try {
      await checkCohortVersion();
      const impact = await api<Impact>("/cohorts/" + id + "/delete-preview");
      if (impact.cohort_id !== id || !impact.fingerprint)
        throw new ApiError(0, cohortUpdate);
      open({ remove: impact });
    } catch (e) {
      setPreviewError(actionError(e));
    } finally {
      wait(false);
    }
  }
  return (
    <section className="cohortLibrary">
      <div className="row">
        <h3>
          {recycling ? (
            <>
              <Trash2 />
              回收站
            </>
          ) : (
            <>
              <Layers />
              已锁定工作集
            </>
          )}
        </h3>
        <button
          disabled={!recycling && (!compatible || !trash)}
          onClick={() => toggle(!recycling)}
        >
          {recycling
            ? "返回名单"
            : !compatible || trashError
              ? "回收站不可用"
              : trash
                ? "回收站（" + trash.length + "）"
                : "读取回收站…"}
        </button>
      </div>
      {(!compatible || previewError || trashError) && (
        <div className="guard" role="alert">
          {!compatible
            ? cohortUpdate
            : previewError || "回收站读取失败。" + trashError}
          <div className="actions">
            <button onClick={reload}>重新检查</button>
          </div>
        </div>
      )}
      <p>
        {recycling
          ? "名单长期保留。恢复时可以修改名称。"
          : "删除工作集只移除名单，样本和标注会保留。"}
      </p>
      {recycling ? (
        <>
          {trash?.length === 0 && <p>回收站为空</p>}
          {trash?.map((c) => (
            <div className="preview" key={c.cohort_id}>
              <b>{c.name}</b>
              <p>原名单 {c.total} 张</p>
              <small>
                创建于 {date(c.created)}
                <br />
                删除于 {date(c.deleted_at)}
                <br />
                {c.cohort_id}
              </small>
              <div className="actions">
                <button
                  className="primary"
                  onClick={() => open({ restore: c })}
                >
                  <RotateCcw />
                  恢复工作集
                </button>
              </div>
            </div>
          ))}
        </>
      ) : (
        <>
          {!config.cohorts.length && <p>暂无工作集，可创建或从回收站恢复。</p>}
          {config.cohorts.map((c) => (
            <div className="preview" key={c.cohort_id}>
              <b>{c.name}</b>
              <p>
                掩膜确认 {c.mask_confirmed} / {c.mask_total} · 文本已就绪{" "}
                {c.drafted} / {c.total} 张<br />
                专家核验 {c.reviewed} 张 · 待分流或排除 {c.blocked} 张
              </p>
              <small>
                创建于 {date(c.created)}
                <br />
                {c.cohort_id}
              </small>
              <div className="actions">
                <button onClick={() => reviewCohort(c.cohort_id)}>
                  查看成员
                </button>
                <button
                  className="danger"
                  disabled={busy || !compatible}
                  onClick={() => preview(c.cohort_id)}
                >
                  <Trash2 />
                  删除工作集
                </button>
              </div>
            </div>
          ))}
        </>
      )}
      {action && compatible && (
        <Confirmation
          action={action}
          plans={config.cohorts}
          close={() => open(undefined)}
          changed={(message) => {
            if ("restore" in action) toggle(false);
            open(undefined);
            changed(message);
          }}
        />
      )}
    </section>
  );
}
