import type { Fragments } from "./useFragments";

export function FragmentControls({
  f,
  busy,
  comparing,
}: {
  f: Fragments;
  busy: boolean;
  comparing: boolean;
}) {
  const info = f.preview;
  return (
    <div className="fragmentControls">
      <div className="fragmentRow">
        <label className="inline">
          <input
            type="checkbox"
            checked={f.enabled}
            disabled={busy}
            onChange={(e) => f.change({ enabled: e.target.checked })}
          />
          自动过滤
        </label>
        <label className="inline">
          小于
          <input
            aria-label="最小保留面积"
            type="number"
            min={1}
            value={f.area || ""}
            disabled={busy}
            aria-invalid={!f.valid}
            onChange={(e) => f.change({ area: Number(e.target.value) })}
          />
          像素
        </label>
        <button
          disabled={busy}
          onClick={() => f.change({ area: f.defaultArea, enabled: true })}
        >
          恢复默认
        </button>
      </div>
      {!f.valid && (
        <small className="fragmentWarning">
          请填正整数，最大为整张图的像素数。
        </small>
      )}
      {!comparing ? (
        <small>仅用于 SAM-2 追加和整图替换，保留前景点命中的区域。</small>
      ) : f.error ? (
        <div className="fragmentWarning">
          {f.error}{" "}
          <button disabled={busy} onClick={f.retry}>
            重试预览
          </button>
        </div>
      ) : info ? (
        <>
          <div className="fragmentStats" role="status">
            <b>
              候选 {info.before} → {info.retained} 个
            </b>
            <span>
              滤去 {info.before - info.retained} 个 ·{" "}
              {info.removed_pixels.toLocaleString()} 像素
            </span>
          </div>
          {!!info.protected && (
            <small>其中 {info.protected} 个小区域由前景点保留。</small>
          )}
          <div className="fragmentViews">
            {(
              [
                ["kept", "将采用"],
                ["raw", "完整候选"],
                ["removed", "滤去区域"],
              ] as const
            ).map(([key, title]) => (
              <button
                key={key}
                type="button"
                aria-pressed={f.view === key}
                disabled={busy || (key === "removed" && !info.removed_pixels)}
                onClick={() => f.setView(key)}
              >
                {title}
              </button>
            ))}
          </div>
          {!info.retained ? (
            <small className="fragmentWarning">
              没有可采用区域。请降低最小面积或关闭过滤。
            </small>
          ) : f.view !== "kept" ? (
            <small>正在对照，请切回“将采用”再追加或替换。</small>
          ) : (
            <small>粉色为待采用区域。补充、扣减始终使用完整候选。</small>
          )}
        </>
      ) : (
        f.valid && <small role="status">正在更新候选预览…</small>
      )}
    </div>
  );
}
