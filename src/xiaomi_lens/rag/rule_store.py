"""地学规则库加载与条件触发检索模块（零模型依赖，纯 CPU）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_RULE_CATEGORIES = {
    "optical_morphology",
    "dem_terrain",
    "insar_interpretation",
    "multisource_fusion",
    "decorrelation_and_artifact",
    "false_positive_exclusion",
    "env_threat_assessment",
    "abstention_condition",
    # 兼容初版临时规则分类名
    "optical_dem_insar",
    "decorrelation_exclusion",
    "env_threat",
}

ALLOWED_STAT_KEYS = {
    "valid_pixel_ratio",
    "optical_valid_ratio",
    "optical_brightness_mean",
    "optical_contrast_std",
    "optical_occluded",
    "dem_valid_ratio",
    "mean_elevation_m",
    "relief_m",
    "mean_slope_deg",
    "p90_slope_deg",
    "steep_ratio_gt25",
    "insar_valid_ratio",
    "insar_median",
    "insar_iqr",
    "insar_std",
    "p95_abs_los_deviation",
    "max_abs_los_deviation",
    "insar_noise_ratio",
    "insar_signal_quality",
    "insar_decorrelated",
    "mean_coherence",
}


@dataclass(frozen=True)
class RuleCard:
    rule_id: str
    category: str
    title: str
    rule_text: str
    trigger_conditions: dict[str, Any] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    abstention_hint: bool = False
    priority: float = 1.0
    source_pdf: str = ""
    source_section_or_page: str = ""
    evidence_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _match_condition(value: Any, spec: Any) -> bool:
    if value is None:
        return False
    if isinstance(spec, dict):
        for op, target in spec.items():
            if op == "gte" and not (float(value) >= float(target)):
                return False
            elif op == "gt" and not (float(value) > float(target)):
                return False
            elif op == "lte" and not (float(value) <= float(target)):
                return False
            elif op == "lt" and not (float(value) < float(target)):
                return False
            elif op == "eq" and value != target:
                return False
            elif op == "in" and value not in target:
                return False
        return True
    if isinstance(spec, bool):
        return bool(value) is spec
    return value == spec


class RuleStore:
    """加载人工清洗版 rules.json 并基于物理统计摘要执行可解释规则匹配。"""

    def __init__(self, rules: list[RuleCard], schema_version: str = "geoscience_rules_v2"):
        self.rules = rules
        self.schema_version = schema_version

    @classmethod
    def from_json(cls, path: str | Path) -> "RuleStore":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_rules = data.get("rules") if isinstance(data, dict) else data
        if not isinstance(raw_rules, list) or not raw_rules:
            raise ValueError(f"规则库为空或格式无效: {p}")

        seen: set[str] = set()
        cards: list[RuleCard] = []
        for idx, item in enumerate(raw_rules):
            rid = str(item.get("rule_id", "")).strip()
            if not rid or rid in seen:
                raise ValueError(f"规则[{idx}] 缺少或重复 rule_id: {rid}")
            seen.add(rid)
            title = str(item.get("title", "")).strip()
            rule_text = str(item.get("rule_text", "")).strip()
            if not title or not rule_text:
                raise ValueError(f"规则 {rid} 缺少 title 或 rule_text")
            conds = item.get("trigger_conditions") or {}
            if not isinstance(conds, dict):
                raise ValueError(f"规则 {rid} 的 trigger_conditions 必须是字典")
            unknown_keys = set(conds.keys()) - ALLOWED_STAT_KEYS
            if unknown_keys:
                raise ValueError(f"规则 {rid} 包含未定义触发字段: {sorted(unknown_keys)}")

            cards.append(
                RuleCard(
                    rule_id=rid,
                    category=str(item.get("category", "multisource_fusion")),
                    title=title,
                    rule_text=rule_text,
                    trigger_conditions=conds,
                    keywords=[str(k) for k in (item.get("keywords") or [])],
                    abstention_hint=bool(item.get("abstention_hint", False)),
                    priority=float(item.get("priority", 1.0)),
                    source_pdf=str(item.get("source_pdf") or item.get("source_ref") or ""),
                    source_section_or_page=str(item.get("source_section_or_page", "")),
                    evidence_excerpt=str(item.get("evidence_excerpt", "")),
                )
            )
        return cls(cards, schema_version=str(data.get("schema_version", "unknown")) if isinstance(data, dict) else "unknown")

    def retrieve(
        self,
        physical_stats: dict[str, Any],
        top_k: int = 3,
        query_keywords: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """根据物理统计条件触发与优先级打分，返回 Top-K 可解释规则卡片。"""
        scored: list[tuple[float, dict[str, Any]]] = []
        q_kw = set(query_keywords or [])

        for card in self.rules:
            conds = card.trigger_conditions
            if conds:
                matched_keys = [
                    k for k, spec in conds.items() if _match_condition(physical_stats.get(k), spec)
                ]
                if len(matched_keys) != len(conds):
                    continue
                specificity_bonus = 0.35 * len(matched_keys)
            else:
                matched_keys = []
                specificity_bonus = 0.0

            kw_overlap = len(q_kw & set(card.keywords)) if q_kw and card.keywords else 0
            abstain_bonus = (
                0.8
                if card.abstention_hint
                and (physical_stats.get("optical_occluded") or physical_stats.get("insar_decorrelated"))
                else 0.0
            )
            score = round(card.priority + specificity_bonus + abstain_bonus + 0.1 * kw_overlap, 4)
            entry = card.to_dict()
            entry["score"] = score
            entry["matched_conditions"] = matched_keys
            scored.append((score, entry))

        scored.sort(key=lambda x: (-x[0], x[1]["rule_id"]))
        return [item for _, item in scored[: max(0, top_k)]]
