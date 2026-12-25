"""地学规则库加载与条件触发检索模块（零模型依赖，纯 CPU）。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

StatValue = bool | int | float | str | None
ConditionSpec = StatValue | dict[str, StatValue | list[StatValue]]
RuleRecord = dict[str, str | float | bool | list[str] | dict[str, ConditionSpec]]

VALID_RULE_CATEGORIES: frozenset[str] = frozenset(
    {
        "optical_morphology",
        "dem_terrain",
        "insar_interpretation",
        "multisource_fusion",
        "decorrelation_and_artifact",
        "false_positive_exclusion",
        "env_threat_assessment",
        "abstention_condition",
        "optical_dem_insar",
        "decorrelation_exclusion",
        "env_threat",
    }
)

ALLOWED_STAT_KEYS: frozenset[str] = frozenset(
    {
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
)


@dataclass(frozen=True)
class RuleCard:
    rule_id: str
    category: str
    title: str
    rule_text: str
    trigger_conditions: dict[str, ConditionSpec] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    abstention_hint: bool = False
    priority: float = 1.0
    source_pdf: str = ""
    source_section_or_page: str = ""
    evidence_excerpt: str = ""
    required_modalities: tuple[str, ...] = ("RGB",)
    hazard_types: tuple[str, ...] = ("landslide",)
    verified: bool = True
    image_paths: tuple[str, ...] = ()
    chunk_type: str = "rule_text"
    quantitative: tuple[str, ...] = ()
    visual_vector: tuple[float, ...] = ()

    def to_dict(self) -> RuleRecord:
        return asdict(self)


def match_condition(value: StatValue, condition_spec: ConditionSpec) -> bool:
    """检查单条物理统计值是否满足规则触发条件。"""
    if value is None:
        return False
    elif isinstance(condition_spec, dict):
        for operator_name, target_value in condition_spec.items():
            if operator_name == "gte":
                if not (float(value) >= float(target_value)):
                    return False
                else:
                    pass
            elif operator_name == "gt":
                if not (float(value) > float(target_value)):
                    return False
                else:
                    pass
            elif operator_name == "lte":
                if not (float(value) <= float(target_value)):
                    return False
                else:
                    pass
            elif operator_name == "lt":
                if not (float(value) < float(target_value)):
                    return False
                else:
                    pass
            elif operator_name == "eq":
                if value != target_value:
                    return False
                else:
                    pass
            elif operator_name == "in":
                if not isinstance(target_value, list) or value not in target_value:
                    return False
                else:
                    pass
            else:
                raise ValueError(f"不支持的规则比较运算符: {operator_name}")
        return True
    elif isinstance(condition_spec, bool):
        return bool(value) is condition_spec
    else:
        return value == condition_spec


class RuleStore:
    """加载人工清洗版 rules.json 并基于物理统计摘要执行可解释规则匹配。"""

    def __init__(self, rules: list[RuleCard], schema_version: str = "geoscience_rules_v3") -> None:
        self.rules = rules
        self.schema_version = schema_version

    @classmethod
    def from_json(cls, path: str | Path) -> RuleStore:
        json_path = Path(path)
        payload: object = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_rules = payload.get("rules")
            schema_version = str(payload.get("schema_version", "unknown"))
        else:
            raw_rules = payload
            schema_version = "unknown"

        if not isinstance(raw_rules, list) or not raw_rules:
            raise ValueError(f"规则库为空或格式无效: {json_path}")
        else:
            pass

        seen_ids: set[str] = set()
        cards: list[RuleCard] = []
        for index, raw_entry in enumerate(raw_rules):
            if not isinstance(raw_entry, dict):
                raise ValueError(f"规则[{index}] 必须是 JSON 对象")
            else:
                pass
            rule_id = str(raw_entry.get("rule_id", "")).strip()
            if not rule_id or rule_id in seen_ids:
                raise ValueError(f"规则[{index}] 缺少或重复 rule_id: {rule_id}")
            else:
                seen_ids.add(rule_id)

            title = str(raw_entry.get("title", "")).strip()
            rule_text = str(raw_entry.get("rule_text", "")).strip()
            if not title or not rule_text:
                raise ValueError(f"规则 {rule_id} 缺少 title 或 rule_text")
            else:
                pass

            category = str(raw_entry.get("category", "multisource_fusion")).strip()
            if category not in VALID_RULE_CATEGORIES:
                raise ValueError(f"规则 {rule_id} 分类非法: {category}")
            else:
                pass

            raw_conditions = raw_entry.get("trigger_conditions")
            conditions = raw_conditions if raw_conditions is not None else {}
            if not isinstance(conditions, dict):
                raise ValueError(f"规则 {rule_id} 的 trigger_conditions 必须是字典")
            else:
                pass

            unknown_keys = set(conditions.keys()) - ALLOWED_STAT_KEYS
            if unknown_keys:
                raise ValueError(f"规则 {rule_id} 包含未定义触发字段: {sorted(unknown_keys)}")
            else:
                pass

            raw_keywords = raw_entry.get("keywords")
            keywords = [str(keyword) for keyword in raw_keywords] if isinstance(raw_keywords, list) else []

            # 旧卡仅接受有明确光学范围及出处的条目，不从缺标签推定多源可用。
            legacy_optical = (category == "optical_morphology" and raw_entry.get("source_pdf")
                              and raw_entry.get("source_section_or_page")
                              and not any(term in rule_text.lower() for term in ("insar","dem","形变","坡度")))
            required = raw_entry.get("required_modalities") or (["RGB"] if legacy_optical else [])
            cards.append(
                RuleCard(
                    rule_id=rule_id,
                    category=category,
                    required_modalities=tuple(required),
                    hazard_types=tuple(raw_entry.get("hazard_types", ["landslide"] if legacy_optical else [])),
                    verified=bool(raw_entry.get("route_reviewed",raw_entry.get("verified",legacy_optical))),
                    quantitative=tuple(raw_entry.get("quantitative", [])),
                    title=title,
                    rule_text=rule_text,
                    trigger_conditions=conditions,
                    keywords=keywords,
                    abstention_hint=bool(raw_entry.get("abstention_hint", False)),
                    priority=float(raw_entry.get("priority", 1.0)),
                    source_pdf=str(raw_entry.get("source_pdf") or raw_entry.get("source_ref") or ""),
                    source_section_or_page=str(raw_entry.get("source_section_or_page", "")),
                    evidence_excerpt=str(raw_entry.get("evidence_excerpt", "")),
                )
            )
        return cls(cards, schema_version=schema_version)

    def retrieve(
        self,
        physical_stats: dict[str, StatValue],
        top_k: int = 3,
        query_keywords: list[str] | None = None,
        *, available_modalities=("RGB",), quantitative=(), hazard="landslide",
        rejected=None, visual_vector=(),
    ) -> list[RuleRecord]:
        """根据物理统计条件触发与优先级打分，返回 Top-K 可解释规则卡片。"""
        scored_rules: list[tuple[float, RuleRecord]] = []
        keyword_set = set(query_keywords or [])

        for card in self.rules:
            conditions = card.trigger_conditions
            needs = set(card.quantitative)
            if any("slope" in key or key.endswith("_m") for key in conditions):
                needs.add("DEM")
            if any("los" in key or key.startswith("insar_") and key not in ("insar_valid_ratio","insar_decorrelated") for key in conditions):
                needs.add("InSAR")
            if (not card.verified or not card.required_modalities or hazard not in card.hazard_types
                    or not set(card.required_modalities).issubset(available_modalities)
                    or not needs.issubset(quantitative)):
                if rejected is not None:
                    rejected[card.rule_id] = "审核、灾种、观测或量纲不符"
                continue
            if conditions:
                matched_keys = [
                    stat_key
                    for stat_key, condition_spec in conditions.items()
                    if match_condition(physical_stats.get(stat_key), condition_spec)
                ]
                if len(matched_keys) != len(conditions):
                    continue
                else:
                    specificity_bonus = 0.35 * len(matched_keys)
            else:
                matched_keys = []
                specificity_bonus = 0.0

            keyword_overlap = len(keyword_set & set(card.keywords)) if keyword_set and card.keywords else 0
            is_degraded = bool(physical_stats.get("optical_occluded")) or bool(
                physical_stats.get("insar_decorrelated")
            )
            abstention_bonus = 0.8 if card.abstention_hint and is_degraded else 0.0
            score = round(card.priority + specificity_bonus + abstention_bonus + 0.1 * keyword_overlap, 4)
            entry = card.to_dict()
            entry.pop("visual_vector")
            if card.visual_vector and len(card.visual_vector) == len(visual_vector):
                similarity = sum(x*y for x,y in zip(card.visual_vector, visual_vector))
                score += 0.2 * similarity
                entry["visual_similarity"] = round(similarity, 6)
            entry["score"] = score
            entry["matched_conditions"] = matched_keys
            scored_rules.append((score, entry))

        scored_rules.sort(key=lambda pair: (-pair[0], str(pair[1]["rule_id"])))
        return [entry for _, entry in scored_rules[: max(0, top_k)]]
