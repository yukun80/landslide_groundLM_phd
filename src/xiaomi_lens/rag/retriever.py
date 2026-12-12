"""双模态混合检索器：规则条件检索、拒答硬门控与物理/视觉混合案例原型检索（零模型耦合）。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .case_store import (
    ABSTENTION_CASE_TYPE,
    CaseStore,
    StatValue,
    extract_physical_vector,
    extract_visual_descriptor,
)
from .rule_store import RuleRecord, RuleStore

CaseMatch = dict[str, str | float | list[str]]


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """计算两个等长特征向量的余弦相似度。"""
    array_a = np.asarray(vector_a, dtype=np.float32)
    array_b = np.asarray(vector_b, dtype=np.float32)
    denominator = float(np.linalg.norm(array_a) * np.linalg.norm(array_b))
    if denominator <= 1e-8 or array_a.shape != array_b.shape:
        return 0.0
    else:
        return float(np.dot(array_a, array_b) / denominator)


def is_evidence_insufficient_stats(physical_stats: dict[str, StatValue]) -> bool:
    """判断物理统计摘要是否满足光学重度遮挡或全通道有效覆盖不足，避免清晰光学缺InSAR误触发拒答。"""
    optical_occluded = bool(physical_stats.get("optical_occluded", False))
    valid_pixel_ratio_raw = physical_stats.get("valid_pixel_ratio")
    low_valid_ratio = (
        float(valid_pixel_ratio_raw) < 0.35
        if isinstance(valid_pixel_ratio_raw, int | float)
        else False
    )
    return bool(optical_occluded or low_valid_ratio)


@dataclass
class RetrievalResult:
    use_rule_rag: bool
    use_case_rag: bool
    rules: list[RuleRecord] = field(default_factory=list)
    cases: list[CaseMatch] = field(default_factory=list)
    filtered_leakage_count: int = 0
    anti_leakage_verified: bool = True
    abstention_gated: bool = False
    retrieval_ms: float = 0.0

    def to_dict(self) -> dict[str, bool | int | float | list[RuleRecord] | list[CaseMatch]]:
        return asdict(self)


class BimodalRetriever:
    """可插拔双模态 RAG 检索器；仅依赖纯数值物理摘要与轻量化图像描述符。"""

    def __init__(
        self,
        rule_store: RuleStore | None = None,
        case_store: CaseStore | None = None,
        weight_phys: float = 0.55,
        weight_vis: float = 0.45,
        repo_root: Path | None = None,
        abstention_priority_threshold: float = 1.8,
        leakage_buffer_deg: float = 0.0,
    ) -> None:
        self.rule_store = rule_store
        self.case_store = case_store
        self.weight_phys = float(weight_phys)
        self.weight_vis = float(weight_vis)
        self.repo_root = repo_root
        self.abstention_priority_threshold = float(abstention_priority_threshold)
        self.leakage_buffer_deg = float(leakage_buffer_deg)

    def retrieve(
        self,
        query_phys_stats: dict[str, StatValue],
        query_image_paths: list[str | Path],
        *,
        use_rule_rag: bool = False,
        use_case_rag: bool = False,
        top_k_rules: int = 3,
        top_k_cases: int = 2,
        abstention_gating: bool = True,
        query_id: str | None = None,
        query_source_id: str | None = None,
        query_image_sha256: str = "",
        query_optical_sha256: str = "",
        query_dhash: int | None = None,
        query_footprint: list[float] | None = None,
        query_keywords: list[str] | None = None,
    ) -> RetrievalResult:
        start_time_seconds = time.monotonic()
        rules: list[RuleRecord] = []
        cases: list[CaseMatch] = []
        filtered_leakage_count = 0

        if use_rule_rag:
            if self.rule_store is None:
                raise ValueError("启用了 use_rule_rag=True，但未加载 RuleStore（rules.json）")
            else:
                rules = self.rule_store.retrieve(
                    query_phys_stats, top_k=top_k_rules, query_keywords=query_keywords
                )
        else:
            pass

        evidence_insufficient = is_evidence_insufficient_stats(query_phys_stats)
        has_high_priority_abstention_rule = any(
            bool(rule.get("abstention_hint", False))
            and float(rule.get("priority", 0.0)) >= self.abstention_priority_threshold
            for rule in rules
        )
        abstention_gated = bool(
            abstention_gating and has_high_priority_abstention_rule and evidence_insufficient
        )

        if use_case_rag:
            if self.case_store is None:
                raise ValueError("启用了 use_case_rag=True，但未加载 CaseStore（cases.json）")
            else:
                pass
            query_physical_vector = extract_physical_vector(query_phys_stats)
            query_visual_vector = extract_visual_descriptor(
                query_image_paths, repo_root=self.repo_root
            )

            candidates: list[tuple[float, CaseMatch]] = []
            for case in self.case_store.cases:
                leaked, _reason = self.case_store.is_leaked(
                    case,
                    query_id=query_id,
                    query_source_id=query_source_id,
                    query_image_sha256=query_image_sha256,
                    query_optical_sha256=query_optical_sha256,
                    query_dhash=query_dhash,
                    query_footprint=query_footprint,
                    buffer_deg=self.leakage_buffer_deg,
                )
                if leaked:
                    filtered_leakage_count += 1
                    continue
                else:
                    pass

                # 拒答硬门控激活时仅允许返回 evidence_insufficient 拒答原型，清晰光学或部分缺模态时屏蔽拒答原型防错注。
                if abstention_gated:
                    if case.case_type != ABSTENTION_CASE_TYPE:
                        continue
                    else:
                        pass
                elif not evidence_insufficient and case.case_type == ABSTENTION_CASE_TYPE:
                    continue
                else:
                    pass

                phys_similarity = cosine_similarity(query_physical_vector, case.physical_vector)
                vis_similarity = cosine_similarity(query_visual_vector, case.visual_vector)
                score = round(
                    self.weight_phys * phys_similarity + self.weight_vis * vis_similarity, 4
                )
                candidates.append(
                    (
                        score,
                        {
                            "case_id": case.case_id,
                            "source_sample_id": case.source_sample_id,
                            "region_id": case.region_id,
                            "case_type": case.case_type,
                            "summary_text": case.summary_text,
                            "key_cues": case.key_cues,
                            "score": score,
                            "phys_sim": round(phys_similarity, 4),
                            "vis_sim": round(vis_similarity, 4),
                        },
                    )
                )

            candidates.sort(key=lambda pair: (-pair[0], str(pair[1]["case_id"])))
            picked: list[CaseMatch] = []
            seen_types: set[str] = set()
            for _, entry in candidates:
                if len(picked) >= top_k_cases:
                    break
                else:
                    pass
                entry_type = str(entry["case_type"])
                if entry_type not in seen_types or len(candidates) <= top_k_cases:
                    picked.append(entry)
                    seen_types.add(entry_type)
                else:
                    pass
            if len(picked) < top_k_cases:
                picked_ids = {str(entry["case_id"]) for entry in picked}
                for _, entry in candidates:
                    if len(picked) >= top_k_cases:
                        break
                    else:
                        pass
                    if str(entry["case_id"]) not in picked_ids:
                        picked.append(entry)
                        picked_ids.add(str(entry["case_id"]))
                    else:
                        pass
            else:
                pass
            cases = picked
        else:
            pass

        elapsed_ms = round((time.monotonic() - start_time_seconds) * 1000.0, 2)
        return RetrievalResult(
            use_rule_rag=use_rule_rag,
            use_case_rag=use_case_rag,
            rules=rules,
            cases=cases,
            filtered_leakage_count=filtered_leakage_count,
            anti_leakage_verified=True,
            abstention_gated=abstention_gated,
            retrieval_ms=elapsed_ms,
        )
