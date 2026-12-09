"""双模态混合检索器：规则条件检索 + 物理/视觉混合案例原型检索（零模型耦合）。"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .case_store import CaseStore, extract_physical_vector, extract_visual_descriptor
from .rule_store import RuleStore


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-8 or va.shape != vb.shape:
        return 0.0
    return float(np.dot(va, vb) / denom)


@dataclass
class RetrievalResult:
    use_rule_rag: bool
    use_case_rag: bool
    rules: list[dict[str, Any]] = field(default_factory=list)
    cases: list[dict[str, Any]] = field(default_factory=list)
    filtered_leakage_count: int = 0
    anti_leakage_verified: bool = True
    retrieval_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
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
    ):
        self.rule_store = rule_store
        self.case_store = case_store
        self.weight_phys = float(weight_phys)
        self.weight_vis = float(weight_vis)
        self.repo_root = repo_root

    def retrieve(
        self,
        query_phys_stats: dict[str, Any],
        query_image_paths: list[str | Path],
        *,
        use_rule_rag: bool = False,
        use_case_rag: bool = False,
        top_k_rules: int = 3,
        top_k_cases: int = 2,
        query_id: str | None = None,
        query_source_id: str | None = None,
        query_image_sha256: str = "",
        query_optical_sha256: str = "",
        query_dhash: int | None = None,
        query_footprint: list[float] | None = None,
        query_keywords: list[str] | None = None,
    ) -> RetrievalResult:
        t0 = time.monotonic()
        rules: list[dict[str, Any]] = []
        cases: list[dict[str, Any]] = []
        filtered = 0

        if use_rule_rag:
            if self.rule_store is None:
                raise ValueError("启用了 use_rule_rag=True，但未加载 RuleStore（rules.json）")
            rules = self.rule_store.retrieve(
                query_phys_stats, top_k=top_k_rules, query_keywords=query_keywords
            )

        if use_case_rag:
            if self.case_store is None:
                raise ValueError("启用了 use_case_rag=True，但未加载 CaseStore（cases.json）")
            q_phys = extract_physical_vector(query_phys_stats)
            q_vis = extract_visual_descriptor(query_image_paths, repo_root=self.repo_root)

            candidates: list[tuple[float, dict[str, Any]]] = []
            for case in self.case_store.cases:
                leaked, _reason = self.case_store.is_leaked(
                    case,
                    query_id=query_id,
                    query_source_id=query_source_id,
                    query_image_sha256=query_image_sha256,
                    query_optical_sha256=query_optical_sha256,
                    query_dhash=query_dhash,
                    query_footprint=query_footprint,
                )
                if leaked:
                    filtered += 1
                    continue
                s_phys = _cosine(q_phys, case.physical_vector)
                s_vis = _cosine(q_vis, case.visual_vector)
                score = round(self.weight_phys * s_phys + self.weight_vis * s_vis, 4)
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
                            "phys_sim": round(s_phys, 4),
                            "vis_sim": round(s_vis, 4),
                        },
                    )
                )

            candidates.sort(key=lambda x: (-x[0], x[1]["case_id"]))
            # 轻度去重：优先选择不同 case_type 的高分原型以增强对照覆盖
            picked: list[dict[str, Any]] = []
            seen_types: set[str] = set()
            for _, item in candidates:
                if len(picked) >= top_k_cases:
                    break
                if item["case_type"] not in seen_types or len(candidates) <= top_k_cases:
                    picked.append(item)
                    seen_types.add(item["case_type"])
            if len(picked) < top_k_cases:
                picked_ids = {p["case_id"] for p in picked}
                for _, item in candidates:
                    if len(picked) >= top_k_cases:
                        break
                    if item["case_id"] not in picked_ids:
                        picked.append(item)
                        picked_ids.add(item["case_id"])
            cases = picked

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return RetrievalResult(
            use_rule_rag=use_rule_rag,
            use_case_rag=use_case_rag,
            rules=rules,
            cases=cases,
            filtered_leakage_count=filtered,
            anti_leakage_verified=True,
            retrieval_ms=elapsed_ms,
        )
