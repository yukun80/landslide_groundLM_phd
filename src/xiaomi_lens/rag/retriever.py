"""双模态混合检索器：规则条件检索、拒答硬门控与物理/视觉混合案例原型检索（零模型耦合）。"""

from __future__ import annotations

import math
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
from .isolation import perceptual_code, reserved
from .observations import reasons_for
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
    valid_pixel_ratio_raw = physical_stats.get("optical_valid_ratio",physical_stats.get("valid_pixel_ratio"))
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
    trace: dict = field(default_factory=dict)
    abstention_type: str | None = None
    active_modalities: tuple[str,...] = ()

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
        available_modalities=("RGB",), quantitative=(), supplied=None, question="", hazard="landslide",
        preliminary_probability=None, auxiliary_probability=None, matched_calibration=False,
        adaptive_trigger=True, query_phash=None, query_event="", query_visual=None, excluded_ids=(),
    ) -> RetrievalResult:
        start_time_seconds = time.monotonic()
        rules: list[RuleRecord] = []
        cases: list[CaseMatch] = []
        filtered_leakage_count = 0

        available = set(available_modalities)
        quantitative = set(quantitative) & available
        reasons = reasons_for(question, set(supplied if supplied is not None else available), available, quantitative)
        evidence_insufficient = is_evidence_insufficient_stats(query_phys_stats)
        abstention_gated = bool(abstention_gating and evidence_insufficient)
        rejected = {}
        probability = preliminary_probability
        entropy = None
        gap = None
        if probability is not None and 0 <= probability <= 1:
            entropy = -sum(p*math.log2(p) for p in (probability,1-probability) if p>0)
            if (matched_calibration and auxiliary_probability is not None and 0 <= auxiliary_probability <= 1
                    and quantitative & {"DEM","InSAR"}):
                gap = abs(probability-auxiliary_probability)
        # 预先固定的开发阈值，不是精度标定结果。
        trigger = ("ablation" if not adaptive_trigger else "conflict" if gap is not None and gap>=.5
                   else "uncertain" if entropy is not None and entropy>=.8
                   else "unavailable" if entropy is None else "confident")
        trace = dict(trigger=trigger, entropy=entropy, probability_gap=gap, rejected=rejected, issues=reasons,
                     thresholds={"entropy":.8,"gap":.5,"source":"固定开发值，未标定"})
        visual = (list(query_visual) if query_visual is not None else
                  extract_visual_descriptor(query_image_paths[-1:],repo_root=self.repo_root) if query_image_paths else [])
        if use_rule_rag and self.rule_store is not None:
            rules = self.rule_store.retrieve(query_phys_stats,top_k=top_k_rules,query_keywords=query_keywords,
                available_modalities=available,quantitative=quantitative,hazard=hazard,rejected=rejected,
                visual_vector=visual)
        if (use_case_rag and self.case_store is not None and
                trigger in ("ablation","conflict","uncertain")):
            query_physical_vector = extract_physical_vector(query_phys_stats)
            candidates: list[tuple[float, CaseMatch]] = []
            for case in self.case_store.cases:
                leaked, reason = self.case_store.is_leaked(
                    case,query_id=query_id,query_source_id=query_source_id,
                    query_image_sha256=query_image_sha256,query_optical_sha256=query_optical_sha256,
                    query_dhash=query_dhash,query_footprint=query_footprint,buffer_deg=self.leakage_buffer_deg)
                if (leaked or case.source_sample_id in excluded_ids or reserved(case.to_dict())
                        or (query_event and case.event_id == query_event)
                        or (query_phash is not None and case.phash is not None
                            and (perceptual_code(query_phash)^perceptual_code(case.phash)).bit_count()<=4)):
                    filtered_leakage_count += 1
                    rejected[case.case_id] = reason or "来源隔离"
                    continue
                if (not case.verified or hazard not in case.hazard_types or not case.required_modalities
                        or not set(case.required_modalities).issubset(available)
                        or (set(case.required_modalities) & {"InSAR","DEM"} and case.units and
                            not (set(case.required_modalities)&{"InSAR","DEM"}).issubset(quantitative))
                        or not query_footprint or not case.footprint
                        or not (case.optical_sha256 or case.image_sha256)):
                    rejected[case.case_id] = "审核、空间或模态不足"
                    continue
                if ((abstention_gated and case.case_type != ABSTENTION_CASE_TYPE)
                        or (not evidence_insufficient and case.case_type == ABSTENTION_CASE_TYPE)):
                    rejected[case.case_id] = "质量不匹配"
                    continue
                # 旧向量最后四个视觉分量混合了辅助灰度。只比较 RGB 段。
                vis_similarity = phys_similarity = None
                numerator = denominator = 0.
                if (len(visual)>=16 and len(case.visual_vector)>=16 and any(visual[:16])
                        and any(case.visual_vector[:16])):
                    vis_similarity = cosine_similarity(visual[:16],case.visual_vector[:16])
                    numerator += self.weight_vis * vis_similarity
                    denominator += self.weight_vis
                fields = [(2,"mean_slope_deg","deg"),(3,"p90_slope_deg","deg"),(4,"relief_m","m"),
                          (5,"steep_ratio_gt25","ratio")]
                comparable = [i for i,k,u in fields if "DEM" in quantitative and "DEM" in case.required_modalities
                              and k in query_phys_stats and case.units.get(k)==u and i<len(case.physical_vector)]
                if comparable:
                    left = [query_physical_vector[i] for i in comparable]
                    right = [case.physical_vector[i] for i in comparable]
                    if any(left) and any(right):
                        phys_similarity = cosine_similarity(left,right)
                        numerator += self.weight_phys * phys_similarity
                        denominator += self.weight_phys
                if denominator<=0:
                    rejected[case.case_id] = "没有共同可比项"
                    continue
                score = round(numerator/denominator,6)
                candidates.append((score,dict(case_id=case.case_id,source_sample_id=case.source_sample_id,
                     region_id=case.region_id,case_type=case.case_type,summary_text=case.summary_text,
                     source_ref=case.source_ref or case.source_sample_id,source_page=case.source_page,
                     key_cues=case.key_cues,score=score,phys_sim=phys_similarity,vis_sim=vis_similarity,
                     required_modalities=case.required_modalities)))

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

        trace["hits"] = [dict(id=row["rule_id"],source=row.get("source_pdf"),page=row.get("source_section_or_page"),
                              kind=row.get("chunk_type"),score=row.get("score"),visual=row.get("visual_similarity")) for row in rules]
        trace["hits"].extend(dict(id=row["case_id"],score=row["score"],physical=row["phys_sim"],visual=row["vis_sim"],
                                  source=row["source_ref"]) for row in cases)
        elapsed_ms = round((time.monotonic() - start_time_seconds) * 1000.0, 2)
        return RetrievalResult(
            use_rule_rag=use_rule_rag,
            use_case_rag=use_case_rag,
            rules=rules,
            cases=cases,
            filtered_leakage_count=filtered_leakage_count,
            anti_leakage_verified=bool(not cases or query_footprint),
            abstention_gated=abstention_gated,
            retrieval_ms=elapsed_ms,trace=trace,
            active_modalities=tuple(sorted(available)),
            abstention_type="quality_occlusion" if abstention_gated else next(iter(reasons.values()),None),
        )
