"""可插拔双模态滑坡解译 RAG 模块（严禁耦合底层模型私有张量）。"""

from .case_store import (
    CasePrototype,
    CaseStore,
    dhash_close,
    extract_physical_vector,
    extract_visual_descriptor,
    footprints_overlap,
)
from .retriever import BimodalRetriever, RetrievalResult
from .rule_store import ALLOWED_STAT_KEYS, RuleCard, RuleStore

__all__ = [
    "ALLOWED_STAT_KEYS",
    "BimodalRetriever",
    "CasePrototype",
    "CaseStore",
    "RetrievalResult",
    "RuleCard",
    "RuleStore",
    "dhash_close",
    "extract_physical_vector",
    "extract_visual_descriptor",
    "footprints_overlap",
]
