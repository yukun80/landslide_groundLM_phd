"""可插拔双模态滑坡解译 RAG 模块（严禁耦合底层模型私有张量）。"""

from .case_store import (
    ABSTENTION_CASE_TYPE,
    NEGATIVE_CASE_TYPE,
    POSITIVE_CASE_TYPES,
    VALID_CASE_TYPES,
    CasePrototype,
    CaseStore,
    dhash_close,
    extract_physical_vector,
    extract_visual_descriptor,
    footprints_overlap,
)
from .retriever import BimodalRetriever, RetrievalResult
from .rule_store import ALLOWED_STAT_KEYS, VALID_RULE_CATEGORIES, RuleCard, RuleStore

__all__ = [
    "ABSTENTION_CASE_TYPE",
    "ALLOWED_STAT_KEYS",
    "BimodalRetriever",
    "CasePrototype",
    "CaseStore",
    "NEGATIVE_CASE_TYPE",
    "POSITIVE_CASE_TYPES",
    "RetrievalResult",
    "RuleCard",
    "RuleStore",
    "VALID_CASE_TYPES",
    "VALID_RULE_CATEGORIES",
    "dhash_close",
    "extract_physical_vector",
    "extract_visual_descriptor",
    "footprints_overlap",
]
