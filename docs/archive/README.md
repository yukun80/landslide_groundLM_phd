# 历史文档只读归档

[返回文档目录](../README.md) · [项目总纲 SPEC](../../SPEC.md) · [现行百科 Wiki](../wiki/README.md)

本目录仅保留三份有长期查证价值的历史摘要与审计记录，均为只读留档，**不作为当前开发、模型设计或评测的依据**。后续对比模型与算法设计将围绕新基准重新规划，当前规范以 [SPEC.md](../../SPEC.md) 为准，现行实现说明以 [docs/wiki/README.md](../wiki/README.md) 为准。

## 归档清单

1. [本地历史数据集清理与筛选审计（2026-12）](dataset-audit-2026-12.md)。记录 2026-12-10 清理 4 套冗余数据集（释放约 3.96 GB）及 2026-12-13 双核心集筛选拆出 `_to_review` 的实盘数字。
2. [V1 基线微调、描述修订与早期消融历史摘要](v1-baseline-history.md)。浓缩原 39 份早期单模态微调、描述改进 v2、本地推理与试点消融记录，保留 `outputs/full-merged-finetune-prefetch1/best.pt` 的训练口径与公平对照披露项。
3. [GeoHazard Studio V1 至 V4.2 研发与 dev1000 历史摘要](studio-history-2026-12.md)。浓缩原 18 份早期验收与审计报告，保留版本演进脉络和本机 `benchmark_dev_1000` 工作集锁定口径。

## 退役脚本说明

以下三份 2026-11 第一阶段单模态微调期的文档检查脚本保留原样供历史追溯，不再用于当前项目校验。

- `tools/check_domain_docs.py`
- `tools/check_desc_v2_docs.py`
- `tools/check_full_dataset_docs.py`

当前全仓文档、链接与受保护基线哈希的唯一校验入口为 `python3 tools/check_docs.py`。
