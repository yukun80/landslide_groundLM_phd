# V1 基线微调、描述修订与早期消融历史摘要

[返回归档目录](README.md) · [现行基线说明](../wiki/02-xiaomi-lens-baseline.md)

本页汇总 2026-11 至 2026-12 初第一阶段单模态与多图基线的关键事实，用于追溯已保留的基线权重 `outputs/full-merged-finetune-prefetch1/best.pt` 及其公平对照口径。原始 39 份分阶段记录已从工作区移除，必要时可在 git 历史中恢复（`git log -- docs/domain-finetuning docs/description-v2 docs/local-inference`）。

## 1. V1 全量正样本集与基线训练结果（2026-11）

- **原始训练规模**。`datasets/landslide_lens_full_positive_v1` 初始构建 18,987 条全正样本（训练 15,347、验证 1,512、测试 2,128），合并自 `GDCLD`、`Landslide4Sense` 与 `multimodal-landslide-dataset`。该数据集已于 2026-12-13 按基线掩膜质量筛选拆出 `_to_review`，详表见 [本地数据集审计记录](dataset-audit-2026-12.md)。
- **最优检查点**。本轮共训练 11 轮，最佳验证结果出现在第 7 轮，三个来源等权验证区域重合度（IoU）为 **38.15%**。全部轮次记录位于 `outputs/full-merged-finetune-prefetch1/`，推理权重为 `best.pt`。
- **测试缓存与本地演示**。2,128 张 V1 固定测试清单结果保存在 `outputs/full-merged-finetune-prefetch1-test/`。本地交互演示页面可通过 `scripts/start_demo.sh` 在 `http://127.0.0.1:7860` 查看，现行用法已整合至 [Xiaomi-Lens-0 对照基线](../wiki/02-xiaomi-lens-baseline.md)。
- **公平对比披露（强制）**。V1 基线 `best.pt` 训练时包含 `Landslide4Sense` 训练集 1,785 例，且训练集不含纯背景负样本，未验证背景误报率。在未来新基准与跨域评测中比较旧基线与新模型时，须明确披露该历史覆盖情况。

## 2. 中文描述改进 v2 关键结论（2026-11-12）

- 在 1,000 条样本上完成 533 条两遍独立看图复核（`GDCLD` 198、多光谱 174、多模态 161）。其中 477 条保留修订描述，56 条因无法确认而回退为基础统计句，另 467 条保持原样。
- 确立了沿用至今的物理表述红线。无物理标定单位的 InSAR 灰度图与编码值仅描述相对显示、局部形态与内外对比，不输出确定活动性判断或猜测的年速率 `mm/yr`。
- 核对证据归档在 `outputs/description-v2-archive/`（含完成报告、编码冒烟与逐项核对 JSON）及 `outputs/data-check-review-20261112.json`。结果属模型两遍复核，不等价于人工专家逐图确认。

## 3. 早期 RAG 试点消融诊断（2026-12 初）

- 早期试点报告位于 `outputs/exp_pilot_rag/research_report.md` 与 `outputs/exp_pilot_rag/failure_diagnosis.md`。
- 该轮消融暴露出早期纯正样本微调基线的三项短板，直接推动了后续 V2 任意模态自研架构与新基准建设。
  1. 结构化五段式研判输出合规率极低（`0.0250`）。
  2. 强混淆负样本误报率极高（`1.00`）。
  3. 仅靠提示词拼接检索结果会引发视觉与检索冲突，`Full` 组 `Abstention F1` 跌回 `0.0000`。
