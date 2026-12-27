# 项目实现百科（Wiki）

[返回仓库首页](../../README.md) · [项目总纲 SPEC](../../SPEC.md) · [历史归档](../archive/README.md)

本百科写给研究者本人阅读，按 2026-12-27 的现行真实代码解释每个模块如何实现、数据如何流转以及常用命令怎么运行。给大模型看的精简大纲在 [SPEC.md](../../SPEC.md)，日常迭代只需在需求变更时让 AI 先更新 `SPEC.md` 再写代码，阶段结束后再让 AI 同步本百科对应章节。

## 按目标选择阅读路线

- **10 分钟掌握全局**。先看 [01 系统架构总览](01-system-overview.md)，再看 [06 数据集与 T1～T6 评测](06-datasets-and-evaluation.md)。
- **深入三大算法创新实现**。依次阅读 [03 任意模态模型与训练](03-anymod-model-and-training.md)、[04 模态感知 RAG 与隔离](04-modality-aware-rag.md)、[05 大尺幅由粗到精管线](05-large-scale-coarse-to-fine.md)。
- **学习受保护基线源码**。阅读 [02 Xiaomi-Lens-0 对照基线](02-xiaomi-lens-baseline.md)，并进入其挂载的 73 份逐层源码教程 [docs/xiaomi-lens-0/README.md](../xiaomi-lens-0/README.md)。
- **操作标注软件与生产新基准**。阅读 [07 GeoHazard Studio 现行架构（v5）](07-geohazard-studio.md) 与 [Skydive 逐图掩膜核对剧本](playbooks/skydive-mm-mask-review.md)。

## 全部章节目录

| 章节 | 主题 | 涵盖代码范围 |
| --- | --- | --- |
| [01 系统架构总览](01-system-overview.md) | 双线工程边界、目录地图、端到端数据流与专利软著载体 | 全仓顶层结构 |
| [02 Xiaomi-Lens-0 对照基线](02-xiaomi-lens-baseline.md) | 基线保护边界、适配器封装、本地演示与 73 份基线源码教程入口 | `Xiaomi-Lens-0-raw/`、`domain_runtime.py`、`local_demo/`、`docs/xiaomi-lens-0/` |
| [03 任意模态模型与训练](03-anymod-model-and-training.md) | 统一解释器接口、动态门控插件、三阶段训练与同地点预览 | `src/xiaomi_lens/model/`、`src/xiaomi_lens/train/qwen35_sam2_train.py`、`scripts/train_qwen35_sam2.sh` |
| [04 模态感知 RAG 与隔离](04-modality-aware-rag.md) | 零 `torch` 耦合检索、观测与原值分离、五重防泄漏与两类拒答 | `src/xiaomi_lens/rag/`、`infer_rag.py`、`configs/rag_ablation.yaml` |
| [05 大尺幅由粗到精管线](05-large-scale-coarse-to-fine.md) | 光学保底与辅助并集粗筛、动态视窗、高斯回拼与三策略对比 | `src/xiaomi_lens/large_scale/`、`tools/run_large_scale_comparison.py`、`configs/large_scale_eval.yaml` |
| [06 数据集与 T1～T6 评测](06-datasets-and-evaluation.md) | 本地实盘规模、外部原始库四层规划、黄金测试集与日常回归检查 | `datasets/`、`eval/domain.py`、`tools/check_*.py` |
| [07 GeoHazard Studio（v5）](07-geohazard-studio.md) | 独立标注软件前后端分层、v5 模态白名单管线、4-Gate 与知识导出 | `apps/geohazard_studio/` |
| [操作剧本 · Skydive 掩膜核对](playbooks/skydive-mm-mask-review.md) | 用 Skydive 在 Studio 逐图核对 `mm-dataset` 掩膜的细则与 7 组对照图 | `docs/wiki/playbooks/` |

## 何时同步本百科

- 新增模块、改写数据流、更换默认模型或更新命令行参数后，让 AI 同步受影响的 `01` 到 `07` 章节。
- 仅调整局部私有函数或临时调参实验时，不必每次改动都更新百科。
- 每次同步后运行 `python3 tools/check_docs.py` 确认全仓链接与结构无误。
