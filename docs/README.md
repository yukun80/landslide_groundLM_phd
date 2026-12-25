# 文档目录

[返回项目入口](../README.md)

## 项目共享上下文（新窗口启动必读）

- **[共享上下文主索引](project-context/README.md)**：任意模态三大创新点、T1～T6 评测红线、基线保护与协作约定。
- [GeoHazard Studio V1.0 · 本地标注、空间核验与知识库导出](../apps/geohazard_studio/README.md)（已完成首轮本地验收，外部服务与人工审核待核验）。
- [Skydive 操作指南 · mm-dataset 滑坡掩膜核对](agent_prompts/skydive_mm_mask_review.md)（启动指令、逐图精修、碎块清理与 7 组本地对照图）。
- [专利软著布局与独立标注软件规划](project-context/05-ip-and-studio-plan.md)：发明专利新版主线、2 软著边界与 `apps/geohazard_studio/` 契约。
- [本地历史数据集审计与清理记录](project-context/dataset-audit.md)：本地数据终态、解耦与清理记录。
- [未处理原始数据分层接入路线图](project-context/raw-datasets-roadmap.md)：外部原始库只读保护与分阶段接入规划。
- [五窗口多智能体协作蓝图与子窗口提示词](multi_agent_roadmap.md)：S/A/B/C/D 分工、白名单与统一接口契约。

## 创新点模块与推理框架

- [任务 1　同地点预览与复跑](anymod-demo.md) · [大图](large-scale-usage.md) · [代码地图和函数](anymod-code.md) · [核对范围](anymod-checks.md)

- [创新点一：自研多源模型本体与统一解译接口](model_backbone_usage.md)
- [多源遥感滑坡双模态 RAG 统一框架](rag_framework_usage.md)
- [全量测试集与本地推理页面](local-inference/README.md)

## Xiaomi-Lens-0 对照基线

- [学习总览](xiaomi-lens-0/README.md)：按顺序阅读算法。
- [代码地图](xiaomi-lens-0/map/README.md)：逐文件用途。
- [函数速查](xiaomi-lens-0/functions/README.md)：按名称回查。
- [配置与示例](xiaomi-lens-0/config/README.md)：具体字段与选项。
- [检查记录](xiaomi-lens-0/checks/README.md)：验证依据和限制。

## 滑坡领域微调

- [模型准备、数据抽取、训练、预测与评估](domain-finetuning/README.md)
- [中文描述改进 v2](description-v2/README.md)：逐图复核、两版答案与检查结论；专题页见该入口。
- [全量正样本数据](domain-finetuning/full-dataset/README.md)：18,987 条全量数据准备、文字与验证记录。

## 维护

- [文档维护检查单](maintenance.md)

最外层 `docs/` 是新增文档的统一位置；算法目录内的 `docs/` 是原项目展示网站。
