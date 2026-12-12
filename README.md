# 项目文档入口

本项目以 `Xiaomi-Lens-0` 滑坡领域微调管线为完整对照基线，构建**任意模态自适应**的滑坡多任务统一解译框架（动态门控融合、模态感知自校准 RAG、光学保底+多源增益大景由粗到精），并配套独立标注与知识库构建软件 `apps/geohazard_studio/`。

## 共享上下文与多窗口协作（新窗口必读）

- **[项目共享上下文入口](docs/project-context/README.md)**：任意模态三大创新点、T1～T6 与模态递进评测、基线保护及黄金测试集规划。
- [GeoHazard Studio V1.0 · 本地标注、空间核验与知识库导出](apps/geohazard_studio/README.md)（已完成首轮本地验收，外部服务与人工审核待核验）。
- [专利软著布局与独立标注软件规划](docs/project-context/05-ip-and-studio-plan.md)：发明专利新版主线、2 软著边界与 `apps/geohazard_studio/` 契约。
- [本地历史数据集审计与清理记录](docs/project-context/dataset-audit.md)：已清理 4 套冗余集与终态核验。
- [未处理原始数据分层接入路线图](docs/project-context/raw-datasets-roadmap.md)：外部原始库只读保护与按分层接入策略。
- [五窗口多智能体协作蓝图与子窗口提示词](docs/multi_agent_roadmap.md)：S/A/B/C/D 白名单、契约与启动顺序。
- [项目协作与文档规则](AGENTS.md)：启动必读、任意模态优雅降级红线、目录隔离与文档同步闭环。

## 创新点模块说明

- [创新点一：自研多源模型本体与统一解译接口](docs/model_backbone_usage.md)
- [多源遥感滑坡双模态 RAG 统一框架](docs/rag_framework_usage.md)

## Xiaomi-Lens-0 基线与滑坡领域微调

- **[从学习总览开始](docs/xiaomi-lens-0/README.md)**：先看哪里、后看哪里。
- [代码目录](Xiaomi-Lens-0-raw)：保留中文注释的基线算法代码。
- [原项目中文说明](Xiaomi-Lens-0-raw/README_CN.md)：原有介绍与使用说明。
- [模型准备、数据抽取、训练、预测与评估](docs/domain-finetuning/README.md)
- [中文描述改进 v2：逐图复核、两版答案与检查结论](docs/description-v2/README.md)
- [全量正样本制作与逐图文字](docs/domain-finetuning/full-dataset/README.md)
- [全量测试集与本地推理页面](docs/local-inference/README.md)

## 文档索引与维护

- [文档目录](docs/README.md)：完整文档导航与专题索引。
- [维护检查单](docs/maintenance.md)：修改功能后同步核对与定期人工检查。

新增说明统一放在最外层 `docs/`，本页只提供精简入口。
