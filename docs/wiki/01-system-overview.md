# 01 系统架构总览与端到端数据流

[返回百科目录](README.md) · [下一章 · Xiaomi-Lens-0 对照基线](02-xiaomi-lens-baseline.md)

本仓库包含两条严格隔离的工程线。一条是以 `src/xiaomi_lens/` 为核心的多模态滑坡解译算法与评测工程（完整保护 `Xiaomi-Lens-0` 对照基线），另一条是以 `apps/geohazard_studio/` 为载体的独立离线标注与知识库构建软件。两条线之间不存在任何 Python 或前端互相导入，只通过磁盘上的标准发布包交互。

## 端到端系统数据流

```mermaid
flowchart LR
    RawData["只读原始数据<br/>/home/yukun80/codes/datasets/<br/>与本地 datasets/"]
    Studio["apps/geohazard_studio (v5)<br/>多源登记 / SAM-2 精修 / 8槽填槽+4-Gate / 知识工坊"]
    Pack["磁盘标准发布包<br/>benchmark.json / rules.json / cases.json<br/>manifest.json / leakage_audit.json"]
    RAG["src/xiaomi_lens/rag (零 torch)<br/>snapshots / observations / isolation<br/>knowledge / retriever"]
    Model["src/xiaomi_lens/model & train<br/>Qwen3.5-4B + SAM-2 + PhysicalModalityAdapter<br/>与受保护基线 XiaomiLensInterpreter"]
    Large["src/xiaomi_lens/large_scale<br/>prior_screening / dynamic_window<br/>geo_aggregator / pipeline"]
    Eval["T1-T6 评测与同地点递进消融<br/>RGB -> RGB+DEM -> RGB+InSAR+DEM"]

    RawData --> Studio
    Studio --> Pack
    Pack --> RAG
    RawData --> RAG
    RAG --> Model
    Model --> Large
    Model --> Eval
    Large --> Eval
```

## 全仓目录地图

| 路径 | 职责 | 隔离与保护属性 |
| --- | --- | --- |
| `SPEC.md`、`AGENTS.md`、`README.md` | AI 总纲、协作闭环与仓库入口 | 根目录精简层 |
| `docs/wiki/` | 面向人类阅读的现行实现百科与操作剧本 | 随里程碑同步 |
| `docs/xiaomi-lens-0/` | 原位保留的 73 份基线源码学习文档 | 保护原位不动，供 `Xiaomi-Lens-0-raw/` 链接 |
| `docs/archive/` | 3 份精简只读历史摘要与审计记录 | 只读留档，不指导新开发 |
| `docs/RAG_knowledge/` | 12 份地学规范与 InSAR 教材 PDF | 规则库溯源资产，只读不删 |
| `Xiaomi-Lens-0-raw/` | 原版上游源码与学习中文旁注 | 120 文件哈希锁定，严禁改动 |
| `src/xiaomi_lens/model/` | 基线模型、统一解译基类、物理适配门控与自研模型本体 | 经 `BaseLandslideInterpreter` 热切换 |
| `src/xiaomi_lens/rag/` | 观测读取、快照校验、五重防泄漏、离线知识包与双模态检索 | 严禁导入 `torch` 或模型张量 |
| `src/xiaomi_lens/large_scale/` | 物理与光学并集粗筛、动态视窗扩展、高斯回拼与三策略管线 | 严禁输出边缘检测定量指标 |
| `src/xiaomi_lens/train/` | 基线微调管线与自研多阶段训练（`qwen35_sam2_train.py`） | 保留基线 `domain_train.py` 兼容 |
| `src/xiaomi_lens/local_demo/` | `Xiaomi-Lens-0` 本地 Gradio 推理与地理坐标演示页 | 只读复用，不得破坏 |
| `apps/geohazard_studio/` | 独立标注、精修、v5 文本生成与知识库导出软件 | 独立虚拟环境、独立测试、零外部导入 |
| `configs/`、`scripts/`、`tools/`、`eval/` | 训练/消融/大景配置、启动封装、自检与评测脚本 | 统一入口执行 |
| `datasets/`、`checkpoints/`、`outputs/` | 本地数据集、模型权重与运行产物（默认 `.gitignore` 隔离） | 本地只读或受控产出 |

## 知识产权与工程载体对照

截至 2026-12-27，研究与工程成果对应三项知识产权载体。

| 知识产权项 | 工程载体 | 当前状态与技术边界 |
| --- | --- | --- |
| 发明专利 1 | `src/xiaomi_lens/` | 《一种光学影像引导的多源遥感滑坡解译方法及装置》，聚焦在线门控融合、大景动态视窗回拼与在线冲突触发检索。内部审阅稿归档于同级目录 `../landslide_groundLM_phd_mission/patent/` |
| 发明专利 2（原软著 1 调整） | `apps/geohazard_studio/` | 《一种面向多源遥感地灾的物理约束多任务标注生成方法及系统》，聚焦只读质检分流、掩膜安全精修、物理约束起草与反事实多模态派生导出。内部审阅稿归档于同级交付目录，与专利 1 零权利要求重叠 |
| 软著 2 | `src/xiaomi_lens/` | 面向 T1～T6 任意模态滑坡统一解译推理软件系统，通过 `BaseLandslideInterpreter` 与 `Xiaomi-Lens-0` 基线隔离扩展 |

## 核心设计演进提示

项目早期在 V1 单模态全正样本数据集上微调了 `Xiaomi-Lens-0` 基线，并在 `formal_benchmark_v2` 上跑通了三大创新模块的代码框架和单卡冒烟。随着 `apps/geohazard_studio/` 升级至 v5 并推进新基准构建，后续对比模型选型与核心算法迭代将围绕新基准重新展开。
