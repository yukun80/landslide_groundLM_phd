# 项目总纲（SPEC）

本文件面向大模型与协作开发，只记录项目目标、全局红线、模块边界、外部契约与当前阶段，不写函数实现细节。人类阅读与代码学习请看 [docs/wiki/README.md](docs/wiki/README.md)。

## 1. 研究目标与核心问题

- **核心科学问题**。在遥感输入模态高度不确定（常态为纯光学 RGB，条件允许时动态接入 InSAR、DEM、红外、灾前影像等异构辅助图层）且任务由文本提示动态指定的条件下，构建一个“单模态稳健保底、多模态单调增益、跨尺度保留语境、缺模态诚实拒答”的滑坡多任务统一解译框架。
- **核心假设 H**。在统一的 T1～T6 评测体系及同地点模态递进消融（`RGB` -> `RGB+DEM` -> `RGB+InSAR+DEM`）下，三大创新模块协同集成后，相比 `Xiaomi-Lens-0` 微调基线及通用纯光学方案，能够在纯光学稳健保底的基础上，随辅助模态接入实现分割精度、分层拒答、原子事实问答、证据溯源研判与大景效率和隐蔽滑坡召回率的显著且单调可归因提升。
- **演进说明**。后续对比模型选型与核心算法迭代将围绕新构建的基准数据集重新开展，所有新增实验须遵守本总纲约束。

## 2. 全局不可违背红线

1. **任意模态优雅降级**。任何算法、RAG、大景管线、评测脚本与标注软件均不得假设 `InSAR` 或 `DEM` 必然存在。仅输入 `RGB` 与文本提示时，全链路须零报错跑通，并在被追问缺失模态物理量时触发 `modality_overreach` 拒答。
2. **T1～T6 评测口径锁死**。分割严格仅使用分场景 `mIoU`、`F1`、`cIoU`，严禁引入任何边缘检测定量指标。无物理标定单位时严禁编造 `mm/yr` 形变速率，严禁隐藏失败样本。
3. **基线保护与目录隔离**。严禁改动 `Xiaomi-Lens-0-raw/` 或破坏 `Xiaomi-Lens-0` 原有训练、推理、评测与本地演示管线，新模型须经统一解译接口隔离扩展。`apps/geohazard_studio/` 与 `src/xiaomi_lens/` 严禁互相导入，仅通过磁盘发布包交互。`src/xiaomi_lens/rag/` 严禁导入 `torch` 或底层模型张量。
4. **数据只读与空间防泄漏**。`datasets/GVLM_1.1_8bit/` 保持缺地形原貌，不外挂外源 DEM。外部原始库 `/home/yukun80/codes/datasets/` 只读不删。删除仓库内任何数据集前须解除依赖并经人工明确批准。V2 主训严禁混入跨域测试集 `Landslide4Sense` 与 `GVLM_1.1_8bit`，全流程执行五重防泄漏校验。
5. **诚实验证与历史不可改写**。区分已验证事实与待建规划，不把草稿或历史小样本冒充正式结论，不覆盖历史验证 JSON 证据。

## 3. 核心算法架构与模块边界

核心算法代码位于 `src/xiaomi_lens/`，划分为四个职责隔离的区块。

| 模块区块 | 路径归属 | 边界与职责 |
| --- | --- | --- |
| 受保护对照基线 | `Xiaomi-Lens-0-raw/`、`train.py`、`infer.py`、`eval/domain.py`、`src/xiaomi_lens/model/modeling_xiaomi_lens.py`、`pixel_mask_decoder.py`、`domain_runtime.py`、`train/domain_train.py`、`local_demo/` | 保持与已有权重 `checkpoints/Xiaomi-Lens-0` 及 `outputs/full-merged-finetune-prefetch1/best.pt` 的完整兼容性，仅通过适配器接入统一评测 |
| 创新点一（感知与架构） | `src/xiaomi_lens/model/`（`base_interpreter.py`、`xiaomi_lens_interpreter.py`、`physical_adapter.py`、`qwen35_sam2_interpreter.py`）与 `src/xiaomi_lens/train/qwen35_sam2_train.py` | 光学锚定（`Qwen3.5-4B` + `[SEG]` + `SAM-2`）加模态令牌化像素级可靠性门控（$g_m \in [0, 1]$，缺模态严格零残差旁路），配合随机模态丢弃与轻量证据偏好对齐（LoRA-DPO） |
| 创新点二（知识与推理） | `src/xiaomi_lens/rag/`（`snapshots.py`、`observations.py`、`isolation.py`、`knowledge.py`、`rule_store.py`、`case_store.py`、`retriever.py`） | 纯 CPU 零 `torch` 耦合。管理发布快照读取、原值与显示分离、五重防泄漏索引、模态感知知识路由（`required_modalities`）及两类分层拒答门控 |
| 创新点三（尺度与应用） | `src/xiaomi_lens/large_scale/`（`prior_screening.py`、`dynamic_window.py`、`geo_aggregator.py`、`pipeline.py`） | 光学主路保底加可选辅助模态并集增益粗筛、任务与尺度自适应动态视窗（仅存在定标 DEM 时叠加下坡坡向偏置）、地理对齐回拼与三策略公平对比 |

## 4. 任意模态运行矩阵与外部契约

### 任意模态运行一致性矩阵

| 输入模态子集 | 创新点一（门控行为） | 创新点二（知识路由与拒答） | 创新点三（大景粗聚焦与动态视窗） |
| --- | --- | --- | --- |
| 纯光学 `RGB` | 光学锚点直接运行，$g_m = 0$ 零开销旁路 | 仅路由 `["RGB"]` 知识，对形变或精确坡度提问触发 `modality_overreach` 拒答 | 纯光学主路保底 $S_{\text{opt}}$，承灾体任务采用各向同性语境半径外扩 |
| `RGB + IR` | 激活红外门控 $g_{\text{IR}}$，其余旁路 | 路由 `RGB` 与 `RGB+IR` 知识，对 InSAR 或 DEM 提问触发越界拒答 | 光学与红外并集粗筛，各向同性外扩 |
| `RGB + DEM` | 激活 DEM 门控 $g_{\text{DEM}}$，InSAR 旁路 | 路由含 DEM 知识，对 InSAR 活动性提问触发越界拒答 | 光学与地形并集粗筛，存在定标 DEM 时叠加沿下坡坡向偏置外扩 |
| `RGB + InSAR + DEM` | 联合激活全部可靠门控 $g_m \in [0, 1]$ | 全知识库路由加冲突触发自校准，仅在重度遮挡或失相干时触发 `quality_occlusion` 拒答 | 多源并集召回隐蔽滑坡，叠加下坡坡向偏置外扩 |

### 三项稳定外部契约

1. **统一解释器契约**。`BaseLandslideInterpreter.predict` 接收必选 `rgb`，所有辅助模态（`dem`、`insar`、`aux_modalities`、`rag_context`）均可选且默认为 `None`，返回统一结构 `InterpreterPrediction`，支持经 `build_interpreter` 热切换基线与自研模型。
2. **标注软件到算法侧的磁盘契约**。两者仅通过离线发布包交互，标准产物包括 `benchmark.json`（含 `abstention_type` 与同地点多模态子集视图）、`rules.json` 与 `cases.json`（强制带 `required_modalities` 与溯源字段）、`manifest.json` 及 `leakage_audit.json`（`leaks_found == 0`）。
3. **大尺幅输出契约**。单景推理产物包含 `roi_plans.json`、`roi_logs.jsonl`、`fused_mask.tif`（0 背景、1 目标、255 无效）、`hazards.geojson`、`hazard_cards.json` 与 `comparison_metrics.json`（禁止包含任何边缘检测指标键）。

## 5. 数据集分层与 T1～T6 评测体系

### 数据分层与当前实盘口径

- **本地已落盘数据（`datasets/`）**。核心集 1 `landslide_lens_full_positive_v1` 经 2026-12-13 筛选留存 10,282 例并迁出 8,705 例至 `_to_review`；核心集 2 `formal_benchmark_v2` 筛选留存 74 例评测、120 例拒答补充与 22 条案例并迁出其余至 `_to_review`；大尺幅实景 `GVLM_1.1_8bit` 保留 7 景无 DEM 原貌。历史清理细节见 [docs/archive/dataset-audit-2026-12.md](docs/archive/dataset-audit-2026-12.md)。
- **外部只读公开库（`/home/yukun80/codes/datasets/`）**。按四层接入，Stage 1 光学预热（`GDCLD`、`LMHLD`、须先消除 311 处跨划分重叠的 `LandslideBench_agent`），Stage 2 多源精调（`multimodal-landslide-dataset`、`Sen12Landslides` 及可选外部 `Haiti-MM-Landslide`），V2 严格隔离的跨域测试集（`Landslide4Sense`、`GVLM_1.1_8bit`），以及仅用于语言防遗忘的 `describe_datasets`。
- **独立真实区域黄金测试集（规划待建）**。由 `apps/geohazard_studio/` 构建 100% 地理与时间隔离的多任务黄金集，以 **2026 年中尼边境“8·26”特大泥石流灾害**为首发锚点事件，后续扩充国内（筠连、大方、彭水）与国际（Blatten、委内瑞拉、Wayanad、Enga）事件池，支持同地点模态递进视图。

### T1～T6 锁定评测矩阵

| 任务 | 评测目标 | 锁定定量指标 |
| --- | --- | --- |
| T1 | 存在性判别与两类分层拒答（`quality_occlusion` / `modality_overreach`） | `Accuracy`、`F1`、分类 `Abstention F1` |
| T2 | 分场景精细分割（常规滑坡 / 隐蔽与活动滑坡） | 分场景 `mIoU`、`F1` |
| T3 | 风险导向条件指代分割（结合承灾体距离或显著形变条件） | `mIoU`、`cIoU` |
| T4 | 物理与环境关系原子问答（GIS 确定性统计生成） | `QA Accuracy`、`Atomic Fact P/R` |
| T5 | 证据溯源结构化研判报告 | 物理一致性得分与清单式评审得分 |
| T6 | 纯光学与多源双场景大景对比（均匀滑窗 / 纯光学粗筛 / 本方法） | 总耗时与加速比、隐蔽滑坡召回率、整景 `mIoU / F1` |
| 递进消融 | 同一权重在同地点依次输入 `RGB` -> `RGB+DEM` -> `RGB+InSAR+DEM` | 纯光学保底、缺模态诚实拒答与多源单调增益曲线 |

## 6. 独立标注与知识库软件（apps/geohazard_studio）

- **定位与隔离**。独立离线运行的多源遥感地灾标注与知识库构建系统，为**发明专利 2** 工程载体，独立维护依赖、测试、启动脚本与操作手册，严禁与 `src/xiaomi_lens/` 产生双向代码依赖。本地操作说明见 [apps/geohazard_studio/README.md](apps/geohazard_studio/README.md)。
- **现行 v5 能力边界**。支持多源只读登记、质量分流、按原图配额锁定工作集与回收站；支持定标感知物理统计（区分无标定浮点、显示级 8-bit 与标定物理量）及符号对称 InSAR 对比；支持 SAM-2 交互精修、碎块面积过滤、按灾种连续编号与按来源批量核对；支持 v5 OpenAI-Compatible 视觉填槽（默认百炼 `qwen4-max`、8 槽纯视觉原子证据、4-Gate 硬拦截与软告警、单一事实源双轨确定性渲染 T5 与 T1～T4）；提供默认只读、按需人工修订并保护手改文字的工作台界面；支持离线知识包发布、五重防泄漏审计及零额外 API 成本的反事实模态遮挡导出。
- **交付边界**。原始数据与工作区 `workspace/` 留在本地不入库，仅向算法侧输出经隔离审计的标准发布包与知识包。

## 7. 知识产权与当前迭代阶段

- **知识产权边界（截至 2026-12-27）**。发明专利 1 围绕 `src/xiaomi_lens/` 光学引导多源解译主线，发明专利 2（原软著 1 调整）围绕 `apps/geohazard_studio/` 物理约束多任务标注生成主线，两者均已完成内部审阅稿并归档于同级交付目录 `../landslide_groundLM_phd_mission/patent/`（未对外公开、未正式提交）；软著 2 对应 `src/xiaomi_lens/` 统一解译软件系统。
- **当前阶段状态**。
  - `apps/geohazard_studio/` 已完成 v5 管线重构与本地单元测试，正在推进新基准样本核对与标注生产。
  - `src/xiaomi_lens/` 已完成任意模态模型、RAG 观测/知识包/隔离与大尺幅管线的代码骨架、CPU 自检及单卡 RTX 4090D 短程冒烟，正式模型训练、对比实验与算法进一步迭代将在新基准就绪后重新启动。
  - 独立真实区域黄金测试集构建与最终 T1～T6 全量评测尚未执行。
