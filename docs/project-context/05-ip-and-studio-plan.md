# 05 · 专利软著布局与独立标注软件规划

[返回共享上下文](README.md) · [上一节：多窗口协作工作流](04-agent-workflow.md)

> **当前状态（2026-12-12）**：[GeoHazard Studio V1.0](../../apps/geohazard_studio/README.md) 已完成 12 例本地流程验证，形成 24 个预览视图。外部地图与模型服务、人工审核及独立事件核验尚未完成，详见[验收报告](../../apps/geohazard_studio/docs/acceptance-report.md)。

## 一、1 项发明专利 + 2 项软件著作权工程边界

| 知识产权目标 | 对应代码/文档载体 | 核心界定与隔离要求 |
|---|---|---|
| **软著 1** | `apps/geohazard_studio/`：《多源遥感地灾多任务智能标注与地学知识库构建系统》 | 独立应用工程，面向任意模态数据生产、GIS 确定性统计、MLLM 辅助标注、人工核验与模态感知 RAG 知识库编辑；**独立可运行、独立依赖清单、独立文档** |
| **软著 2** | `src/xiaomi_lens/`（任意模态自适应滑坡统一解译核心框架） | 面向 T1～T6 任意模态滑坡统一解译推理软件系统，通过 `BaseLandslideInterpreter` 与原 `Xiaomi-Lens-0` 基线隔离扩展 |
| **发明专利 1** | 围绕任意模态三大创新点与 T1～T6 解译管线沉淀的技术交底书与核心实现 | 专利主线：《**一种面向任意模态遥感输入的动态门控融合、模态感知知识校准与跨尺度提示引导滑坡解译方法**》 |

## 二、`apps/geohazard_studio/` 四大核心功能模块契约

软件输出产物直接供给核心集 2（独立真实区域黄金测试集）与双模态 RAG 知识库，全流程原生兼容纯光学及任意多源子集：

1. **任意模态栅格与 OSM 承灾体矢量加载配准**：
   - 支持以 RGB 为锚点动态加载可选多光谱/红外、InSAR、DEM 栅格及 OSM 道路、建筑、水系、关键设施矢量；自动校验 CRS 一致性并显式记录可用模态掩码 `available_modalities`，仅输入 RGB 时无报错运行。
2. **GIS 确定性物理统计与缓冲区威胁分析**：
   - 按当前实际加载图层自适应执行确定性计算（有 OSM 时计算 50 m / 100 m / 500 m 承灾体缓冲区关系；仅当存在 DEM 时计算坡度/坡向/高差与下坡流路；仅当存在 InSAR 时计算相对偏移与覆盖率），自动生成可追溯的**原子事实 JSON**，支撑 **T3 条件指代提示**与 **T4 客观空间问答**。
3. **多模态大模型 API 起草、人工核验与多子集 Benchmark 导出**：
   - 调用外部 MLLM API（如 Gemini 4，全量 JSONL 断点缓存）生成研判草案；提供交互式看图与矢量叠加核验界面，支持专家修订并显式打标**强混淆负例**与**两类分层拒答（`quality_occlusion` 质量遮挡 vs. `modality_overreach` 缺模态越界）**，强制记录 `human_reviewed` 日志；
   - **Benchmark 导出器**支持为同一样本生成不同模态子集（仅 `RGB` / `RGB+DEM` / 全多源）的**同地点模态递进评测视图**，并自动派生对应的**“缺模态越界拒答”标准测试题**。
4. **模态感知 RAG 知识库工坊与五重防泄漏审计**：
   - 可视化编辑 `rules.json`（强校验 `source_pdf` 溯源与禁 `mm/yr`）与 `cases.json`（覆盖正例、易混淆负例与两类拒答原型），**强制为每条规则卡片与案例原型打标 `required_modalities` 路由字段**（如 `["RGB"]`、`["RGB","DEM"]`、`["RGB","InSAR","DEM"]`）；内置五重防泄漏审计导出 `leakage_audit.json`。

## 三、目录隔离与防循环依赖红线

- **严格单向边界**：`apps/geohazard_studio/` 严禁导入 `src/xiaomi_lens/model/`、`src/xiaomi_lens/train/`、`src/xiaomi_lens/large_scale/`，亦禁止反向被训练/推理代码 import；两者仅通过标准化磁盘产物（`benchmark.json`、`rules.json`、`cases.json`、`dpo_pairs.jsonl`、`leakage_audit.json`）交互。
- **首发验证目标**：以 **2026 年中尼边境“8·26”特大泥石流灾害**为首个端到端样板事件，跑通从多源+OSM 导入到 T1～T6 黄金测试集、同地点多子集视图与模态感知 RAG 双库导出的全闭环。
