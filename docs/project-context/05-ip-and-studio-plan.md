# 05 · 专利软著布局与独立标注软件规划

[返回共享上下文](README.md) · [上一节：多窗口协作工作流](04-agent-workflow.md)

**软著 1 正式发布版本为 [GeoHazard Studio V1.0](../../apps/geohazard_studio/README.md)**，包含本地双模型联合研判等现有功能。下表沿用研发阶段编号，历史验收记录与归档包保持原样。

|**研发阶段记录**|本机验证范围|
|---|---|
|[V1.0 候选小区域过滤和勾选删除](../../apps/geohazard_studio/docs/acceptance-fragments.md) · 2026-12-14|离线合成图上，过滤后保留 8 个，与保存 148 个再整批删除 140 个的结果逐像素相同。128 图保留前景点命中的单像素。未改正式标注，未评定模型准确度。|
|[V1.0 各灾种实例编号](../../apps/geohazard_studio/docs/acceptance-numbering.md) · 2026-12-14|同一张合成图过滤后剩 10 个区域，画布、列表与统计为 #1–#10。旧图文成套保留，切换编号需复核。未修改正式样本或评价分割精度。|
|[V1.0 按来源精修与单人审核](../../apps/geohazard_studio/docs/acceptance-solo.md) · 2026-12-14|六张同图离线对照，逐图与集中确认结果一致。分页与跨页选择另用 1,201 张合成图检查。统计和编号图可单独刷新，文字审核、案例收录和正式导出仍各自把关。未操作正式库。|
|[V1.0 掩膜精修与整组核对](../../apps/geohazard_studio/docs/acceptance-mask-refinement.md) · 2026-12-13|SAM-2 只生成可对照建议，逐图核对后开放批量文字。只试做 20 张训练图副本，正式千张名单未修改。尚未评定准确度。|
|[正式 V1.0 修复与验证](../../apps/geohazard_studio/docs/repair-report-v1.md) · 2026-12-13|单张与批量起草共同保护人工文字，按实际图层复查导出。旧模型流程只读，基准导出集中到“导出与合并”，固定示例仅供独立测试。|
|[正式 V1.0 架构回顾](../../apps/geohazard_studio/docs/architecture-review.md) · 2026-12-13|工作台已停机。只读核对正式库，隔离复现旧起草路径覆盖人工文字和旧校验脚本误报。仅列清理建议，未改应用业务逻辑。历史同名源码包为原型。|
|[GeoHazard Studio V4.2](../../apps/geohazard_studio/docs/acceptance-report-v42.md) · 2026-12-13|本机双模型分阶段研判。所选工作集可只起草文字，人工修订保留对照，已核验跳过。云端界面只保留手动选择的 DeepSeek 读图。验证仅在副本上生成，不改变正式审核。|
|[工作集升级复查](../../apps/geohazard_studio/docs/cohort-trash.md) · 2026-12-13|工作台检查页面与后台兼容性，重复启动会保留原服务。正式库备份升级后，15 张原表逐行核对一致。正式页面逐个打开删除确认窗并取消，删除和恢复仅在副本验证。|
|[工作集回收站](../../apps/geohazard_studio/docs/cohort-trash.md) · 2026-12-13|支持移除和恢复工作集。正式库副本验证保留原有 1,000 张主集、200 张备用、30 张试做草稿及 821 条排除决定。正式库未删除工作集。|
|[工作集与试做](../../apps/geohazard_studio/docs/dev1000.md) · 2026-12-13|正式工作区锁定滑坡开发集 1,000 张，训练、验证、测试各 800、100、100 张，另留 200 张。只为其中 30 张离线起草，尚未人工核验。主集有 698 张无坐标，地理隔离未证实。|
|[GeoHazard Studio V4.1](../../apps/geohazard_studio/README.md) · 2026-12-13|[登记与导入](../../apps/geohazard_studio/docs/imports.md)共用目录规则，支持整目录固定划分、历史待复核和后台续导。真实目录只做预检。[V4.1 验收](../../apps/geohazard_studio/docs/acceptance-report-v41.md)|
|[GeoHazard Studio V4.0](../../apps/geohazard_studio/README.md) · 2026-12-13|[图表知识包](../../apps/geohazard_studio/docs/knowledge-v4.md)与[原图配额工作集](../../apps/geohazard_studio/docs/cohorts.md)已离线验证。扩量时复用 100/100 张，外部向量化和专家核验仍待验证。[V4 验收](../../apps/geohazard_studio/docs/acceptance-report-v4.md)|
|[GeoHazard Studio V3.0](../../apps/geohazard_studio/README.md) · 2026-12-12|支持目录预检、异常分流、同图多灾种审核与增量合并。原 200 条开发记录用途不变。新测试包不计入人工金标。[V3 验收](../../apps/geohazard_studio/docs/acceptance-report-v3.md)|
|[GeoHazard Studio V2.0](../../apps/geohazard_studio/README.md) · 2026-12-12|24 例离线流程，5 例疑似重叠隔离。v1 收入 19 例，v2 仅为 3 例自动化流程测试。外部模型、专家审核和独立区域核验待完成。[V2 验收](../../apps/geohazard_studio/docs/acceptance-report-v2.md)|
|[V1 历史验收](../../apps/geohazard_studio/docs/acceptance-report.md)|12 例、24 个预览视图。历史数据保留。|

当前工作台支持逐实例修订、撤销、原始对比和替换。每次变更都要重新核对统计、编号图、文字及已收录案例。OSM 默认关闭，纯光学与无坐标样本可继续生产。来源级声明只作为人工复核依据。详见[批处理与版本](../../apps/geohazard_studio/docs/batch-pipeline.md)。

## 一、2 项发明专利 + 1 项软件著作权工程边界

| 知识产权目标 | 对应代码/文档载体 | 核心界定与隔离要求 |
|---|---|---|
| **发明专利 2（原软著 1 调整）** | `apps/geohazard_studio/`：面向多源遥感地灾的物理约束多任务标注生成方法及系统 | 独立离线标注与数据治理工程，聚焦只读质检分流、双标识距离变换安全掩膜精修、任意模态物理约束隔离双模起草与人工保护、同地点多模态递进派生及五重防泄漏证据发布；**独立可运行、独立依赖清单、独立文档** |
| **软著 2** | `src/xiaomi_lens/`（任意模态自适应滑坡统一解译核心框架） | 面向 T1～T6 任意模态滑坡统一解译推理软件系统，通过 `BaseLandslideInterpreter` 与原 `Xiaomi-Lens-0` 基线隔离扩展 |
| **发明专利 1** | 围绕任意模态三大创新点与 T1～T6 解译管线沉淀的技术交底书与核心实现 | 专利主线：《**一种光学影像引导的多源遥感滑坡解译方法及装置**》（聚焦在线门控融合、大景动态视窗回拼与在线熵/冲突触发检索） |

- **发明专利 1 脱敏进度（2026-12-22）**：已完成查新检索与对比文件原文边界核对、技术交底书、发明专利申请文件四件套、全部 7 幅黑白示意图（含三类典型遥感滑坡场景解译与受控文字输出示意结果图及可编辑矢量图源）与审阅合订本 Word/PDF，并完成第 3 轮去防御化精修与排版复查收口，整体归档至同级交付目录 `../landslide_groundLM_phd_mission/patent/`；当前状态为**项目组与专利代理师内部审阅稿**（著录留由甲方填写，未对外公开，未提交官方电子申请）。
- **发明专利 2 脱敏进度（2026-12-22）**：原软著 1 已调整为发明专利 2（拟定题名：《一种面向多源遥感地灾的物理约束多任务标注生成方法及系统》），已完成国知局及公开渠道查新与对比文件原文边界核对、10 条源码公式规划、技术交底书、13 项权利要求申请文件四件套、全部 7 幅可编辑黑白矢量附图及审阅合订本 Word/PDF，并通过全套 Word `officecli` 零报错校验与合订 PDF 逐页视觉复查（与发明专利 1 保持零权利要求重叠），整体归档至同级交付目录 `../landslide_groundLM_phd_mission/patent/多源遥感地灾物理约束多任务标注生成/`；当前状态为**项目组与专利代理师内部审阅稿**（著录留空由甲方填写，未对外公开，未提交官方电子申请）。

## 二、`apps/geohazard_studio/` 四大核心功能模块契约

软件输出产物直接供给核心集 2（独立真实区域黄金测试集）与双模态 RAG 知识库，全流程原生兼容纯光学及任意多源子集：

1. **任意模态栅格与 OSM 承灾体矢量加载配准**：
   - 支持以 RGB 为锚点动态加载可选多光谱/红外、InSAR、DEM 栅格及 OSM 道路、建筑、水系、关键设施矢量；自动校验 CRS 一致性并显式记录可用模态掩码 `available_modalities`，仅输入 RGB 时无报错运行。
2. **GIS 确定性物理统计与缓冲区威胁分析**：
   - 按当前实际加载图层自适应执行确定性计算（有 OSM 时计算 50 m / 100 m / 500 m 承灾体缓冲区关系；仅当存在 DEM 时计算坡度/坡向/高差与下坡流路；仅当存在 InSAR 时计算相对偏移与覆盖率），自动生成可追溯的**原子事实 JSON**，支撑 **T3 条件指代提示**与 **T4 客观空间问答**。
3. **多模态大模型 API 起草、人工核验与多子集 Benchmark 导出**：
   - 调用本机模型或经确认的 DeepSeek 读图服务生成研判草案；提供交互式看图与矢量叠加核验界面，支持专家修订并显式打标**强混淆负例**与**两类分层拒答（`quality_occlusion` 质量遮挡 vs. `modality_overreach` 缺模态越界）**，强制记录 `human_reviewed` 日志；
   - **Benchmark 导出器**支持为同一样本生成不同模态子集（仅 `RGB` / `RGB+DEM` / 全多源）的**同地点模态递进评测视图**，并自动派生对应的**“缺模态越界拒答”标准测试题**。
4. **模态感知 RAG 知识库工坊与五重防泄漏审计**：
   - 可视化编辑 `rules.json`（强校验 `source_pdf` 溯源与禁 `mm/yr`）与 `cases.json`（覆盖正例、易混淆负例与两类拒答原型），**强制为每条规则卡片与案例原型打标 `required_modalities` 路由字段**（如 `["RGB"]`、`["RGB","DEM"]`、`["RGB","InSAR","DEM"]`）；内置五重防泄漏审计导出 `leakage_audit.json`。

## 三、目录隔离与防循环依赖红线

- **严格单向边界**：`apps/geohazard_studio/` 严禁导入 `src/xiaomi_lens/model/`、`src/xiaomi_lens/train/`、`src/xiaomi_lens/large_scale/`，亦禁止反向被训练/推理代码 import；两者仅通过标准化磁盘产物（`benchmark.json`、`rules.json`、`cases.json`、`dpo_pairs.jsonl`、`leakage_audit.json`）交互。
- **首发验证目标**：以 **2026 年中尼边境“8·26”特大泥石流灾害**为首个端到端样板事件，跑通从多源+OSM 导入到 T1～T6 黄金测试集、同地点多子集视图与模态感知 RAG 双库导出的全闭环。
