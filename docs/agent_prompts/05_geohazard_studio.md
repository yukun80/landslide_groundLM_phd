# 子窗口 S 提示词：独立标注与模态感知 RAG 构建软件（`apps/geohazard_studio/`，软著 1）

[返回协作总览](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md) · [专利与软著规划](../project-context/05-ip-and-studio-plan.md)

请作为本项目的**独立软件架构师与地学数据生产系统工程师**，在独立子目录 `apps/geohazard_studio/` 构建《多源遥感地灾多任务智能标注与地学知识库构建系统》（软著 1），原生支持任意模态输入，首发跑通 **2026 年中尼边境“8·26”特大泥石流黄金测试集**的生产闭环。

## 一、定位、软著边界与隔离红线（最高优先级）
- **独立软件定位**：`apps/geohazard_studio/` 为独立可运行工程（自带 `README.md`、依赖清单、启动脚本与纯 CPU 单测），用于生产支撑 **T1～T6** 与**同地点模态递进消融**的黄金测试集和模态感知 RAG 双库。
- **任意模态优雅降级红线**：软件严禁假设 `InSAR` 或 `DEM` 必然存在；仅导入单张光学 `RGB`（可选加 OSM 矢量）时全流程须零报错运行，仅计算当前可用图层的确定性统计并显式记录缺失模态。
- **严禁循环依赖与评测红线**：**严禁导入 `src/xiaomi_lens/model/`、`src/xiaomi_lens/train/`、`src/xiaomi_lens/large_scale/`**；仅通过标准化磁盘产物（`benchmark.json`、多模态子集视图、`rules.json`、`cases.json`、`dpo_pairs.jsonl`、`leakage_audit.json`）交互。严禁引入边缘检测指标；InSAR 无绝对标定时严禁生成 `mm/yr`；MLLM API 全量 JSONL 断点缓存；`human_reviewed` 默认 `false`。遵守 `$sglang-coding-style`。

## 二、专属文件修改白名单
- **允许新建/修改**：`apps/geohazard_studio/**`、自建黄金测试集目录（默认 `datasets/golden_events/`）、`outputs/handoff/window_s_report.json`、`outputs/handoff/status.json` 中 `window_s` 键。
- **严格禁止修改**：`src/xiaomi_lens/`、`Xiaomi-Lens-0-raw/`、`tools/`、`configs/`、`datasets/landslide_lens_full_positive_v1/`、`datasets/formal_benchmark_v2/`、`datasets/GVLM_1.1_8bit/`。

## 三、四大核心模块与任意模态契约
1. **模块 1 · 任意模态栅格与 OSM 承灾体矢量加载配准（`ingestion/`）**：
   - 以 `RGB` 为锚点动态加载可选红外/多光谱、InSAR、DEM GeoTIFF 及 OSM 道路/建筑/水系/关键设施矢量；自动校验 CRS 配准，显式记录 `available_modalities` 而不强行补齐或伪造缺失图层。
2. **模块 2 · GIS 确定性物理统计与缓冲区威胁分析（`gis_analysis/`）**：
   - 按当前实际可用图层自适应计算（有 OSM 时计算 50 m / 100 m / 500 m 承灾体缓冲区；仅当有 DEM 时计算坡度/坡向 `downslope_aspect_deg`/高差与下坡影响；仅当有 InSAR 时计算相对偏移统计），生成可追溯的**原子事实 JSON**，自动派生 **T3 条件指代提示**与 **T4 客观空间问答**。
3. **模块 3 · MLLM API 起草、人工核验与多子集 Benchmark 导出（`drafting/`、`ui/`、`exporter/`）**：
   - 调用外部 MLLM API（如 Gemini 4，JSONL 缓存）生成 T5 五段式研判草案；本地 Web 核验界面支持人工修正掩码/文字并显式打标**强混淆负例**与**两类分层拒答（`quality_occlusion` 质量遮挡 vs. `modality_overreach` 缺模态越界）**，记录 `human_reviewed` 与审阅日志；
   - **Benchmark 导出器**：支持为同一样本一键导出不同模态子集（仅 `RGB` / `RGB+DEM` / `RGB+InSAR+DEM`）的**同地点模态递进评测视图**，并自动为缺模态视图生成**“缺模态越界拒答”标准测试题**（如纯 RGB 视图下追问 InSAR 形变速率或精确坡度）。
4. **模块 4 · 模态感知 RAG 知识库工坊与五重防泄漏导出（`rag_studio/`）**：
   - 可视化编辑 `rules.json`（强校验 `source_pdf` 与禁 `mm/yr`）与 `cases.json`（正例、易混淆负例、两类拒答原型），**强制为每条规则卡片与案例原型打标并校验 `required_modalities` 路由字段**（如 `["RGB"]` / `["RGB","DEM"]` / `["RGB","InSAR","DEM"]`）；内置五重防泄漏审计导出 `leakage_audit.json`。

## 四、首发锚点事件与人工暂停点
- **首发样板事件**：以 **2026 年中尼边境“8·26”特大泥石流灾害**（西藏吉隆口岸—尼泊尔拉苏瓦县：高位冰岩崩源区、22 km 廊道、G216 国道与口岸受灾、临时堰塞湖）为首个工作区模板，并支持一键新增国内外 7 个扩展事件。
- **人工暂停点**：软件架构、合成数据端到端单测与本地 Web UI 验收通过后，若本地尚未放入中尼边境真实影像/OSM 矢量或未配 API 密钥，**主动暂停**并输出「建议人工放入原始数据与启动核验」清单。

## 五、验收标准与交接
- 纯 CPU 自动化测试全绿：验证① 仅 RGB（无 DEM/InSAR）与全多源+OSM 两种输入端到端闭环；② 同一样本成功导出 `RGB`/`RGB+DEM`/`RGB+InSAR+DEM` 递进视图及缺模态越界拒答题；③ RAG 规则/案例强校验 `required_modalities` 且 `leaks_found == 0`；④ AST 断言零导入 `src/xiaomi_lens/` 核心模块；⑤ 本地 Web 界面可打开并保存人工核验。
- 同步在 `docs/` 新增简明使用文档并跑通 `python3 .learning-work/check_static.py`；写入 `outputs/handoff/window_s_report.json` 并仅更新 `outputs/handoff/status.json` 中 `window_s` 键。
