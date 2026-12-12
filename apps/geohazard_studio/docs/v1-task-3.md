# V1 历史任务书 · 实施与验收要求

[返回软件首页](../README.md) · [上一节](v1-task-2.md)

> 以下为第一版的原始要求。现行流程和验收范围见[批量生产与版本核验](batch-pipeline.md)。

## 七、分阶段开发与验证步骤（Step 1～Step 4）

### Step 1：数据契约、多格式适配器与有符号科学栅格引擎

* **目的**：打通异构数据统一入库，证明负值 DEM/InSAR 栅格在三层解耦下无物理失真。
* **输入数据**：`GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1` 各抽取的 3～6 例样本（若本地路径尚未配置，先用等价合成有符号 GeoTIFF 跑通单测并提示人工确认真实路径）。
* **开发与验证内容**：
1. 初始化 `apps/geohazard_studio/` 独立项目骨架、Pydantic Schemas 与 SQLite 持久化层；
2. 实现 `GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1` 及通用 GeoTIFF+GeoJSON / COCO / LabelMe 格式适配器；
3. 实现 `raster_engine.py`：NoData 剔除、InSAR 零点对齐发散渲染（多档固定量程 + $\pm P_{98}$ + Colorbar 生成）、DEM 山体阴影/坡度/局部相对高差实时派生，以及双轨定量统计摘要提取。


* **核心输出**：后端核心库 + 自动化单测 `tests/test_adapters_and_raster.py`。
* **核心指标**：3 类适配器入库成功率 100%；负高程/负形变速率样本的物理统计与 `numpy` 真值误差 `< 1e-5`；NoData 像素参与统计数为 0。
* **在证据链中的作用**：证据 1——验证多格式兼容与有符号物理保真底座成立。

### Step 2：FastAPI 后端、在线 SAM-2 交互分割与默认一键 OSM/GIS 引擎

* **目的**：验证浏览器端在线交互修补掩码的流畅性与承灾体空间关系的自动化客观提取能力。
* **输入数据**：Step 1 入库的靶标样本 + 本地 SAM-2 权重（如缺失则启用可测试 Mock 引擎并暂停提示人工配置路径）。
* **开发与验证内容**：
1. 实现 `sam2_service.py`：支持单样本图像特征预编码 LRU 缓存，暴露 `/api/sam2/encode` 与 `/api/sam2/predict`（正/负点击点 + 框提示 → 返回多边形与二值掩码），支持 CUDA/CPU 自动适配与无权重优雅提示；
2. 实现 `osm_gis_engine.py`：**默认一键按样本 WGS84 边界框查询 OSM Overpass API**（内置多镜像轮询、限流退避、本地 GeoJSON 磁盘缓存，并支持本地矢量文件上传覆盖），基于 `geopandas/shapely` 自动计算滑坡与道路（50m/100m）、建筑、水系的相交与距离统计，输出结构化 `atomic_facts`；无 CRS 样本优雅降级返回 `geo_context_unavailable`；
3. 暴露完整的 FastAPI REST 接口并附带 OpenAPI 文档。


* **核心输出**：完整 FastAPI 后端服务 + `tests/test_sam2_and_osm_gis.py`。
* **核心指标**：SAM-2 预编码缓存命中后单次交互预测延迟；OSM 一键抓取缓存命中率与 GIS 缓冲区计算准确性；无 CRS 样本降级零报错率 100%。
* **在证据链中的作用**：证据 2——验证半自动化掩码精修与客观承灾体真值引擎可靠落地。

### Step 3：SoM 约束多协议 VLM API、双模态 RAG 工坊与 Benchmark 导出器

* **目的**：验证 AI 辅助文本/报告补全的防幻觉约束、双模态 RAG 维护与防泄漏导出闭环。
* **输入数据**：Step 1～2 产出 + 现有规则模板（参考格式但不 import 主仓库代码）。
* **开发与验证内容**：
1. 实现 `som_renderer.py`：自动绘制掩码轮廓、实例编号、空间网格及物理量 Colorbar 生成 SoM 提示图；
2. 实现 `llm_providers.py`：统一封装 **Gemini API（Gemini 4）**、**OpenAI 兼容协议（Qwen-VL/DeepSeek/vLLM）**、**本地 `Xiaomi-Lens-0` HTTP 端点**；设计 T1～T5 提示词模板与后置校验器（针对纯光学样本自动检测是否违规编造形变速率/精确坡度）；
3. 实现 `rag_workshop.py`：支持 `rules.json`（强制维护 `required_modalities`）可视化增删改查、审核中一键将难例/混淆负例加入 `cases.json`，并内置基于地理距离（Haversine/BBox 重叠）与样本 ID 的自动防泄漏拦截；
4. 实现 `benchmark_exporter.py`：一键导出 T1～T6 标准 JSONL Benchmark（含双轨路径、`valid_mask` 规范、原子事实、Audit Trail 及多源样本的同地点模态递进视图）。


* **核心输出**：AI 标注引擎、RAG 工坊后端、导出器 + `tests/test_som_llm_rag_export.py`。
* **核心指标**：缺模态越界拦截率、空间泄漏拦截率 100%、导出 Benchmark JSONL Schema 校验通过率 100%。
* **在证据链中的作用**：证据 3——验证知识库防泄漏维护与抗幻觉标注管线闭环。

### Step 4：React/Vite 现代前端工作台开发与 10～20 例靶标全链路验收

* **目的**：完成专业易用的人机协同 Web 界面，在真实异构样本上完成端到端闭环验收与软著级交付。
* **输入数据**：3 类真实数据集靶标样本（`GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1` 共 10～20 例）。
* **开发与验证内容**：
1. 基于 **React + Vite + TypeScript** 构建 4 大功能视图：
* **数据集管理与多维筛选视图**（导入向导、按来源/模态/状态/面积筛选网格）；
* **多源联动与 SAM-2 标注核验工作台**（同步缩放平移、RGB/灾前灾后/InSAR 发散伪彩/DEM Hillshade&Slope 切换与卷帘对比、SAM-2 点/框在线精修与撤销、审核状态机快捷键）；
* **GIS 承灾体与 AI 协同文本审核面板**（一键抓取 OSM 矢量并叠加预览、查看原子事实 JSON、一键调用 VLM API 生成 T1～T5 草案、人工对比编辑与修改留痕、一键入库 RAG 案例）；
* **RAG 知识库工坊与 Benchmark 导出中心**（`rules.json` / `cases.json` 管理、泄漏审计报告展示、一键打包导出）；


2. 执行前端生产构建检查（`npm run build` / TypeScript 类型检查）与自动化 E2E 冒烟验证；
3. 在 10～20 例靶标样本上跑通全链路并生成验收报告、边界问题诊断及渐进式文档更新。


* **核心输出**：可一键启动的前后端完整软件（`apps/geohazard_studio/scripts/start_studio.sh`）、端到端验收报告 `apps/geohazard_studio/docs/acceptance-report.md` 及配套文档。
* **在证据链中的作用**：证据 4——形成完整可用的独立系统，确认核心假设 H 是否成立及方法边界。

---

## 八、验收与实验公平性原则

* 所有自动化测试必须覆盖**真实数据分支与边界异常分支**（含负值栅格、全 NoData 局部块、无 CRS 纯光学图、OSM 超时/空结果、API 失败重试、空间重叠泄漏拦截）；
* 严禁通过写死假数据绕过前端构建检查、Schema 校验或空间泄漏检测；
* 如实记录所有已知限制与失败边界（例如某些 `GVLM_1.1` 切片若无内嵌地理参考时的处理方式）。

---

## 九、计算成本与 Token 成本原则

1. **严格小规模先行**：所有 VLM API 调用与 OSM 抓取先用 2～3 例做 Smoke Test，验收总规模严格控制在 **10～20 例靶标样本**，严禁对上万条公开数据全量刷 API；
2. **全链路落盘缓存**：OSM 抓取结果（按 bbox 哈希存 GeoJSON）、SAM-2 图像嵌入、VLM API 原始响应、科学栅格渲染预览图均必须本地缓存，严禁重复调用外部接口；
3. **禁止大范围无意义读盘**：不要遍历整个本地数万张原始图像文件夹，仅读取适配器配置的小批量样本清单。

---

## 十、遇到高成本任务时的处理方式

* **SAM-2 显存/权重瓶颈**：采用单图预编码 LRU 缓存（默认上限 1～2 张）避免爆显存；若运行机器无 GPU 或未找到本地 SAM-2 权重，先完成真实接口实现与轻量 Mock 单元测试，并暂停提示人工配置权重路径或切换至显卡机器测试；
* **OSM Overpass API 限流/网络波动**：内置多公共镜像切换 + 指数退避重试 + 本地 GeoJSON 缓存；若目标网络完全阻断外网 Overpass，自动记录日志并验证“本地矢量回退 + 预设地理样本缓存”分支，不得无限重试卡死进程。

---

## 十一、发现“人做简单、Antigravity或codex 费 Token”的任务时

如果执行过程中发现某一步（例如：确认本地 `GDCLD` / `multimodal-landslide-dataset` / `GVLM_1.1` 真实目录路径、填写 `.env` 中的 Gemini/OpenAI API Key、下载并放置 SAM-2 权重文件、或人工在浏览器里目视检查 3 例伪彩渲染效果）人工完成非常简单，但你自行排查会消耗大量 Token 或工具调用，请立即暂停该步并按以下格式提示我：

> **建议人工完成**
> * 任务：______
> * 原因：该步骤人工复杂度较低，但 Antigravity或codex 执行 Token / 文件扫描 / 工具调用成本较高。
> * 人工需要完成：______
> * 完成后提供给 Antigravity或codex：______
> * Antigravity或codex 随后继续：______
> 
> 

---
