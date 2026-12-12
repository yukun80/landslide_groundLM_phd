# V1 历史任务书 · 背景与结构

[返回软件首页](../README.md) · [下一节](v1-task-2.md)

> 以下为第一版的原始要求。现行流程和验收范围见[批量生产与版本核验](batch-pipeline.md)。

# Antigravity或codex 专职子窗口 S 任务：独立开发人机协同遥感地灾标注与 Benchmark 构建系统（`apps/geohazard_studio/`）

> **启动必读**：开始设计或写代码前，请先阅读仓库根目录的 `AGENTS.md` 与 `docs/project-context/README.md`（及其链接的 `01`～`05` 号上下文文档），确保与全项目“任意模态自适应 + T1～T6 评测 + 软著代码隔离”共识完全一致。

---

## 一、项目背景与当前问题
本项目旨在构建面向任意模态遥感输入（常态为纯光学 RGB，条件允许时动态接入 InSAR、DEM、红外假彩色、双时相光学等异构传感器产品）的滑坡多任务统一解译框架。目前本地已收集 `GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1`、`Landslide4Sense`、`Haiti-MM-Landslide`、`LMHLD`、`LandslideBench_agent` 等多种异构公开分割数据集，后续还将持续接入自建独立灾害区域测试集（如 2026 中尼边境“8·26”特大泥石流及国内外典型灾害事件）。

当前存在三大现实痛点制约数据生产与模型迭代：
1. **多源异构格式与质量参差**：不同数据集掩码格式、分辨率、波段组织各异，需先做筛选与掩码精修，再补全 T1～T5 文本/问答/报告标注；
2. **有符号科学栅格处理失真**：人类专家在 GIS 中处理 DEM（盆地可能存在负高程）与 InSAR 形变速率（沉降为负值）时，需剔除 NoData 并进行零点锚定的伪彩赋色或地形派生；若简单拉伸转 PNG，会导致物理尺度漂移、NoData 混同零形变、甚至永久丢失浮点物理真值；
3. **文本标注成本高且易产生幻觉**：纯人工编写形态描述、周边道路/建筑/水系承灾体关系问答及规范研判报告成本极高；而直接把原图喂给通用 VLM API 又极易产生空间指代错误和“纯光学输入却编造形变/坡度”的跨模态越界幻觉。

同时，本子系统需独立支撑**软件著作权 1（《多源遥感地灾多任务智能标注与地学知识库构建系统 V1.0》）**申报，因此必须在 `apps/geohazard_studio/` 下作为一款**完全自包含、界面现代、文档清晰的独立软件**进行开发。

---

## 二、本阶段研发与科研目的
本次任务最终希望达成并验证：
**构建一套完全自包含、人机协同半自动化的 `FastAPI + React/Vite` 遥感地灾标注与知识库生产软件，验证“科学栅格三层解耦 + 在线 SAM-2 掩码精修 + 默认一键 OSM 承灾体矢量抓取与 GIS 空间分析 + SoM 约束多协议 VLM API 补全 + 防泄漏双模态 RAG 工坊”的端到端工作流，是否能够稳定将多格式原始遥感分割数据集转化为物理保真、证据可溯源、适配 T1～T6 训练与评测的标准化 Benchmark。**

请牢记：最终目标不是堆砌零散页面，而是交付一个**真能跑通、科研口径严密、源码干净可报软著**的闭环生产工具，并形成客观的端到端验收报告。

---

## 三、核心工程与方法问题
本次任务主要回答：**在代码完全独立解耦与任意模态输入（纯光学保底、多源有符号栅格保真）约束下，如何设计并实现从“异构原始分割数据集”到“高质量多任务多模态 Benchmark 与防泄漏双模态 RAG 知识库”的最优人机协同流水线？**

---

## 四、核心假设
**H（核心假设）**：通过“有符号科学栅格三层解耦（Raw/View/Tensor）+ 图像特征缓存式在线 SAM-2 交互精修 + 默认一键 OSM 承灾体空间叠加 + Set-of-Mark（SoM）视觉提示约束 MLLM API”，系统能够在 100% 独立代码边界内无损接入异构遥感灾害数据集，显著降低人工掩码精修与文本核验工作量，同时保证物理统计真值零失真、纯光学样本触发正确的缺模态拒答约束、且 RAG 案例入库零空间泄漏。

如果 H 成立，预计将在验收中观察到：
1. `GDCLD`（纯光学）、`multimodal-landslide-dataset`（含负值 DEM/InSAR）、`GVLM_1.1`（高分双时相/地理参考光学）3 类代表性数据集可一键导入统一工作台并流畅切换；
2. 负值 InSAR 渲染严格零点对称且屏蔽 NoData，DEM 支持山体阴影/坡度/局部高差一键切换，导出 Benchmark 严格保留原始 `Float32` 轨与定量统计摘要；
3. 在线 SAM-2 预编码缓存生效，点/框交互修补响应流畅；带地理坐标样本一键抓取 OSM 道路/建筑/水系并稳定输出缓冲区原子事实（含磁盘缓存与失败回退）；
4. SoM 叠图 + 原子事实约束下的 VLM API 初稿与人类核验流无缝衔接，导出 JSONL 与 `rules.json` / `cases.json` 通过严格 Schema 与空间防泄漏校验。

注意：上述仅为预期表现。若遇到真实数据缺 CRS、OSM 限流、无 GPU 环境等边界问题，必须如实记录分析并设计优雅降级，严禁隐瞒或伪造测试通过。

---

## 五、开源借鉴、支持任务与完整工作流架构设计

### 1. 明确借鉴的开源项目思想（借鉴设计范式，源码 100% 自主原创）
- **`Data-Juicer`**：借鉴其“统一内部 Schema + 插件式格式适配器”思想，解耦千差万别的外部灾害数据集格式与内部质检/标注流程；
- **`FiftyOne`**：借鉴其多维元数据过滤视图（按来源、模态组合、掩码面积比、审核状态、质量标记筛选）快速定位劣质样本；
- **`X-AnyLabeling`**：借鉴其审核状态机（`Pending / Approved / Edit / Rejected / Abstain`）、难例标记及多模态提示联动体验；
- **`Geo-SAM` / `SamGeo`**：借鉴其“单样本图像特征预编码缓存 + 毫秒级点/框提示解码”模式，实现浏览器端 SAM-2 在线交互式掩码精修；
- **`DisasterM3`**：借鉴其基于 GIS 空间距离/缓冲区叠加（如滑坡距道路 `<50m / <100m`、缓冲带内受威胁建筑数、临近/阻断水系）自动化构造客观关系推理与条件指代分割真值；
- **`GeoPixel` (ICML 2025) & `LLMSeg`**：借鉴 **Set-of-Mark (SoM)** 视觉提示（在送入 VLM API 前将掩码轮廓、实例编号、网格位置与物理色标绘于提示图上）与掩码叠回自检思路，大幅压低空间指代幻觉；
- **`Label Studio`**：借鉴其可插拔 ML Backend 协议及“AI 预标注草案 vs. 人工逐项审核修改 + Audit Trail 溯源记录”双栏交互。

### 2. 技术栈与目录结构（锁死选型）
- **后端**：Python **FastAPI** + Pydantic v2 + SQLite（轻量级元数据与审核状态库，单文件零运维） + `rasterio` / `geopandas` / `shapely` / `pyproj` / `numpy` / `Pillow`；
- **前端**：**React + Vite + TypeScript**（现代前后端分离，模块化组件，支持高分多源同步缩放/平移、卷帘对比、透明度叠加、SAM-2 点/框交互与多边形微调画布、结构化审核表单与 RAG 知识库工坊）；
- **独立目录布局（完全自包含）**：
  ```text
  apps/geohazard_studio/
  ├── README.md                    # 独立启动、使用与软著功能说明
  ├── pyproject.toml / requirements.txt
  ├── .env.example                 # API Keys、SAM-2 权重路径、OSM 镜像配置模板
  ├── backend/
  │   ├── main.py                  # FastAPI 入口与路由注册
  │   ├── api/                     # datasets, samples, raster_view, sam2, gis_osm, llm_api, rag, export
  │   ├── core/
  │   │   ├── adapters/            # GDCLD, multimodal-landslide, GVLM_1.1, GeoTIFF+GeoJSON, COCO, LabelMe
  │   │   ├── raster_engine.py     # 有符号科学栅格三层解耦（Raw/View/Tensor 元数据与物理统计）
  │   │   ├── sam2_service.py      # 特征预编码缓存 + 在线点/框交互分割（含优雅降级）
  │   │   ├── osm_gis_engine.py    # 默认一键 OSM Overpass 抓取（带缓存）+ 承灾体缓冲区空间叠加
  │   │   ├── som_renderer.py      # Set-of-Mark 叠图与色标渲染引擎
  │   │   ├── llm_providers.py     # Gemini 4 / OpenAI 兼容 / 本地 Xiaomi-Lens-0 统一抽象层
  │   │   ├── rag_workshop.py      # rules.json / cases.json 维护 + 地理空间与 ID 防泄漏校验
  │   │   └── benchmark_exporter.py# T1～T6 及同地点模态递进视图 JSONL 打包导出
  │   ├── db/                      # SQLite ORM / Schema & Audit Trail
  │   └── schemas/                 # Pydantic 数据契约（SampleRecord, AtomicFacts, BenchmarkExport 等）
  ├── frontend/                    # React + Vite + TypeScript 独立前端工程
  ├── tests/                       # 后端单测与端到端冒烟验收脚本
  └── docs/                        # 面向本系统的操作手册与架构图（遵循渐进式披露）
   ```
