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

### 3. 必须支持的下游任务与标注产出（对齐全项目 T1～T6）

软件必须支撑以下全部任务的数据准备、筛选、文本补全与 Benchmark 导出：

* **T1（存在性判别与抗混淆分层拒答）**：正样本、强混淆负样本（采石场/梯田/裸岩/道路切坡），以及两类显式拒答标签——`质量/遮挡型拒答`（云雾/阴影/失相干）与 `缺模态越界型拒答`（仅输入光学时拒答形变速率/精确坡度）；
* **T2（分场景多源精细分割）**：支持常规滑坡与隐蔽/活动滑坡分组标签，掩码支持 SAM-2 点/框在线精修与多边形微调，**严守评测红线：仅面向 `mIoU / F1` 掩码质量，不引入边缘检测类标注或指标**；
* **T3（风险导向的条件指代分割）**：结合 OSM 承灾体距离（如 `<50m / <100m` 道路/建筑）与物理属性自动构造条件指代提示（如“分割距道路 100m 内且存在显著形变的滑坡体”）；
* **T4（物理与环境关系原子问答）**：基于 GIS 确定性计算出的坡度/高差/形变/承灾体威胁 JSON，生成客观可核验的原子事实问答对；
* **T5（证据溯源规范研判报告）**：按国标格式生成“形态特征 + 物理证据 + 周边环境威胁 + 调查建议（附规范条款与证据位置）”，支持人工逐项核验与修改留痕；
* **T6（大景及任意模态递进评测准备）**：导出时自动支持同一多源样本生成多模态子集视图（`RGB` / `RGB+DEM` / `RGB+InSAR+DEM`）以支撑“同地点模态递进消融”，并兼容未来 2026 中尼边境等大景 GeoTIFF 切片入库。

### 4. 核心技术机制：有符号科学栅格三层解耦（Raw / View / Tensor）

针对 DEM（可能含负高程）与 InSAR（沉降为负形变速率）单波段浮点栅格，强制执行三层解耦：

1. **Raw 存储轨（双轨分级）**：
* `physical_float32` 轨：原样保留有符号 `Float32 GeoTIFF` 路径、显式记录 `nodata`（剔除 `-9999` / `-32768` / `NaN`）与物理单位（`m` / `mm/yr`）；
* `rendered_8bit` 轨：兼容仅有现成伪彩图的历史公开集，强制标记 `is_quantitative: false`，禁止将其 0～255 像素值误作真实物理量参与定量统计。


2. **View 渲染轨（前端专家交互 + VLM 参考图）**：
* **InSAR 形变速率**：剔除 NoData 与低相干像元（渲染为透明/中性灰）；**强制使用零点对齐白色的发散色带**（如 `RdBu_r` / `coolwarm`），支持固定物理量程档位（$\pm 30 / \pm 50 / \pm 100\text{ mm/yr}$）与对称稳健截断（$\pm P_{98}(|v|)$），发给 VLM API 时自动附带 Colorbar 图例；
* **DEM 高程**：剔除 NoData 后提供 GIS 多视图一键切换——**多方位山体阴影（Hillshade）叠加局部高程伪彩**、**坡度图（Slope, $0^\circ\text{--}90^\circ$）**、**局部相对高差图**（消除盆地负高程与高原海拔偏置）；
* **双时相光学（如 `GVLM_1.1`）**：支持灾前/灾后（Before/After）卷帘对比与透明度叠加视图。


3. **Tensor 导出规范轨**：
* 导出 Benchmark 时完整保存原始 `Float32` 路径、物理统计摘要、渲染参数元数据及 `valid_mask`（有效观测掩膜）规范，确保下游训练器可在内存中执行零点保真对称压缩（如 $\operatorname{arcsinh}$ 归一化）与平移不变地形派生（局部相对高差 + 坡度 + 坡向正余弦）。



### 5. 从原始数据集到模型 Benchmark 的端到端 5 步工作流

1. **多格式接入（Ingest）**：选择本地数据集目录与适配器（`GDCLD` / `multimodal-landslide` / `GVLM_1.1` / 通用 GeoTIFF+GeoJSON / COCO / LabelMe），扫描并生成统一 `SampleRecord`（自动识别模态组合、是否有地理坐标 CRS、是否含负值定量栅格）；
2. **多源浏览、筛选与 SAM-2 掩码精修（Screen & Refine）**：按条件筛选视图 → 在同步画布中对比 RGB / 灾前灾后 / InSAR 发散伪彩 / DEM 山体阴影与坡度 → 使用状态机快速过滤劣质掩码，对边界不准或漏标的样本调用**在线 SAM-2 点/框交互分割**与多边形微调保存修订版掩码；
3. **默认一键 OSM 承灾体抓取与 GIS 空间分析（GIS Exposure）**：对具备地理坐标（CRS）的样本，系统默认一键调用 OSM Overpass API 按 WGS84 边界框自动抓取道路（`highway`）、建筑（`building`）、水系（`waterway` / `natural=water`）并本地持久化缓存（同时支持本地 GeoJSON/Shapefile 导入覆盖；若样本无 CRS 则优雅标记 `geo_context_unavailable` 不报错），结合掩码与定量 DEM/InSAR 自动算出 100% 客观的 `atomic_facts` JSON；
4. **SoM 视觉提示 + 多协议 MLLM API 文本补全与人工核验（AI-Assisted Annotate & Audit）**：后台自动渲染 SoM 提示图（掩码轮廓 + 实例编号 + 网格 + 物理色标），将 SoM 图 + `atomic_facts` + 模态约束 Prompt 发送至可配置 API（**Gemini 4** / **OpenAI 兼容协议** / **本地 `Xiaomi-Lens-0` HTTP 接口**），自动生成 T1～T5 草案并执行“缺模态越界校验”；人工在右侧表单核对证据、就地编辑或一键通过，系统记录完整 `Audit Trail`；
5. **RAG 工坊沉淀与 Benchmark 一键导出（RAG & Export）**：对高质量难例/混淆负例一键收入 `cases.json`（触发自动空间距离与样本 ID 防泄漏校验）；在可视化界面维护 `rules.json`（强制维护 `required_modalities` 字段）；最终一键导出带清单、统计报告、质量审计日志的标准训练/评测 JSONL Benchmark 包。

---

## 六、固定原则与任务边界

### 固定原则（严禁违背）：

1. **100% 代码自包含红线（服务软著 1）**：`apps/geohazard_studio/` 内部**严禁出现任何 `from src.xiaomi_lens...` 或 `import xiaomi_lens...**`；与主项目模型训练/评测管线仅通过标准化磁盘文件（JSONL / GeoTIFF / PNG / `rules.json` / `cases.json`）或松耦合 HTTP 接口通信；
2. **基线零破坏红线**：严禁修改 `src/xiaomi_lens/`、`eval/`、`configs/`、`train.py`、`infer_rag.py` 等主仓库代码，确保 `Xiaomi-Lens-0` 微调基线与现有 RAG/模型代码 100% 不受影响；
3. **任意模态优雅降级红线**：仅输入纯光学 RGB 且无地理坐标（如 `GDCLD`）时，软件全链路（浏览、SAM-2、SoM、API 生成、导出）必须无报错运行，且自动注入“缺模态越界拒答”规则；
4. **评测口径红线**：掩码质检与导出字段严格对齐 `mIoU / F1`、原子事实 `Precision/Recall` 与 `Abstention F1`，**严禁引入边缘检测指标**；
5. **文档同步红线**：开发完成后必须按渐进式披露原则同步更新 `apps/geohazard_studio/README.md`、`apps/geohazard_studio/docs/`，并在根目录 `README.md` / `docs/README.md` / `docs/project-context/05-ip-and-studio-plan.md` 中补充入口链接。

### 文件修改白名单：

* **允许创建/修改**：`apps/geohazard_studio/**`（全目录自由构建），以及仅用于登记入口和状态同步的 `README.md`、`docs/README.md`、`docs/project-context/05-ip-and-studio-plan.md`、`outputs/handoff/status.json`；
* **严禁触碰**：`src/`、`tools/`、`configs/`、`eval/`、`Xiaomi-Lens-0-raw/` 及任何原始本地数据集文件（所有读写操作对原始数据目录**严格只读**，衍生缓存与导出统一写入 `apps/geohazard_studio/workspace/`）。

### 本阶段暂时不做（防止范围蔓延）：

* 暂不开发多用户 RBAC 权限系统或云端分布式集群调度（聚焦单机/实验室服务器本地 Web 工作台）；
* 暂不直接执行全量 18,987 样本的批量 VLM API 刷标（本阶段严格在 10～20 例靶标样本上跑通并验收完整功能）。

---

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

## 十二、Antigravity或codex 自主权限

* **放开 How**：你可以自主设计数据库表结构、REST API 路由、React 组件层级、画布渲染库选型（如 HTML5 Canvas / Konva / Leaflet / OpenLayers 中最适合同步多源与 SAM-2 交互的方案）、UI 视觉风格与缓存优化细节；
* **锁住 Why / What / H 与红线**：不得擅自改为桌面端或取消 React/Vite；不得取消 V1 在线 SAM-2 或默认一键 OSM 抓取；不得破坏 `apps/geohazard_studio/` 的 100% 独立自包含边界（严禁 `import src.xiaomi_lens`）；不得修改主仓库核心代码或引入边缘检测指标。

---

## 十三、最终交付物要求

不得仅回复“代码开发完成”。最终必须交付：

1. 完整可一键启动的独立软件 `apps/geohazard_studio/`（含后端、React/Vite 前端、一键启动脚本、`.env.example` 与 `README.md`）；
2. 全套自动化测试与构建通过证明（后端 `pytest` 日志、前端 `npm run build` 日志、零主仓库耦合检查命令结果）；
3. 10～20 例靶标样本（覆盖 `GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1`）的端到端验收记录与导出的标准 Benchmark 样例包；
4. 同步更新的渐进式文档与 `outputs/handoff/status.json` 交接状态。

---

## 十四、最终验收报告必须回答

1. 核心工程与方法问题的答案是什么？
2. 核心假设 H 是否得到支持？（必须明确给出：**支持 H / 部分支持 H / 目前证据不足 / 不支持 H** 之一）
3. 最关键的验证证据是什么（含负值栅格保真、SAM-2 缓存延迟、OSM 一键抓取与原子事实准确性、缺模态越界与防泄漏拦截表现）？
4. 哪些表现与预期一致，哪些存在偏差或受限于外部环境（如无 CRS 样本、外网限流、GPU 条件）？
5. 是否存在明显失败或边界案例？它们说明了软件的哪些适用边界与 V2 演进方向？
6. 当前交付的代码结构与文档是否已满足直接整理软件著作权 1（30+30 页源码 + 操作说明书）以及支撑下一步导入 **2026 中尼边境“8·26”特大泥石流**数据的条件？


## 本地 `GDCLD`、`multimodal-landslide-dataset`、`GVLM_1.1` 三个数据集的实际磁盘路径

GDCLD=\home\yukun80\codes\datasets\GDCLD
multimodal-landslide-dataset=\home\yukun80\codes\datasets\mm-dataset
GVLM_1.1=\home\yukun80\codes\landslide_groundLM_phd\datasets\GVLM_1.1_8bit
SAM-2="\home\yukun80\codes\landslide_groundLM_phd\checkpoints\sam2\sam2.1_hiera_base_plus.pt"