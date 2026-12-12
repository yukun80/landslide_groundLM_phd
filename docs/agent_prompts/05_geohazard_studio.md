# 子窗口 S · GeoHazard Studio 独立标注与知识库软件

[返回协作蓝图](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md) · [软件首页](../../apps/geohazard_studio/README.md)

## 本轮 V2 同步记录 · 2026-12-12

启动前依次核对根目录 AGENTS.md、共享上下文 01～05、软件文档与现有源码。应用对应软著 1，独立于主工程。只通过标准文件与可配置服务交换数据。

1. 原始影像和标注只读。工作区保存实例、版本、可逆替换与审核记录。编辑后重新核对统计、编号图、文字及关联案例。
2. 浅色冷灰蓝工作台按风险排序。样本库分页，支持原始对比、点框、手绘、类别修改、撤销重做及恢复。
3. 多目录任务按入库、质检及候选、物理统计、文字生成分阶段运行。地图分析可选，无坐标直接跳过。缺少观测时按实际证据拒答。分割只采用 mIoU 和 F1。
4. 先导出自动银标 v1，人工逐例复核后才可转入 v2。旧版标注、重复、跨划分重叠和缺少来源证明均需拦截。来源级声明不能代替逐片地理核查。
5. 本轮白名单限 apps/geohazard_studio/，另可同步本页、共享上下文 05 和 outputs/handoff/status.json 的 window_s。禁止改动训练、基线、评测、原始数据和权重。
6. 验收只用三来源固定 24 例，外部模型调用全部模拟，万级检查只用模拟元数据。禁止据此认定正式科研金标或独立黄金集完成。

[操作说明](../../apps/geohazard_studio/docs/guide.md) · [批处理配方](../../apps/geohazard_studio/docs/batch-pipeline.md) · [本地模型](../../apps/geohazard_studio/docs/local-models.md) · [V2 验收](../../apps/geohazard_studio/docs/acceptance-report-v2.md)

## 当前本机只读位置

- GDCLD 使用 /home/yukun80/codes/datasets/GDCLD
- multimodal-landslide-dataset 使用 /home/yukun80/codes/datasets/mm-dataset
- GVLM_1.1 使用 /home/yukun80/codes/landslide_groundLM_phd/datasets/GVLM_1.1_8bit
- SAM-2 使用 /home/yukun80/codes/landslide_groundLM_phd/checkpoints/sam2/sam2.1_hiera_base_plus.pt

## 第一版任务书存档

以下内容仅供追溯。当前修改范围、样本配额和可选地图策略以上述 V2 说明为准。

[一至五 · 背景与结构](../../apps/geohazard_studio/docs/v1-task-1.md) · [五 · 任务与工作流](../../apps/geohazard_studio/docs/v1-task-2.md) · [七至十一 · 验收要求](../../apps/geohazard_studio/docs/v1-task-3.md)

<details>
<summary>展开第一版第六节及第十二节至末尾的历史原文</summary>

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

</details>
