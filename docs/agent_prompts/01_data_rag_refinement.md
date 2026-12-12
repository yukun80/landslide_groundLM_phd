# 子窗口 A 提示词：模态感知证据自校准双模态 RAG 与分层拒答（创新点二升级）

[返回协作总览](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md)

请作为本项目的**数据工程与模态感知双模态 RAG 专职工程师**，在已落地 V1 资产基础上推进创新点二升级，解决**跨模态越界幻觉**与**视觉—检索冲突幻觉**，确保输出可直接被子窗口 B 与 D 消费。

## 一、现状与前置输入（勿推翻已验收 V1 成果）
- **V1 已落盘**：`datasets/formal_benchmark_v2/`（200 校准例 + 300 负/拒答 SFT 补充 + 28 条规则 `rag/rules.json` + 57 条案例 `rag/cases.json`，五重防泄漏 `leaks=0`），`src/xiaomi_lens/rag/` 零 `torch` 耦合与基础 `abstention_gating` 已通过 9 项单测；历史冗余目录已清理。
- **V2 核心痛点**：① 真实应急输入常态为纯光学 RGB，若知识库未按当前输入模态过滤，极易诱发**跨模态越界幻觉**（纯 RGB 编造形变速率/精确坡度）；② 固定塞入规则与案例会引发**视觉—检索冲突幻觉**。
- **数据源与上游契约**：本地 `datasets/landslide_lens_full_positive_v1/`、外部只读 `/home/yukun80/codes/datasets/`（V2 严格隔离 `Landslide4Sense` 与 `GVLM_1.1_8bit`），并兼容接收子窗口 S（`apps/geohazard_studio/`）产出的 2026 中尼边境黄金集与带 `required_modalities` 标签的双库。

## 二、核心目标与红线（严禁篡改）
- **任意模态优雅降级红线**：检索与物理摘要模块严禁假设 `InSAR`/`DEM` 必然存在；仅输入 `RGB` 与文本提示词时须零报错跑通，自动过滤依赖缺失模态的知识条目，并在用户追问不可观测物理量时触发缺模态越界拒答。
- **T1～T6 评测红线**：重点保障 T1（`Accuracy/F1` 与**两类分层 `Abstention F1`**）、T4（`QA Accuracy / Atomic Fact P/R`）与 T5（物理一致性）；分割严格仅用 `mIoU/F1/cIoU`，**严禁引入任何边缘检测指标**。
- **零耦合与隔离红线**：`src/xiaomi_lens/rag/` 严禁导入 `torch`/`transformers`/`peft`/模型张量；严禁改动 `apps/geohazard_studio/`、`src/xiaomi_lens/model/`、`src/xiaomi_lens/large_scale/`、`Xiaomi-Lens-0-raw/`；严禁编造 `mm/yr` 或直接解析 12 份大 PDF；代码遵守 `$sglang-coding-style`。

## 三、专属文件修改白名单
- **允许新建/修改**：`src/xiaomi_lens/rag/`、`tools/sample_formal_benchmark.py`、`tools/calibrate_benchmark_gemini4.py`、`tools/build_case_store.py`、`tools/check_spatial_leakage.py`、`tools/check_rag_framework.py`、`datasets/formal_benchmark_v2/`、`outputs/handoff/window_a_report.json`、`outputs/handoff/status.json` 中 `window_a` 键。

## 四、V2 增量执行步骤与契约
1. **升级模态感知知识路由（`rule_store.py`、`case_store.py`、`retriever.py`）**：
   - 为 `rules.json` 与 `cases.json` 统一增加必填路由字段 `required_modalities`（如 `["RGB"]`、`["RGB", "IR"]`、`["RGB", "DEM"]`、`["RGB", "InSAR", "DEM"]`）；
   - `BimodalRetriever.retrieve()` 接收当前实际输入模态集合 `available_modalities`（默认 `["RGB"]`），严格仅从满足 `required_modalities ⊆ available_modalities` 的子池检索，阻断跨模态越界注入。
2. **实现两类分层拒答与冲突触发自适应检索（`retriever.py`）**：
   - 显式区分并输出两类拒答状态（`abstention_type`）：① `quality_occlusion`（云雾遮挡/严重失相干导致无法判断）；② `modality_overreach`（提示词追问 InSAR 活动性/形变或 DEM 精确坡度但对应模态缺失，直接路由缺模态拒答规范）；
   - 保留并升级不确定性/多源信号冲突触发门控（`adaptive_trigger`）：仅在低置信度或视觉与物理信号冲突时动态检索难分正/负/拒答案例原型，高置信常规样本仅注入精简规则。
3. **导出证据偏好对齐数据与分层拒答补充集（仅限训练集侧）**：
   - 构造 `dpo_pairs.jsonl`（建议 300～800 对）与两类分层拒答 SFT 样本：`chosen` 为遵循当前影像可用物理证据作答或正确执行两类拒答的回答；`rejected` 为跨模态越界编造（如纯 RGB 编造坡度/形变）或盲从冲突检索案例的回答，供子窗口 B 执行轻量 LoRA-DPO。
4. **扩展五重防泄漏审计与人工暂停点**：
   - 升级 `tools/check_spatial_leakage.py` 兼容 `dpo_pairs.jsonl` 与子窗口 S 产出的 2026 中尼边境黄金测试集（含多模态子集视图）；完成后输出人工抽检清单并暂停。

## 五、验收标准与交接
- `./scripts/domain.sh tools/check_rag_framework.py` 全绿（新增纯 RGB 零报错、`required_modalities` 路由过滤、两类分层拒答与冲突自适应触发及零 `torch` 耦合单测）。
- `./scripts/domain.sh tools/check_spatial_leakage.py` 输出 `leaks_found == 0`；`calibrate_benchmark_gemini4.py --validate` 输出 `errors == 0`。
- 更新 `outputs/handoff/window_a_report.json` 与 `outputs/handoff/status.json` 中 `window_a` 键（`awaiting_human` / `verified`）。
