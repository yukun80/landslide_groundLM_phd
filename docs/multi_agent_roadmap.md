# 任意模态自适应滑坡统一解译框架（五窗口协作蓝图）

[返回文档目录](README.md) · [项目共享上下文](project-context/README.md)

## 一、现状盘点与“任意模态自适应”升级定位
- **已落地资产（V1 闭环）**：`src/xiaomi_lens/rag/`（零 `torch` 耦合 + 拒答硬门控）、`BaseLandslideInterpreter`、`XiaomiLensInterpreter`、`PhysicalModalityAdapter`、`Qwen35SAM2Interpreter` + 24 GB 显存冒烟、`src/xiaomi_lens/large_scale/` 三方案对比、`datasets/formal_benchmark_v2/`（200 校准例 + 300 负/拒答 SFT + 28 规则 + 57 案例，0 泄漏）。历史 4 套冗余集已清理；本地已落盘 `checkpoints/Qwen3.5-4B`、`checkpoints/sam2/sam2.1_hiera_base_plus.pt`、`checkpoints/Xiaomi-Lens-0` 与 `outputs/full-merged-finetune-prefetch1/best.pt`。
- **第一阶段消融基线（历史对照）**：[research_report.md](../outputs/exp_pilot_rag/research_report.md) 与 [failure_diagnosis.md](../outputs/exp_pilot_rag/failure_diagnosis.md) 暴露早期纯正样本基线存在五段式合规极低（`0.0250`）、负样本误报（`1.00`）与视觉—检索冲突（`Full` 组 `Abstention F1` 跌回 `0.0000`）三大短板。
- **V2 任意模态自适应主线**（详见 [01-research-vision.md](project-context/01-research-vision.md) 与 [05-ip-and-studio-plan.md](project-context/05-ip-and-studio-plan.md)）：
  - **创新点一（感知与架构）**：光学锚定 + 模态令牌化即插即用融合（像素级可靠性门控 $g_m \in [0, 1]$，仅 RGB 零开销旁路）+ `Random Modality Dropout` + 两阶段渐进微调；
  - **创新点二（知识与推理）**：模态感知知识路由（`required_modalities`）+ 冲突/不确定性触发自适应检索 + **两类分层拒答（质量/遮挡型 vs. 缺模态越界型）** + 轻量证据偏好对齐（LoRA-DPO）；
  - **创新点三（尺度与应用）**：**光学主路保底 $S_{\text{opt}}$ + 辅助模态并集增益 $\mathcal{F}_{\text{union}}(S_{\text{opt}}, \{S_{\text{aux}}\})$** + 任务/尺度自适应动态视窗（承灾体默认各向同性外扩，**仅当输入 DEM 时叠加下坡偏置**）；
  - **独立标注软件（软著 1）**：`apps/geohazard_studio/` 首发生产 **2026 中尼边境“8·26”特大泥石流黄金测试集**（含多模态子集视图与 `required_modalities` 知识库）。

## 二、锁死的科学问题、假设 H 与全局红线
- **核心科学问题**：在输入遥感模态高度不确定（常态为纯光学 RGB，条件允许时动态接入 InSAR、DEM、红外等任意异构辅助产品）且任务由文字提示词动态指定的条件下，如何构建**“单模态稳健保底、多模态单调增益、跨尺度不丢语境、缺模态不瞎编”**的滑坡多任务统一解译框架？
- **核心假设 H**：在统一 **T1～T6** 与**同地点模态递进消融（`RGB` → `RGB+DEM` → `RGB+InSAR+DEM`）**尺子下，三大创新模块协同集成后，能够在纯光学稳健保底的基础上，随辅助模态接入实现分割 `mIoU/F1/cIoU`、分层拒答 `Abstention F1`、原子事实 `QA Accuracy / Fact P/R`、研判一致性及大景耗时/隐蔽召回率的显著且单调可归因提升。
- **全局红线（严禁篡改）**：
  1. **任意模态优雅降级红线**：任何新建模块（模型、RAG、大景、评测、Studio）均**不得假设 `InSAR`/`DEM` 必然存在**；仅输入 `RGB` 与文本提示时全链路须零报错跑通并触发正确的缺模态越界拒答。
  2. **T1～T6 评测红线**：T1（Acc/F1/分层 Abstention F1）、T2（分场景 `mIoU/F1`）、T3（`mIoU/cIoU`）、T4（`QA Accuracy` / `Atomic Fact P/R`）、T5（物理一致性 + 清单评审）、T6（纯光学/多源双场景总耗时/加速比、隐蔽滑坡召回率、整景 `mIoU/F1`）；**严禁引入任何边缘检测定量指标**。
  3. **基线保护与目录隔离**：严禁破坏 `Xiaomi-Lens-0` 管线；`apps/geohazard_studio/` 与 `src/xiaomi_lens/` 严禁循环依赖；`src/xiaomi_lens/rag/` 严禁导入 `torch` 或模型张量；须经 `BaseLandslideInterpreter` 热切换。
  4. **数据分层与真实性**：V2 主训严格隔离 `Landslide4Sense` 与 `GVLM_1.1_8bit`；`GVLM_1.1_8bit` 保持缺地形原貌；五重空间防泄漏；严禁编造 `mm/yr` 或隐藏失败案例；严禁直接解析 12 份大 PDF；代码遵守 `$sglang-coding-style`。

## 三、五窗口专属修改白名单（防 Git 冲突）

| 子窗口 | 允许新建/修改白名单 | 严格禁止触碰 |
|---|---|---|
| **S（独立标注与 RAG 软件）** | `apps/geohazard_studio/**`、自建黄金测试集目录（`datasets/golden_events/`）、`outputs/handoff/window_s_report.json` | `src/xiaomi_lens/`、`Xiaomi-Lens-0-raw/`、`configs/`、`train.py`、`infer.py` |
| **A（数据与模态感知 RAG）** | `src/xiaomi_lens/rag/`、`tools/sample_formal_benchmark.py`、`calibrate_benchmark_gemini4.py`、`build_case_store.py`、`check_spatial_leakage.py`、`check_rag_framework.py`、`datasets/formal_benchmark_v2/`、`outputs/handoff/window_a_report.json` | `apps/geohazard_studio/`、`src/xiaomi_lens/model/`、`src/xiaomi_lens/large_scale/`、`src/xiaomi_lens/domain_evaluation.py`、`Xiaomi-Lens-0-raw/` |
| **B（任意模态模型与 DPO）** | `src/xiaomi_lens/model/base_interpreter.py`、`xiaomi_lens_interpreter.py`、`physical_adapter.py`、`qwen35_sam2_interpreter.py`、`src/xiaomi_lens/train/qwen35_sam2_train.py`、`configs/qwen35_sam2_*.yaml`、`scripts/train_qwen35_sam2.sh`、`tools/check_model_interpreters.py`、`outputs/handoff/window_b_report.json` | `apps/geohazard_studio/`、`src/xiaomi_lens/rag/`、`src/xiaomi_lens/large_scale/`、`src/xiaomi_lens/model/modeling_xiaomi_lens.py`、`Xiaomi-Lens-0-raw/` |
| **C（大尺幅由粗到精管线）** | `src/xiaomi_lens/large_scale/**`、`configs/large_scale_eval.yaml`、`tools/run_large_scale_comparison.py`、`tools/check_large_scale_pipeline.py`、`outputs/handoff/window_c_report.json` | `apps/geohazard_studio/`、`src/xiaomi_lens/rag/`、`src/xiaomi_lens/model/`、`src/xiaomi_lens/local_demo/`（只读复用）、`Xiaomi-Lens-0-raw/` |
| **D（T1～T6 与递进评测）** | `infer_rag.py`（仅轻量接解释器工厂）、`configs/full_evaluation.yaml`、`tools/run_full_benchmark_suite.py`、`run_closed_vlm_baseline.py`、`analyze_rag_ablation.py`、`outputs/final_eval/`、`outputs/handoff/window_d_report.json` | `apps/geohazard_studio/`、`src/xiaomi_lens/rag/` 检索、`src/xiaomi_lens/model/` 结构、`src/xiaomi_lens/large_scale/` 算法、`Xiaomi-Lens-0-raw/` |

## 四、统一数据与接口契约
- **契约 1 `BaseLandslideInterpreter`**：`predict(rgb, dem=None, insar=None, aux_modalities=None, rag_context=None, prompt="") -> InterpreterPrediction`；所有辅助模态均可选且默认 `None`，纯 RGB 零开销旁路（$g_m = 0$）。
- **契约 2 知识库与核心集 2**：`rules.json`/`cases.json` 必含 `required_modalities`；样本支持 T1～T6、同地点模态子集视图与 `abstention_type`（`quality_occlusion` / `modality_overreach`）及 `leakage_audit.json`（`leaks_found == 0`）。
- **契约 3 大尺幅 ROI 与产物**：ROI 含 `roi_id`、`core_window_xywh`、`expanded_window_xywh`、`coarse_mode`（`optical_only` / `optical_plus_aux_union`）、`active_modalities`、`downslope_aspect_deg`（仅输入 DEM 时非空，否则 `null`）、`wgs84_bbox`；产物含 `fused_mask.tif`、`hazards.geojson`、`hazard_cards.json`、`comparison_metrics.json`（零边缘指标）。
- **契约 4 跨窗口交接**：[status.json](../outputs/handoff/status.json) 每窗口仅改自身顶层键（`window_s/a/b/c/d`），状态流 `pending -> in_progress -> awaiting_human -> verified`。

## 五、推荐子窗口启动顺序与提示词入口
1. **优先启动（数据与软件先行）**：
   - [子窗口 S：独立标注与 RAG 构建软件（`apps/geohazard_studio/`，软著 1）](agent_prompts/05_geohazard_studio.md) — 跑通 2026 中尼边境黄金集、多模态子集视图与 `required_modalities` 双库导出；
2. **并行升级（算法三线推进）**：
   - [子窗口 A：模态感知自校准双模态 RAG 与分层拒答/DPO 数据](agent_prompts/01_data_rag_refinement.md)
   - [子窗口 B：创新点一 · 任意模态动态门控模型本体与随机模态丢弃/DPO](agent_prompts/02_model_backbone_innovation.md)
   - [子窗口 C：创新点三 · 光学保底与多源并集增益大尺幅由粗到精解译](agent_prompts/03_large_image_coarse_to_fine.md)
3. **终局汇总**：待 `window_s / window_a / window_b / window_c` 均达 `verified` 后启动 [子窗口 D：T1～T6 全量评测与同地点模态递进消融报告](agent_prompts/04_full_evaluation_and_report.md)。
