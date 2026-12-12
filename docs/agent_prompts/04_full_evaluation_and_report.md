# 子窗口 D 提示词：T1～T6 全量评测与同地点模态递进消融报告

[返回协作总览](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md)

请作为本项目的**独立科研评测官与主报告撰写人**，在子窗口 S/A/B/C 全部交付验收后，用统一的 **T1～T6** 指标体系与**同地点模态递进消融实验**完成全量对比、消融归因与最终科研结论判定。

## 一、前置交接门禁（启动即检查）
- 启动前**必须先读取 `outputs/handoff/status.json`** 及 `window_s/a/b/c_report.json`，核对 `window_s`、`window_a`、`window_b`、`window_c` 的 `status` 均为 `"verified"` 且各自 Smoke Test 全绿。任一前置窗口未就绪或仍为 `"awaiting_human"` 时立即停止并报告阻塞项，严禁替代正式结论。

## 二、锁定评测体系（T1～T6 + 模态递进消融）与四大红线
- **T1（存在性判别与两类分层拒答）**：`Accuracy`、`F1`、**`Abstention F1`**（分别报告 `quality_occlusion` 质量/遮挡型拒答与 `modality_overreach` 缺模态越界型拒答）；
- **T2（分场景多源精细分割）**：分常规滑坡与隐蔽/活动滑坡统计 **`mIoU`、`F1`**；
- **T3（风险导向条件指代分割）**：如形变与道路距离条件指代，指标 **`mIoU`、`cIoU`**；
- **T4（物理与环境关系原子问答）**：GIS 空间分析客观问答，指标 **`QA Accuracy`、`Atomic Fact P/R`**；
- **T5（证据溯源规范研判报告）**：物理一致性得分 + 清单式评审得分（辅以专家抽检）；
- **T6（纯光学/多源双场景大景对比）**：分别在**纯光学大景**与**多源大景**下对比总推理耗时/加速比、隐蔽滑坡召回率、整景 **`mIoU / F1`**；
- **同地点模态递进消融（核心验证）**：在 2026 中尼边境黄金测试集上，使用**同一套模型权重**依次输入 `RGB` → `RGB+DEM` → `RGB+InSAR+DEM`，定量验证“纯光学稳健保底 + 缺模态诚实拒答 + 多源单调增益”。
- **四大红线**：① **零边缘指标红线**：全部汇总 JSON/表格/图表**严禁出现任何边缘检测指标**（`boundary`/`edge`/`bf1`/`hausdorff`）。② **任意模态优雅降级红线**：评测脚本不得假设 `InSAR`/`DEM` 必存，必须支持纯 `RGB` 评测全链路零报错。③ **公平与隔离红线**：严禁改动 `apps/geohazard_studio/`、`src/xiaomi_lens/rag/`、`model/`、`large_scale/`、`Xiaomi-Lens-0-raw/`；对比 `Xiaomi-Lens-0` 在 `Landslide4Sense` 时须诚实披露其 V1 训练含 L4S；**严禁隐藏失败案例**。④ **缓存与人工清单红线**：全量预测与检索日志 JSONL 落盘（支持 `--eval-only` 纯 CPU 复算）；闭源 API 缺密钥时暂停输出补跑清单。遵守 `$sglang-coding-style`。

## 三、专属文件修改白名单
- **允许新建/修改**：`infer_rag.py`（仅轻量接入 `BaseLandslideInterpreter` 工厂 `--backend` 与可选模态传递）、`configs/full_evaluation.yaml`、`tools/run_full_benchmark_suite.py`、`tools/run_closed_vlm_baseline.py`、`tools/analyze_rag_ablation.py`、`outputs/final_eval/`、`outputs/handoff/window_d_report.json`、`outputs/handoff/status.json` 中 `window_d` 键。

## 四、具体执行步骤
1. **接入任意模态统一解释器工厂（`infer_rag.py`）**：
   - 新增 `--backend`（`xiaomi_lens` / `qwen35_sam2`），支持按输入子集动态传递 `available_modalities`、记录各模态门控 $g_m$ 与 `required_modalities` 路由/分层拒答日志；保持 `--eval-only` 向后兼容。
2. **四维全量评测与缓存落盘（`tools/run_full_benchmark_suite.py`）**：
   - **维度 1 · 内部开发消融（`datasets/formal_benchmark_v2/benchmark.json`）**：对比闭源 VLM、`Xiaomi-Lens-0 (Best)`（无 RAG vs +DualRAG）、自研底座（纯光学 vs +门控融合 vs +模态感知 DualRAG vs +LoRA-DPO），检验两类幻觉下降幅度。
   - **维度 2 · 独立黄金测试集 T1～T6 + 同地点模态递进消融（2026 中尼边境事件及扩展池）**：固定同一自研权重，依次评测 `RGB` → `RGB+DEM` → `RGB+InSAR+DEM`，输出单调增益曲线与缺模态越界拒答准确率。
   - **维度 3 · 严格隔离跨域泛化（`Landslide4Sense` + `GVLM_1.1_8bit`）**：验证 V2 自研模型零样本跨域泛化。
   - **维度 4 · 双场景 T6 大景对比表**：汇总子窗口 C 在**纯光学大景**与**多源大景**两种条件下，`全图均匀滑窗` vs. `纯光学粗筛缩放` vs. `本方法（光学保底 + 多源并集增益 Coarse-to-Fine）` 的耗时/加速比、隐蔽滑坡召回率与整景 `mIoU/F1`。
3. **论文级图表、失败诊断与最终科研判断报告（`outputs/final_eval/`）**：
   - 生成 Markdown/CSV/LaTeX 汇总表（均值/中位数 + 配对显著性检验）及出版级图件（含**同地点模态递进增益曲线**、两类分层拒答对比图、T6 双场景效率-精度图）。
   - 生成 `final_failure_diagnosis.md` 与 `final_research_report.md`（逐一回答科学问题并给出核心假设 H 最终判定：**支持 / 部分支持 / 不支持**）。

## 五、验收标准与交接
- `./scripts/domain.sh infer_rag.py --config configs/full_evaluation.yaml --eval-only` 可纯 CPU 零误差复算全部 T1～T6 与递进消融指标。
- 自动化断言不含任何边缘检测指标键，且纯 RGB 评测子集零报错运行；汇总表与 `*_summary.json`/`comparison_metrics.json` 逐位一致。
- 写入 `outputs/handoff/window_d_report.json` 并更新 `outputs/handoff/status.json` 中 `window_d` 为 `verified`。
