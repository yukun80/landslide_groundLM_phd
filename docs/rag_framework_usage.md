# 多源遥感滑坡双模态 RAG 统一框架使用说明

[返回文档目录](README.md)

本框架在固定多图微调底座（`Xiaomi-Lens-0 + best.pt`）或后续自研模型之上，以零模型耦合方式集成**显式物理统计摘要**与**双模态 RAG（地学规则库 + 典型案例原型库）**，支持检索侧拒答硬门控、五重空间防泄漏审计、5 组消融实验与单样本多源推理。

## 模块布局

- [configs/rag_ablation.yaml](../configs/rag_ablation.yaml)：权重、基准路径、检索超参与 5 组消融开关统一配置。
- [infer_rag.py](../infer_rag.py)：统一命令行入口（单样本自由推理 / 5 组消融缓存推理 / `--eval-only` 纯读缓存重评）。
- `src/xiaomi_lens/rag/`：零模型依赖检索模块（`rule_store.py`、`case_store.py`、`retriever.py`），支持负样本/拒答案例类型校验、安全缓冲防泄漏与 `abstention_gating` 拒答硬门控，严禁导入 `torch` 或底层模型张量。
- [src/xiaomi_lens/train/data/domain.py](../src/xiaomi_lens/train/data/domain.py)：`extract_physical_summary()` 提取 DEM 坡度/高差与 InSAR 0–255 编码相对偏移及噪声代理。
- [src/xiaomi_lens/domain_evaluation.py](../src/xiaomi_lens/domain_evaluation.py)：统一缓存评测，分割仅用分场景 `mIoU / F1`（不含边缘检测指标），推理计算 `Fact P/R/F1` 与 `Abstention F1`。
- [tools/sample_formal_benchmark.py](../tools/sample_formal_benchmark.py) 与 [tools/calibrate_benchmark_gemini4.py](../tools/calibrate_benchmark_gemini4.py)：正式规模基准（`formal_benchmark_v2`，200 例）分层抽样、训练集负样本/拒答 SFT 补充导出、四联看图打包、校准缓存合并、优先级人工审阅表导出与 Schema 校验。
- [tools/build_case_store.py](../tools/build_case_store.py)：从训练集与空间隔离训练负样本/拒答池精选 6 类案例原型（含 `negative_confusion` 与 `evidence_insufficient`）。
- [tools/check_spatial_leakage.py](../tools/check_spatial_leakage.py)：五重空间防泄漏全量审计（样本 ID、`image_sha256`、`optical_sha256`、`dhash` 汉明距 ≤ 2、含安全缓冲 `footprint`）。
- [tools/analyze_rag_ablation.py](../tools/analyze_rag_ablation.py)：生成 5 组消融总表、对比图、四类失败归因表与科研判断报告。

## 常用命令

1. **纯 CPU 逻辑、拒答硬门控与零耦合自检**
   ```bash
   ./scripts/domain.sh tools/check_rag_framework.py
   ```
2. **正式基准五重空间防泄漏审计与 Schema 校验**
   ```bash
   ./scripts/domain.sh tools/check_spatial_leakage.py \
     --benchmark datasets/formal_benchmark_v2/benchmark.json \
     --cases datasets/formal_benchmark_v2/rag/cases.json
   ./scripts/domain.sh tools/calibrate_benchmark_gemini4.py \
     --validate datasets/formal_benchmark_v2/benchmark.json
   ```
3. **单样本多源推理（输出掩码、叠加图、规范化形态/环境描述与拒答状态）**
   ```bash
   ./scripts/domain.sh infer_rag.py \
     --config configs/rag_ablation.yaml \
     --preset full \
     --images insar.png dem.png rgb.png \
     --raw-h5 sample.h5 \
     --output outputs/smoke_single
   ```
4. **纯读缓存算分与生成报告/图表（不占用显卡）**
   ```bash
   ./scripts/domain.sh eval/domain.py \
     --rag-cache outputs/exp_formal_rag/full_preds.jsonl \
     --benchmark datasets/formal_benchmark_v2/benchmark.json \
     --output outputs/exp_formal_rag/full_summary.json
   ./scripts/domain.sh tools/analyze_rag_ablation.py --exp-dir outputs/exp_formal_rag
   ```

## 数据口径与验证边界

- 本地多模态 HDF5 的 InSAR 通道为 0–255 编码相对值（无绝对速率标定），物理摘要与规则库仅表述相对偏移、有效覆盖率与高频噪点代理，严禁编造绝对形变速率。
- **缺失模态原生兼容**：当影像仅含清晰光学通道而缺失 DEM/InSAR（如 `GVLM_1.1_8bit`）时，`R13` 会提示排除/降权不可用 InSAR，但不会误触发拒答硬门控，也不会错注 `evidence_insufficient` 原型；仅当光学重度遮挡或全通道有效覆盖过低且命中硬拒答规则（`R21`/`R22`/`R28`）时才激活硬门控。
- 正式评测基准 `datasets/formal_benchmark_v2/benchmark.json`（200 例，全量一致性核验已冻结）与 `rag/rules.json`（28 条）、`rag/cases.json`（57 条）已通过五重防泄漏、Schema 校验及跨模块回归测试，子窗口 A 状态已更新为 `verified`。
