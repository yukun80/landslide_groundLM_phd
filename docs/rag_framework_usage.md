# 多源遥感滑坡双模态 RAG 统一框架使用说明

[返回文档目录](README.md)

本框架在固定多图微调底座（`Xiaomi-Lens-0 + best.pt`）之上，以零模型耦合方式集成**显式物理统计摘要**与**双模态 RAG（地学规则库 + 典型案例原型库）**，支持一键切换 5 组消融实验与单样本多源推理，并预留平滑替换自研 `Qwen3.5-4B` 的纯文本/元数据接口。

## 模块布局

- [configs/rag_ablation.yaml](../configs/rag_ablation.yaml)：权重、基准路径、检索超参与 5 组消融开关统一配置。
- [infer_rag.py](../infer_rag.py)：统一命令行入口（单样本自由推理 / 5 组消融缓存推理 / `--eval-only` 纯读缓存重评）。
- `src/xiaomi_lens/rag/`：零模型依赖检索模块（`rule_store.py`、`case_store.py`、`retriever.py`），不导入 `torch` 或底层模型张量。
- [src/xiaomi_lens/train/data/domain.py](../src/xiaomi_lens/train/data/domain.py)：`extract_physical_summary()` 提取 DEM 坡度/高差与 InSAR 0–255 编码相对偏移及噪声代理。
- [src/xiaomi_lens/domain_evaluation.py](../src/xiaomi_lens/domain_evaluation.py)：统一缓存评测，分割仅用分场景 `mIoU / F1`（不含边缘检测指标），推理计算 `Fact P/R/F1` 与 `Abstention F1`。
- [tools/sample_pilot_benchmark.py](../tools/sample_pilot_benchmark.py) 与 [tools/calibrate_benchmark_gemini4.py](../tools/calibrate_benchmark_gemini4.py)：试点分层抽样、四联看图打包、校准缓存合并与校验。
- [tools/build_case_store.py](../tools/build_case_store.py)：从多模态训练集精选案例原型并执行四重防泄漏过滤（样本 ID、SHA256、dhash、footprint 重叠）。
- [tools/analyze_rag_ablation.py](../tools/analyze_rag_ablation.py)：生成 5 组消融总表、对比图、四类失败归因表与科研判断报告。

## 常用命令

1. **纯 CPU 逻辑与零耦合自检**
   ```bash
   ./scripts/domain.sh tools/check_rag_framework.py
   ```
2. **单样本多源推理（输出掩码、叠加图、规范化形态/环境描述与拒答状态）**
   ```bash
   ./scripts/domain.sh infer_rag.py \
     --config configs/rag_ablation.yaml \
     --preset full \
     --images insar.png dem.png rgb.png \
     --raw-h5 sample.h5 \
     --output outputs/smoke_single
   ```
3. **3 例小规模冒烟与 5 组全量消融（自动缓存续传）**
   ```bash
   ./scripts/domain.sh infer_rag.py --config configs/rag_ablation.yaml --preset all --limit 3
   ./scripts/domain.sh infer_rag.py --config configs/rag_ablation.yaml --preset all
   ```
4. **纯读缓存算分与生成报告/图表（不占用显卡）**
   ```bash
   ./scripts/domain.sh eval/domain.py \
     --rag-cache outputs/exp_pilot_rag/full_preds.jsonl \
     --benchmark datasets/pilot_benchmark_gemini4/benchmark.json \
     --output outputs/exp_pilot_rag/full_summary.json
   ./scripts/domain.sh tools/analyze_rag_ablation.py --exp-dir outputs/exp_pilot_rag
   ```

## 数据口径与验证边界

- 本地多模态 HDF5 的 InSAR 通道为 0–255 编码相对值（无绝对 `mm/yr` 标定系数），物理摘要仅输出相对偏移、有效覆盖率与高频噪点代理，不编造绝对形变速率。
- 评测前须使用经过 Gemini 4 校准的 `benchmark.json` 与清洗后的 `rules.json`；使用 `--use-candidates` 仅限开发期推理冒烟，不可替代正式实验结论。
