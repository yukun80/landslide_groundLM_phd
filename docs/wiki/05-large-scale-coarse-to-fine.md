# 05 创新点三：大尺幅遥感由粗到精解译管线

[返回百科目录](README.md) · [上一章 · 模态感知 RAG 与隔离](04-modality-aware-rag.md) · [下一章 · 数据集与 T1～T6 评测](06-datasets-and-evaluation.md)

创新点三位于 `src/xiaomi_lens/large_scale/`，面向 5,000 × 5,000 到 11,000 × 6,000 像素级大尺幅遥感影像。它解决全图均匀滑窗耗时过高、纯光学粗筛漏检植被覆盖隐蔽滑坡，以及直接按紧凑框裁切丢失周边道路/建筑/水系承灾体语境这三个问题。

## 1. 四大核心模块与处理流程

```mermaid
flowchart LR
    Scene["大尺幅输入场景<br/>必选 optical_path + 可选 DEM/InSAR/SAR/IR/RGB_pre"]
    Prior["prior_screening.py<br/>光学保底 S_opt + 可选辅助并集增益"]
    Window["dynamic_window.py<br/>任务自适应外扩 + 重合窗口去重 + 精细解译"]
    Agg["geo_aggregator.py<br/>高斯加权回拼 + 母图有效区掩膜 + 独立隐患聚合"]
    Out["标准产物<br/>fused_mask.tif / hazards.geojson / hazard_cards.json / comparison_metrics.json"]

    Scene --> Prior --> Window --> Agg --> Out
```

| 模块文件 | 核心入口 | 设计要点 |
| --- | --- | --- |
| [prior_screening.py](../../src/xiaomi_lens/large_scale/prior_screening.py) | `screen_physical_priors` | 在低分光学金字塔上生成基础候选 $S_{\text{opt}}$；当接入任意辅助观测（DEM、InSAR、双时相 SAR、红外）时额外提取辅助候选并做互补并集融合，纯光学输入时零开销旁路。前后两期 SAR 仅用于找变化区，当前光学图始终为目标时相 |
| [dynamic_window.py](../../src/xiaomi_lens/large_scale/dynamic_window.py) | `interpret_window_plans`、`merge_overlapping_window_plans`、`split_expanded_window` | 根据 `dynamic_window.task` 与候选尺度计算扩展视窗。纯分割紧凑外扩，承灾体风险任务默认各向同性语境半径外扩；**仅当定标 DEM 的单位、网格和下坡方向同时完备时**，才额外叠加下坡坡向偏置（`downslope_extra_margin_pixels: 64`）。同一策略内扩展后完全重合的窗口只推理和合并一次，并在 `roi_ids` 中保留全部候选溯源 |
| [geo_aggregator.py](../../src/xiaomi_lens/large_scale/geo_aggregator.py) | `GeoGridAggregator`、`build_gaussian_window_weight`、`write_fused_mask_geotiff` | 在母图有效区内按高斯权重融合重叠窗口预测概率，导出地理配准掩膜 `fused_mask.tif`（`0` 背景、`1` 目标、`255` 无效），提取独立滑坡多边形 `hazards.geojson` 与隐患卡片 `hazard_cards.json`。无候选时仍生成合法空产物 |
| [pipeline.py](../../src/xiaomi_lens/large_scale/pipeline.py) | `run_three_strategy_comparison`、`assert_no_edge_metrics`、`LargeScaleScene` | 固定同一解释器输入，对三种策略（全图均匀滑窗、纯光学粗筛、光学保底加多源并集由粗到精）做公平对比，强制执行零边缘检测指标守卫 |

## 2. 配置文件与命令行用法

主命令行入口为 [tools/run_large_scale_comparison.py](../../tools/run_large_scale_comparison.py)，默认配置模板为 [configs/large_scale_eval.yaml](../../configs/large_scale_eval.yaml)。配置中列出的 7 景 `datasets/GVLM_1.1_8bit/` 场景保留给独立跨域检查（刻意缺 DEM/InSAR），日常回归默认使用合成图。

```bash
# 查看参数说明
bash scripts/domain.sh tools/run_large_scale_comparison.py --help

# 运行大尺幅管线纯 CPU 自检（含真实裁剪接入、模拟地理网格、空结果与缓存变更）
bash scripts/domain.sh tools/check_large_scale_pipeline.py
```

### 关键运行参数与约束

- `--scene` 与 `--config` 指定场景与配置文件（建议复制配置到独立目录再修改开发影像路径）。
- `--backend` 与 `--checkpoint` 指定统一解释器后端（默认 `xiaomi_lens`，自研模型就绪后可切换 `qwen35_sam2`）。
- `--strategies physical_prior_coarse_to_fine` 可在仅有 RGB 时单独运行主策略，保留光学候选且无需辅助图层。
- `--knowledge-pack` 指向正式发布知识包；做无检索对照时关闭配置中 `rag.enabled` 并省略该参数。
- `--crop-xywh` 按母图左上角列、行、宽、高传入裁剪范围；缺少地理参考时不伪造经纬度。
- `--eval-only` 仅接受内容指纹匹配且证据齐全的窗口缓存。模型、知识包、问题、文件或网格任一改变后，须在新输出目录重新推理。

## 3. 产物核对与公平计时口径

逐策略核对以下输出文件。

- `roi_plans.json` 与 `roi_logs.jsonl` 记录每个候选的原始框、扩展框、有效模态来源、去重归并后的 `roi_ids` 与单窗耗时。
- `fused_mask.tif`、`hazards.geojson` 与 `hazard_cards.json` 对应整景像素掩膜、矢量多边形与结构化隐患摘要。
- `comparison_metrics.json` 记录各策略调用次数、整景 `mIoU`、`F1`、耗时与加速比。**计时与加速比仅在输入、模型、缓存状态完全一致的同机实跑中有效**，缓存复算不报告加速比。没有独立人工隐蔽滑坡标注时，不得用光学反差阈值硬补隐蔽召回率。

## 4. 已验证范围与待补证据

- **已验证项**。纯 CPU 4 项管线自检通过，覆盖真实裁剪接入、模拟地理网格回拼、无候选合法空结果、辅助独有候选并集召回、重合窗口去重及 `assert_no_edge_metrics` 守卫。
- **待补证据**。真实独立整景（如中尼边境多源大景）、人工标注隐蔽滑坡召回率与真实 GPU 重复计时加速比将在新模型与新基准就绪后实测。
