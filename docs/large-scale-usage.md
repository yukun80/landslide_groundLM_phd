# 大图窗口与结果核对

[返回文档目录](README.md) · [上一节　检索](rag_framework_usage.md) · [下一节　代码地图](anymod-code.md)

[命令入口](../tools/run_large_scale_comparison.py) 使用[大图配置](../configs/large_scale_eval.yaml)。复制配置到本地独立目录，设定有使用权限的开发影像。仓内列出的 GVLM 场景保留给独立检查，日常回归默认使用合成图。

```bash
bash scripts/domain.sh tools/run_large_scale_comparison.py --help
bash scripts/domain.sh tools/check_large_scale_pipeline.py
```

## 输入与策略

- 在 `scenes` 中设置 `optical_path`。其余观测按真实可用性设置。`rgb_pre_path` 表示前期，当前光学图是解释目标。前后两期 SAR 只用来找变化区。
- `--scene` 和 `--config` 选择场景与配置。`--backend` 和 `--checkpoint` 指定模型。`--prompt` 传入实际问题。用 `--output` 选择新目录。
- 仅有 RGB 时可单独指定 `--strategies physical_prior_coarse_to_fine`。该策略保留光学候选，附加观测只补充候选。另两种策略为逐窗扫描和纯光学筛选。
- `dynamic_window.task` 指定任务。按需要保留周边语境。地形单位、网格和下坡方向缺一时不作定向扩展。
- `--knowledge-pack` 指向正式发布包。无检索实验关闭配置中的检索开关并省略该选项。
- `--crop-xywh` 的坐标顺序为母图左上角列、行、宽和高。像素坐标缺少地理依据时不生成经纬度。

## 核对产物

逐策略查看 `roi_plans.json`、`roi_logs.jsonl`、`fused_mask.tif`、`hazards.geojson` 和 `hazard_cards.json`。掩膜中 0 为背景，1 为目标，255 为无效。无候选时仍生成合法空结果。

在同一策略内，扩展后完全重合的窗口只运行和合并一次。每个候选仍保留原始范围、扩展范围与来源。查看窗口记录中的 `roi_ids` 可以追溯到全部候选。

同一场景的 `comparison_metrics.json` 记录各策略调用情况。仅在输入、模型与条件一致时比较计时。复算不报告加速比。没有单独隐蔽标注时不能用光学反差补出隐蔽召回率。

`--eval-only` 只接受内容匹配且证据齐全的窗口。模型、知识、问题、文件或网格改变后要在独立目录重新推理。使用[小样本预览](anymod-demo.md)可先检查裁剪区。
