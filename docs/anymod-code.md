# 同地点解译代码地图与函数速查

[返回预览入口](anymod-demo.md) · [上一节　大图使用](large-scale-usage.md) · [下一节　验证范围](anymod-checks.md)

| 文件与入口 | 核对位置 |
| --- | --- |
| [snapshots.py](../src/xiaomi_lens/rag/snapshots.py) 的 `discover` | 选择稳定发布或只读预览，检查发布身份、成员、计数与来源 |
| 同文件的 `snapshot_layers` | 限制允许读取的原始图层，应用原图裁剪、翻转和有效区 |
| [observations.py](../src/xiaomi_lens/rag/observations.py) 的 `observe` | 建立本窗口有效性、量纲、覆盖和可答范围 |
| 同文件的 `align` | 将有效数据和有效区对齐光学网格 |
| [isolation.py](../src/xiaomi_lens/rag/isolation.py) 的 `ExclusionIndex` | 来源、内容、近似图像和空间交叉。演示图重新核对原始像素与近似图像 |
| 同文件的 `preference_pairs` | 从合规训练原图生成有来源的程序化反例 |
| [knowledge.py](../src/xiaomi_lens/rag/knowledge.py) 的 `load_pack` | 对照父项、图表、附件、页码和隔离信息 |
| [retriever.py](../src/xiaomi_lens/rag/retriever.py) 的 `BimodalRetriever.retrieve` | 先查观测与来源，再按初判选择是否查案例 |
| [base_interpreter.py](../src/xiaomi_lens/model/base_interpreter.py) 的 `build_interpreter` | 按需加载自研或基线解释器 |
| [physical_adapter.py](../src/xiaomi_lens/model/physical_adapter.py) 的 `PhysicalModalityAdapter.modulate_features` | 检查各层有效区、局部更新与旁路 |
| [qwen35_sam2_interpreter.py](../src/xiaomi_lens/model/qwen35_sam2_interpreter.py) 的 `Qwen35Sam2Interpreter.predict` | 生成、按请求定位、筛选目标和回答 |
| [qwen35_sam2_train.py](../src/xiaomi_lens/train/qwen35_sam2_train.py) 的 `assemble_training_and_val_rows` | 先隔离再抽样，合并后再次校验 |
| 同文件的 `load_training_sample_arrays` | 根据本次允许的观测加载波段 |
| 同文件的 `build_structured_training_pair` | 重新构造问题、监督和引用 |
| 同文件的 `run_preferences` | 单独启用的小规模偏好检查 |
| 同文件的 `run_demo` | 固定选样、逐图预测、单独参考和离线页面 |
| [prior_screening.py](../src/xiaomi_lens/large_scale/prior_screening.py) 的 `screen_physical_priors` | 按来源形成候选 |
| [dynamic_window.py](../src/xiaomi_lens/large_scale/dynamic_window.py) 的 `interpret_window_plans` | 重建各窗口实际输入和缓存依据 |
| [geo_aggregator.py](../src/xiaomi_lens/large_scale/geo_aggregator.py) 的 `GeoGridAggregator` | 在母图有效区聚合 |
| [pipeline.py](../src/xiaomi_lens/large_scale/pipeline.py) 的 `run_three_strategy_comparison` | 固定解释器输入，比较三种策略 |
