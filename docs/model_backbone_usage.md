# 滑坡统一解译模型

[返回文档目录](README.md) · [上一节　同地点预览](anymod-demo.md) · [下一节　检索](rag_framework_usage.md)

## 入口和使用范围

- [统一接口与工厂](../src/xiaomi_lens/model/base_interpreter.py)保留原位置参数。额外观测经仅限关键字的 `aux_modalities` 传入。当前光学图为目标时相，`RGB_pre` 为前期。
- [历史解释器](../src/xiaomi_lens/model/xiaomi_lens_interpreter.py)只作兼容对照，不支持的新图层有单独记录。原训练和推理入口保持独立。
- [自研解释器](../src/xiaomi_lens/model/qwen35_sam2_interpreter.py)支持纯光学、地形、雷达形变、红外和前期光学图。分割需要回答中生成的区域标记。问答不产生额外目标，条件问题按可量测条件筛选预测结果。
- [辅助图层处理](../src/xiaomi_lens/model/physical_adapter.py)使用有效区和已核实的单位。查看返回记录中的实际使用图层、未使用原因及可量测范围。

复合问题把可见性判断和量值分开。前者使用同一个模型的形态描述，后者只从观测区计算。问答和报告不返回目标。请求定位时，像素框由本次预测掩膜生成，右下端点不包含在内。

## 数据和训练

[训练脚本](../scripts/train_qwen35_sam2.sh)由[训练入口](../src/xiaomi_lens/train/qwen35_sam2_train.py)读取当前清单。适用来源见[数据策略](project-context/03-dataset-policy.md)。

1. [第一阶段](../configs/qwen35_sam2_stage1.yaml)只用光学输入，训练分割投影和掩膜解码器。不会装入多源监督。
2. [第二阶段](../configs/qwen35_sam2_stage2.yaml)加载兼容的第一阶段结果，按样本选择辅助观测，重建摘要、检索和监督。名额为零时该来源不入选，未设名额的合格来源不受数量限制。
3. `stage2b` 单独启用，指定 `--checkpoint`、新 `--output`，可通过 `--pairs` 核对之前准备的训练对。只做两步程序化偏好检查。

短跑使用 `stage1` 或 `stage2` 加 `--verify-steps --output 新目录`。第二阶段还要带 `--stage1-checkpoint` 指定兼容文件。完整训练需要独立许可。原有 `smoke` 包含轻量替身，不能代替真实运行。旧权重复用范围和新层状态以当次记录为准。

[当前检查](anymod-checks.md) · [函数和配置路径](anymod-code.md)

## 历史记录

以下保留原日期与当时适用范围，旧配置和样本数不作为当前验收依据。

## 验证范围与边界（2026-12-10）

- 纯 CPU 自检（模型本体 11/11、RAG 9/9、大尺幅 4/4）全部通过，确认零 CUDA 提前初始化、缺失模态严格零残差、`[SEG]` 增量嵌入梯度与同步正常、地理隔离拦截有效且零边缘指标键。
- 本机 RTX 4090 D 已跑通官方 `Qwen3.5-4B` + 官方 `SAM-2.1 Hiera-Base+` 全链路冒烟：Stage 1 峰值显存 **9.25 GB**（loss `2.0643 -> 1.8846`），Stage 2 峰值显存 **10.07 GB**（含 `--resume` 3 步 loss `3.9379 -> 3.2400 -> 2.6982`），`best.pt` 选优与 `--eval-val` 四类内部验证均已验证通过。
- 正式指标仍须完成全量 Stage 1（约 2 小时）与 Stage 2（方案 A 约 12–14 小时）训练并在验证集复核三项门禁后方可标记 `verified`。
