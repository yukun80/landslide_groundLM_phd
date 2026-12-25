# 本轮验证范围与复核方法

[返回预览入口](anymod-demo.md) · [上一节　代码地图](anymod-code.md) · [下一节　协作要求](project-context/04-agent-workflow.md)

在项目根目录使用仓库指定的解释器。以下检查与正式评测分开。

```bash
bash -n scripts/train_qwen35_sam2.sh
bash scripts/domain.sh tools/check_model_interpreters.py
bash scripts/domain.sh tools/check_rag_framework.py
bash scripts/domain.sh tools/check_large_scale_pipeline.py
git diff --check
python3 .learning-work/check_static.py
```

| 范围 | 已检查内容 | 仍需独立证据 |
| --- | --- | --- |
| 训练 | 阶段选样、补充父图、名额、清单损坏、短程更新与保存重载 | 完整训练、跨事件地理独立性、独立验证 |
| 模型 | 四种辅助输入组合、掩膜、纯光学旁路、条件筛选、问答与缺项 | 不同资料质量下的稳定性与收益 |
| 检索 | 先过滤后排序、合成图表与规则、冲突和缺观测、无库退化 | 正式知识包、阈值校准和专家评阅 |
| 大图 | 真实裁剪接入、模拟地理网格、空结果、辅助独有候选、缓存变更 | 真实独立整景、人工隐蔽标注与重复计时 |

- 训练短跑只核对能否更新预定参数。偏好对由程序构造，不能据此推断专家偏好或学习效果。
- 旧版检查工具对独立原始数据的只读兼容项单列为 `--gvlm-compat`，不进入新训练和示例。
- [空间检查](../tools/check_spatial_leakage.py)须指定隔离副本的 `--benchmark`、`--cases`、`--train-jsonl`、`--supplement-jsonl` 与独立的 `--output`。还可提供 `--demo-snapshot`、`--internal-jsonl` 和 `--pairs`。核查时按发布清单恢复光学图的差异哈希，分别列原图、光学像素、近似图和地理范围的覆盖数。缺少事件或足迹需要另行核实。
- [旧版校验工具](../tools/calibrate_benchmark_gemini4.py)仅对旧版副本用 `--validate`。Studio 采用发布包自带的校验信息。
- 本地证据包保存每次执行范围、退出状态与未验证项。历史记录的样本数和显存结果仅适用于记录当时的版本。

正式评测需要 S、A、B、C 全部通过验收。任务矩阵见[研究口径](project-context/01-research-vision.md)。当前小样本无法判断总体假设。
