# 02 Xiaomi-Lens-0 对照基线与源码教程入口

[返回百科目录](README.md) · [上一章 · 系统架构总览](01-system-overview.md) · [下一章 · 任意模态模型与训练](03-anymod-model-and-training.md)

`Xiaomi-Lens-0` 是本项目必须完整保留的对照基线。无论后续对比模型和自研多模态算法如何迭代，原基线的源码、微调权重、推理管线与评测逻辑都不允许被破坏，确保新方法可以与它放在同一评测尺子下公平对比。

## 1. 受保护基线资产边界

| 类别 | 受保护路径 | 保护要求 |
| --- | --- | --- |
| 上游原始源码与哈希基线 | `Xiaomi-Lens-0-raw/`、`outputs/original_code_hashes.json` | 120 份文件由 `tools/check_docs.py` 逐文件校验 SHA-256，严禁改动 |
| 基线训练、推理与评测入口 | `train.py`、`infer.py`、`eval/domain.py`、`scripts/domain.sh`、`scripts/full_dataset.sh` | 维持原有命令行参数与单卡执行兼容性 |
| 基线模型与运行时 | `src/xiaomi_lens/model/modeling_xiaomi_lens.py`、`pixel_mask_decoder.py`、`src/xiaomi_lens/train/domain_train.py`、`src/xiaomi_lens/domain_runtime.py` | 严禁改写基线网络结构、损失函数或默认权重加载逻辑 |
| 基线权重与本地演示服务 | `checkpoints/Xiaomi-Lens-0/`、`outputs/full-merged-finetune-prefetch1/best.pt`、`src/xiaomi_lens/local_demo/` | 权重只读保留，不覆盖既有测试缓存 |

## 2. 基线如何接入任意模态统一接口

为了让旧基线与新自研模型能够无缝切换比较，`src/xiaomi_lens/model/xiaomi_lens_interpreter.py` 实现了 `XiaomiLensInterpreter`，继承自 `BaseLandslideInterpreter`。

- 内部复用 `src/xiaomi_lens/domain_runtime.py` 的模型加载、推理与提示组装流程，兼容 V1 检查点 `outputs/full-merged-finetune-prefetch1/best.pt`。
- 当调用方传入基线未曾训练过的新辅助模态图层时，适配器会在返回结构中单独记录不支持的图层，保证接口零报错运行。
- 通过 `src/xiaomi_lens/model/base_interpreter.py` 的 `build_interpreter("xiaomi_lens", ...)` 可与自研模型 `qwen35_sam2` 在大尺幅管线与评测脚本中一键热切换。

## 3. 基线运行与本地交互演示

基线使用本机 Conda 环境 `/home/yukun80/miniconda3/envs/qwen3vl/bin/python`（通过 `scripts/domain.sh` 或 `scripts/full_dataset.sh` 自动设置 `PYTHONPATH` 与 `XIAOMI_LENS_DECODER_ATTN=sdpa`）。

```bash
# 运行基线 V1 固定测试集批量评测（支持续跑与结果复用）
scripts/full_dataset.sh tools/run_full_test.py

# 启动本地 Gradio 滑坡推理与 GeoTIFF 演示页面（仅本机 http://127.0.0.1:7860）
scripts/start_demo.sh
```

- **公平对比口径披露**。历史检查点 `outputs/full-merged-finetune-prefetch1/best.pt` 是在 V1 全正样本集（18,987 例，含 `Landslide4Sense` 训练集 1,785 例）上训练 11 轮、取第 7 轮最佳权重（三来源等权验证 IoU 38.15%）得到的，且不含纯背景负样本。在涉及 `Landslide4Sense` 的跨域测试中引用该基线时，须明确披露它已见过其训练集。详细历史记录见 [V1 基线历史摘要](../archive/v1-baseline-history.md)。
- **上游训练样例图说明**。`Xiaomi-Lens-0-raw/examples/train/sample/images/` 下的两张 COCO 样例图（`COCO_train2014_000000580562.jpg` 与 `COCO_train2014_000000581739.jpg`）仅在本机保留、不随仓库上传；新克隆仓库后需先放置同名图片再打开或运行上游真实样例。

## 4. 完整基线源码学习教程（73 份文档原位挂载）

为保证 `Xiaomi-Lens-0-raw/` 和 `src/xiaomi_lens/` 内部数十处源码注释链接始终有效，原有的 73 份逐层源码教程完整保留在 `docs/xiaomi-lens-0/`，从本节直接进入阅读。

- **[学习总览（入口）](../xiaomi-lens-0/README.md)**。建议按“先跟一次预测，再看模型与掩膜解码，最后看训练与评测”的顺序阅读。
- **顺序学习 9 节**。
  1. [01 先认识整个过程](../xiaomi-lens-0/learn/01-overview.md)
  2. [02 跟着一次真实使用走](../xiaomi-lens-0/learn/02-inference.md)
  3. [03 理解模型怎样连接](../xiaomi-lens-0/learn/03-model.md)
  4. [04 理解区域怎样算出来](../xiaomi-lens-0/learn/04-mask.md)
  5. [05 先认识训练数据](../xiaomi-lens-0/learn/05-data.md)
  6. [06 模型如何学习](../xiaomi-lens-0/learn/06-training.md)
  7. [07 结果怎样评分](../xiaomi-lens-0/learn/07-evaluation.md)
  8. [08 辅助文件与外部代码](../xiaomi-lens-0/learn/08-tools.md)
  9. [09 遇到看不懂的代码时](../xiaomi-lens-0/learn/09-reading-tips.md)
- **速查手册**。[代码地图](../xiaomi-lens-0/map/README.md) · [函数速查](../xiaomi-lens-0/functions/README.md) · [配置与示例](../xiaomi-lens-0/config/README.md) · [历史检查记录](../xiaomi-lens-0/checks/README.md)。
