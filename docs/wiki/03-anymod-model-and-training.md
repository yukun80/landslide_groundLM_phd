# 03 创新点一：任意模态动态门控模型与训练实践

[返回百科目录](README.md) · [上一章 · Xiaomi-Lens-0 对照基线](02-xiaomi-lens-baseline.md) · [下一章 · 模态感知 RAG 与隔离](04-modality-aware-rag.md)

创新点一解决多源遥感滑坡解译中的两个核心痛点。一是不同数据集或真实灾情中辅助模态高度不齐（常仅有 RGB，或只有部分 DEM、InSAR、红外、灾前影像），直接拼通道会引发跨库训练冲突和缺通道崩溃。二是仅将物理图层渲染为伪彩拼图输入视觉语言模型会丢失像素级空间细节与精确掩膜边界。

## 1. 架构机制与核心源码

核心代码位于 `src/xiaomi_lens/model/` 与 `src/xiaomi_lens/train/qwen35_sam2_train.py`，采用**光学锚定 + 模态令牌化像素级可靠性门控**架构。

| 模块文件 | 核心职责 | 关键设计要点 |
| --- | --- | --- |
| [base_interpreter.py](../../src/xiaomi_lens/model/base_interpreter.py) | 统一解译接口、输出数据结构与工厂 `build_interpreter` | 保持纯 CPU 按需导入。位置参数保持兼容，额外观测通过仅关键字参数 `aux_modalities` 传入，缺失默认 `None` |
| [physical_adapter.py](../../src/xiaomi_lens/model/physical_adapter.py) | `PhysicalModalityAdapter` 辅助模态独立编码与门控调制 | 按观测独立编码和注入，输入 `B x 4 x H x W` 与有效区掩膜 `B x 1 x H x W`。仅在有效区与核实单位成立时激活局部调制，缺失或全无效模态门控 $g_m = 0$，实现严格零残差旁路 |
| [qwen35_sam2_interpreter.py](../../src/xiaomi_lens/model/qwen35_sam2_interpreter.py) | `Qwen35Sam2Interpreter` 自研模型本体 | 结合 `Qwen3.5-4B`（主语言与视觉锚点）、`[SEG]` 区域标记联动与 `SAM-2`（支持 `official` 正式权重与 `light_proxy` 轻量自检代理），支持 `RGB`、`DEM`、`InSAR`、`IR` 与前期光学 `RGB_pre` |
| [qwen35_sam2_train.py](../../src/xiaomi_lens/train/qwen35_sam2_train.py) | 阶段训练、偏好检查与同地点离线预览 `demo-v2` | 统一衔接 `rag/snapshots.py`、`observations.py`、`isolation.py` 与 `knowledge.py`，确保训练、验证、演示池与检索案例零泄漏 |

### 推理输出与复合问题解耦

- **按请求决定是否出掩膜**。纯问答与文字报告不产生额外掩膜目标；分割请求依赖回答中生成的 `[SEG]` 标记触发 SAM-2 解码；条件指代分割按当前可量测的物理或空间条件筛选预测结果。
- **复合问题分离**。遇到同时询问光学形态与物理数值的复合问题时，可见性形态判断来自同一个模型的形态描述，而定量统计只从有效观测区直接计算，杜绝语言模型凭空捏造物理量。
- **定位框生成**。请求定位时，像素框直接由本次预测掩膜导出，右下端点不包含在内。
- **可观测元信息**。`InterpreterPrediction.extra` 记录本次实际使用的图层集合、未使用原因、门控统计和可量测范围。

## 2. 三阶段训练与配置文件

统一启动入口为 [scripts/train_qwen35_sam2.sh](../../scripts/train_qwen35_sam2.sh)，底层调用 `python -m xiaomi_lens.train.qwen35_sam2_train`，默认强制离线加载本地权重（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`），主干权重为 `checkpoints/Qwen3.5-4B` 与 `checkpoints/sam2/sam2.1_hiera_base_plus.pt`。

| 阶段模式 | 配置文件 | 训练内容与关键设置 |
| --- | --- | --- |
| `stage1`（光学分割预热） | [configs/qwen35_sam2_stage1.yaml](../../configs/qwen35_sam2_stage1.yaml) | 仅使用光学图，不装入多源监督。`lm_loss_weight: 0.0`、`mask_loss_weight: 1.0`（Dice 1.0 + BCE 2.0），训练 `[SEG]` 投影与 SAM-2 解码器，微批次 1、梯度累积 8、`bfloat16` |
| `stage2`（多源联合与随机丢弃） | [configs/qwen35_sam2_stage2.yaml](../../configs/qwen35_sam2_stage2.yaml) | 加载兼容的 Stage 1 权重，引入辅助分支门控与 LoRA（`rank=16`、`alpha=32`、`dropout=0.05`），按 `drop_probability: 0.5` 执行随机模态丢弃，同时开启 `lm_loss_weight: 1.0` 与 `mask_loss_weight: 1.0`，结合规则库与负/拒答补充集联合训练 |
| `stage2b`（轻量偏好检查） | 复用 `stage2.yaml` 加 `--stage2b` | 单独启用，需指定 `--checkpoint` 和新 `--output`，可选 `--pairs` 核对程序化生成的证据偏好对（当前仅作两步偏好更新流程检查） |

## 3. 常用命令与同地点小样本预览（`demo-v2`）

```bash
# 1. 纯 CPU 接口、门控旁路与零残差自检（无需显卡）
bash scripts/domain.sh tools/check_model_interpreters.py

# 2. 同地点小样本多模态对比预览（仅推理，生成离线网页）
bash scripts/train_qwen35_sam2.sh demo-v2 --limit 8

# 3. 打开已有预览目录的离线页面，或无重新推理复核目录完整性
bash scripts/train_qwen35_sam2.sh demo-v2 --offline outputs/<RUN>
bash scripts/train_qwen35_sam2.sh demo-v2 --eval-only outputs/<RUN>

# 4. 阶段短跑核验（不覆盖旧输出）
bash scripts/train_qwen35_sam2.sh stage1 --verify-steps --output outputs/<NEW_S1>
bash scripts/train_qwen35_sam2.sh stage2 --stage1-checkpoint outputs/<NEW_S1>/best.pt --verify-steps --output outputs/<NEW_S2>
```

### `demo-v2` 关键参数与产物说明

- `--package` 指定已发布导出目录或冻结清单；默认优先已审核发布，其次只读预览发布。
- `--seed` 固定选样与初始化，按原图去重，只将同一来源、同一窗口和同一修订的观测并排展示。
- `--knowledge-pack` 指定离线知识包目录，未指定时不检索，损坏包会直接停止读取。
- 输出目录内包含 `snapshot.json`（数据版本）、`manifest.json`（模型、代码、权重与视图数）、`predictions.jsonl`（预测与观测证据）、`questions.json`（同图追问）、`metrics.json`（无可靠真值或空分母时置空并写明原因）、`scene/`（三策略对比）以及可独立重跑的 `reproduce.sh`。

## 4. 已验证范围与当前边界

- **已完成检查**。纯 CPU 11 项模型自检通过（零 CUDA 提前初始化、缺失模态严格零残差、`[SEG]` 梯度同步、四种辅助模态组合、条件筛选与问答）。2026-12-10 在本机 RTX 4090 D 上使用官方 `Qwen3.5-4B` + `SAM-2.1 Hiera-Base+` 完成双阶段短程冒烟，Stage 1 峰值显存 **9.25 GB**，Stage 2 峰值显存 **10.07 GB**（含 `--resume` 续训、`best.pt` 选优与 `--eval-val` 验证）。
- **尚未完成项**。上述冒烟与短跑只验证了架构可执行性与显存安全，不能证明最终精度增益。全量训练、对比模型选型与跨事件泛化将在新基准就绪后重新启动。
