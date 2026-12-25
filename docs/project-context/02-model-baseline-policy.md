# 02 · 基线保护与任意模态自研模型接口规范

[返回共享上下文](README.md) · [上一节：研究愿景与 T1～T6 红线](01-research-vision.md) · [下一节：双数据集与黄金集规划](03-dataset-policy.md)

[任务 1　同地点小样本预览](../anymod-demo.md) · [实际核对范围](../anymod-checks.md)

## 核心原则

在升级自研多源架构、模态感知自校准 RAG、独立标注软件及测试集时，**必须完整保留现有的 `Xiaomi-Lens-0` 微调、推理与评测框架**，严禁破坏其训练、权重加载与评测兼容性。所有终局 T1～T6 与模态递进消融评测必须将自研模型与 `Xiaomi-Lens-0` 微调基线放在同一评测尺子下公平对照。

## 不可破坏的 `Xiaomi-Lens-0` 基线资产清单

| 类别 | 受保护路径 | 保护要求 |
|---|---|---|
| 原版上游源码与校验基线 | `Xiaomi-Lens-0-raw/`、`.learning-work/docs-migration-baseline.json` | 严禁改动源码与历史证据，维持静态检查通过 |
| 基线训练与推理入口 | `train.py`、`infer.py`、`eval/domain.py`、`scripts/domain.sh`、`scripts/full_dataset.sh` | 保持既有命令行参数、单卡训练与自由推理兼容性 |
| 基线模型与运行时 | `src/xiaomi_lens/model/modeling_xiaomi_lens.py`、`pixel_mask_decoder.py`、`src/xiaomi_lens/train/domain_train.py`、`src/xiaomi_lens/domain_runtime.py` | 严禁改写基线网络结构、损失定义或默认权重加载逻辑 |
| 已落盘权重与演示服务 | `checkpoints/Xiaomi-Lens-0/`、`outputs/full-merged-finetune-prefetch1/best.pt`、`src/xiaomi_lens/local_demo/` | 权重只读保留；演示服务与全量测试缓存不得被覆盖 |

## 新版任意模态自研模型技术规范（隔离扩展）

自研模型定位为 **Qwen3.5-4B + SAM-2 + 模态令牌化像素级可靠性门控插件（$g_m \in [0, 1]$）+ 证据偏好对齐（LoRA-DPO）**：

1. **任意模态统一解释器契约**（`src/xiaomi_lens/model/base_interpreter.py`）：
   - 抽象基类 `BaseLandslideInterpreter` 与统一输出 `InterpreterPrediction`，**所有辅助模态参数均设为可选且默认 `None`**（遵循 `$sglang-coding-style` 使用 `ImageInput | None = None` / `dict[str, ImageInput] | None = None`，不使用旧式 `typing.Optional`）：
     `predict(rgb, dem=None, insar=None, aux_modalities=None, rag_context=None, prompt="") -> InterpreterPrediction`
   - 仅输入 `rgb` 与 `prompt` 时全链路必须零报错跑通；`XiaomiLensInterpreter` 与 `Qwen35SAM2Interpreter` 经 `build_interpreter(backend, ...)` 热切换。
2. **光学锚定 + 模态令牌化即插即用融合（`physical_adapter.py`）**：
   - `RGB` 始终进入 `Qwen3.5-4B` 与 `SAM-2` 锚点主干；`InSAR`、`DEM`、红外假彩色（`IR`）等异构辅助图层通过带**模态身份编码（Modality Token/ID）**与**像素级可靠性门控 $g_m \in [0, 1]$** 的轻量插件编码器动态接入；
   - 某辅助模态缺失或全无效时，$g_m = 0$ 实现**零开销旁路（严格零残差）**；在 `InterpreterPrediction.extra` 记录各模态门控统计与实际生效模态集合 `active_modalities`。
3. **随机模态丢弃与三阶段渐进训练（24 GB 单卡适配）**：
   - **Stage 1（光学形态与分割预热）**：冻结主干，在分层光学源（排除 `Landslide4Sense`）上对齐 `[SEG]` 投影与 SAM-2 解码器；
   - **Stage 2（多源多任务精调 + Random Modality Dropout）**：在多源数据集与负/拒答 SFT 补充集上联合训练插件编码器、门控 $g_m$ 与 LoRA，训练期随机丢弃任意辅助模态子集，保证同一套权重在 `RGB` / `RGB+IR` / `RGB+DEM` / `RGB+InSAR+DEM` 下均稳定输出且随模态增加单调增益；
   - **Stage 2b（轻量证据偏好对齐 LoRA-DPO）**：使用小规模偏好对同时抑制“跨模态越界幻觉”与“视觉—检索冲突幻觉”。

## 公平对比与口径披露约定

- `Xiaomi-Lens-0` 与自研模型须在相同基准（`formal_benchmark_v2` 及 2026 中尼边境黄金测试集）、相同预处理和同一算分器上落盘 JSONL 缓存。
- 因历史 `Xiaomi-Lens-0 best.pt` 在 V1 全量集（含 `Landslide4Sense` 训练集 1,785 例）上训练，汇报 `Landslide4Sense` 跨域泛化结果时须诚实披露其已见过 L4S 训练集，V2 自研模型则严格零样本隔离评测。
