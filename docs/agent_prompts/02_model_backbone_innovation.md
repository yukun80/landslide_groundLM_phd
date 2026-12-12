# 子窗口 B 提示词：创新点一 · 任意模态动态门控融合模型本体与随机模态丢弃/DPO

[返回协作总览](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md)

请作为本项目的**多模态模型架构与训练专职工程师**，在已落地 V1 架构与显存冒烟基础上，将创新点一升级为**面向任意模态遥感输入的动态门控融合与多任务统一解译架构**，并衔接随机模态丢弃与轻量证据偏好对齐（LoRA-DPO）。

## 一、现状与前置输入（严禁破坏 `Xiaomi-Lens-0` 基线）
- **V1 已落地**：`BaseLandslideInterpreter`、`XiaomiLensInterpreter`、`PhysicalModalityAdapter`、`Qwen35SAM2Interpreter`、`qwen35_sam2_train.py` 与 24 GB 单卡 2 步冒烟（Stage 1 峰值 8.78 GB，Stage 2 峰值 9.65 GB），8 项纯 CPU 单测全绿。
- **本地权重与硬件**：单卡 RTX 4090 D（24 GB）；`checkpoints/Qwen3.5-4B`、`checkpoints/sam2/sam2.1_hiera_base_plus.pt`、`checkpoints/Xiaomi-Lens-0` 与 `outputs/full-merged-finetune-prefetch1/best.pt` 均已就位；需核验 `sam2` Python 包安装状态。
- **基线保护红线**：严禁修改 `Xiaomi-Lens-0-raw/`、`src/xiaomi_lens/model/modeling_xiaomi_lens.py`、`domain_train.py`、`domain_runtime.py`、`train.py`、`infer.py`、`eval/domain.py`。

## 二、核心架构目标与四大红线
- **核心理念**：**光学锚定 + 模态令牌化即插即用融合（Modality-Tokenized & Reliability-Gated Fusion）**；实现像素级物理特征保分割 + 显式物理摘要 Token 保推理，同一套权重在 `RGB` / `RGB+IR` / `RGB+DEM` / `RGB+InSAR+DEM` 任意子集下稳定输出并随模态接入单调增益。
- **四大红线**：① **任意模态优雅降级红线**：所有辅助模态参数必须可缺省（默认 `None`，遵循 `$sglang-coding-style` 使用 `ImageInput | None = None` / `dict[str, ImageInput] | None = None`）；仅传入 `rgb` 与 `prompt` 时 $g_m = 0$ 零开销旁路、零报错跑通。② **T1～T6 评测红线**：分割严格仅用 `mIoU/F1/cIoU`，**严禁引入任何边缘检测指标**。③ **零耦合与数据隔离红线**：严禁修改 `src/xiaomi_lens/rag/`、`src/xiaomi_lens/large_scale/`、`apps/geohazard_studio/`；V2 主训按 `source` **严格排除 `Landslide4Sense` 与 `GVLM_1.1_8bit`**，严禁读取评测基准。④ **人机分工红线**：重型 GPU 训练冒烟通过后**主动暂停**并输出人工启动训练清单。代码遵守 `$sglang-coding-style`。

## 三、专属文件修改白名单
- **允许新建/修改**：`src/xiaomi_lens/model/base_interpreter.py`、`xiaomi_lens_interpreter.py`、`physical_adapter.py`、`qwen35_sam2_interpreter.py`、`src/xiaomi_lens/train/qwen35_sam2_train.py`、`configs/qwen35_sam2_*.yaml`、`scripts/train_qwen35_sam2.sh`、`tools/check_model_interpreters.py`、`outputs/handoff/window_b_report.json`、`outputs/handoff/status.json` 中 `window_b` 键。

## 四、V2 增量执行步骤与契约
1. **完善任意模态可选接口契约（`base_interpreter.py`）**：
   - 保持 `predict(rgb, dem=None, insar=None, aux_modalities=None, rag_context=None, prompt="") -> InterpreterPrediction` 向后兼容，支持可选传入红外假彩色（`ir`）等任意扩展辅助图层；在 `InterpreterPrediction.extra` 记录 `active_modalities` 与各模态门控统计。
2. **升级模态令牌化插件与像素级可靠性门控（`physical_adapter.py`）**：
   - `RGB` 始终走 `Qwen3.5-4B` + `SAM-2` 锚点主干；`InSAR`、`DEM`、`IR` 等异构辅助模态经带**模态身份编码**与**像素级可靠性门控 $g_m \in [0, 1]$** 的轻量插件编码器动态注入 SAM-2 多尺度特征；
   - 仅输入 `RGB` 或某辅助模态全无效时，该模态插件 $g_m = 0$ 实现**零开销旁路（严格零残差）**，不得引入噪声或退化纯光学基线。
3. **升级随机模态丢弃与三阶段渐进训练（`qwen35_sam2_train.py` + `configs/qwen35_sam2_*.yaml`）**：
   - **Stage 1（光学形态保底预热）**：冻结主干，在分层光学预热源（`GDCLD` 及按需接入的 `LMHLD` / 去重后 `LandslideBench_agent`，默认过滤 `Landslide4Sense`）上对齐 `[SEG]` 投影与 SAM-2 解码器；
   - **Stage 2（多源多任务精调 + Random Modality Dropout）**：在 `multimodal-landslide-dataset`（及按需接入的 `Sen12Landslides`）+ 负例/分层拒答 SFT 补充集上训练，**按样本随机丢弃任意辅助模态子集**（覆盖 `RGB` / `RGB+IR` / `RGB+DEM` / `RGB+InSAR+DEM`），兼容 T2 分割与 T3 风险条件指代分割，无目标或拒答时不输出 `[SEG]`；
   - **Stage 2b（轻量证据偏好对齐 LoRA-DPO）**：消费子窗口 A 的 `dpo_pairs.jsonl`，在 24 GB 单卡约束下同时抑制“跨模态越界幻觉”与“视觉—检索冲突幻觉”。
4. **纯 CPU 验证与正式训练前暂停**：
   - 扩展 `tools/check_model_interpreters.py` 验证：**纯 `RGB` 零报错旁路（严禁要求 `dem`/`insar` 非空）**、`RGB`/`RGB+IR`/`RGB+DEM`/`RGB+InSAR+DEM` 四子集前向与门控 $g_m \in [0,1]$、`Random Modality Dropout` 批处理、`Landslide4Sense` 训练过滤拦截及 DPO 损失纯 CPU 冒烟；完成官方权重 24 GB 2 步冒烟后暂停。

## 五、验收标准与交接
- `./scripts/domain.sh tools/check_model_interpreters.py` 与 `check_rag_framework.py` 全绿（含纯 RGB 与四模态子集断言）。
- 单卡 24 GB 下 Stage 1 / Stage 2 / Stage 2b（DPO）均通过 2 步显存与梯度冒烟（无 OOM、无 NaN）。
- 更新 `outputs/handoff/window_b_report.json` 与 `outputs/handoff/status.json` 中 `window_b` 键（`awaiting_human` / `verified`）。
