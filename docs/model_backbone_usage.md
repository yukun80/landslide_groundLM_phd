# 创新点一：自研多源模型本体与统一解译接口

[返回文档目录](README.md) · [项目共享上下文](project-context/README.md)

本模块实现多源遥感滑坡解译的统一模型抽象与创新点一自研架构（`Qwen3.5-4B + SAM-2 + PhysicalModalityAdapter`），在不改动 `Xiaomi-Lens-0` 基线、RAG 或大尺幅管线的前提下支持热切换。

## 模块布局

- [base_interpreter.py](../src/xiaomi_lens/model/base_interpreter.py)：定义 `InterpreterPrediction`、`BaseLandslideInterpreter` 与 `build_interpreter("xiaomi_lens" | "qwen35_sam2")`，导入零 CUDA 初始化。
- [xiaomi_lens_interpreter.py](../src/xiaomi_lens/model/xiaomi_lens_interpreter.py)：封装 `Xiaomi-Lens-0 + best.pt`，复用 `domain_runtime.py` 保持掩码数值一致并无侵入捕获连续概率图 `prob_map`。
- [physical_adapter.py](../src/xiaomi_lens/model/physical_adapter.py)：特征级融合 DEM（高程/坡度/局部起伏/有效掩码）与 InSAR（0–255 相对偏移/相干性代理/有效掩码），以多尺度 FiLM + Cross-Gate 注入 SAM-2 stride-4/8/16 特征；模态缺失或全无效时严格退化为零残差。
- [qwen35_sam2_interpreter.py](../src/xiaomi_lens/model/qwen35_sam2_interpreter.py)：扩展 `[SEG]` 特殊 token 及仅 2,560 维的零显存膨胀可训练词嵌入增量 `seg_token_embedding_delta`，投影驱动 SAM-2 多尺度解码；负样本/拒答输出全零掩码。支持 `official` 与 `light_proxy` 后端。
- [qwen35_sam2_train.py](../src/xiaomi_lens/train/qwen35_sam2_train.py)：24 GB 单卡两阶段训练与无泄漏内部验证管线（Warmup + Cosine 学习率、定期/逐轮 `last.pt` 与 `best.pt`、`--resume` 断点续训、方案 A 均衡采样、多档 RAG 混合与 `--eval-val` 复核，严禁接触测试基准或引入边缘指标）。
- [qwen35_sam2_stage1.yaml](../configs/qwen35_sam2_stage1.yaml) / [qwen35_sam2_stage2.yaml](../configs/qwen35_sam2_stage2.yaml)：Stage 1（4,304 多源正样本 × 2 轮）与 Stage 2 方案 A（4,304 多源 + 2,200 缺模态纯光学 + 270×6 负/拒答 = 8,124 条/轮 × 2 轮，留 30 条内部验证）。
- [train_qwen35_sam2.sh](../scripts/train_qwen35_sam2.sh) 与 [check_model_interpreters.py](../tools/check_model_interpreters.py)：一键训练/验证脚本与纯 CPU 自检套件。

## 常用命令

1. **纯 CPU 三窗口回归自检**
   ```bash
   ./scripts/domain.sh tools/check_model_interpreters.py
   ./scripts/domain.sh tools/check_rag_framework.py
   ./scripts/domain.sh tools/check_large_scale_pipeline.py
   ```
2. **官方 `Qwen3.5-4B + SAM-2.1` 全链路冒烟（Stage 1/2 + 断点续训 + 内部验证）**
   ```bash
   ./scripts/train_qwen35_sam2.sh smoke-official
   ```
3. **正式两阶段单卡训练与验证集复核**
   ```bash
   ./scripts/train_qwen35_sam2.sh stage1
   ./scripts/train_qwen35_sam2.sh stage2 --stage1-checkpoint outputs/qwen35_sam2_stage1/best.pt
   ./scripts/train_qwen35_sam2.sh eval-val --checkpoint outputs/qwen35_sam2_stage2/best.pt
   ```

## 验证范围与边界（2026-12-10）

- 纯 CPU 自检（模型本体 11/11、RAG 9/9、大尺幅 4/4）全部通过，确认零 CUDA 提前初始化、缺失模态严格零残差、`[SEG]` 增量嵌入梯度与同步正常、地理隔离拦截有效且零边缘指标键。
- 本机 RTX 4090 D 已跑通官方 `Qwen3.5-4B` + 官方 `SAM-2.1 Hiera-Base+` 全链路冒烟：Stage 1 峰值显存 **9.25 GB**（loss `2.0643 -> 1.8846`），Stage 2 峰值显存 **10.07 GB**（含 `--resume` 3 步 loss `3.9379 -> 3.2400 -> 2.6982`），`best.pt` 选优与 `--eval-val` 四类内部验证均已验证通过。
- 正式指标仍须完成全量 Stage 1（约 2 小时）与 Stage 2（方案 A 约 12–14 小时）训练并在验证集复核三项门禁后方可标记 `verified`。
