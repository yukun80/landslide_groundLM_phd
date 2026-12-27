# v5 模态白名单标注管线与 OpenAI 兼容配置

[返回软件首页](../README.md) · [操作手册](guide.md) · [数据与接口](design.md)

2026-12-25，v5 架构完成文本标注管线重构。旧本地双模型文本起草脚本已移除，历史记录在工作台保持只读可查。

## 一、统一 OpenAI-Compatible 客户端

- 配置文件位于 `provider_profiles.example.json`（可在 `workspace/provider_profiles.json` 覆写），默认 `bailian_qwen4_max`（阿里云百炼 `qwen4-max`，强制 `enable_thinking: false`、`temperature: 0`）。
- API 密钥仅通过 `.env` 环境变量（如 `DASHSCOPE_API_KEY`）读取，不入库也不入代码。
- 磁盘缓存键显式包含 `profile_name + model_id + prompt_hash + schema_version + max_image_edge`，避免调整提示词时误读旧缓存。
- 支持发图前按最长边（默认 512px）压缩 JPEG、低清图保持原尺寸、`json_object` 自动降级、RPM 限流与 429/5xx 指数退避重试。

## 二、定标感知物理引擎与对称形变对比

- `raster_engine.py` 为 DEM 与 InSAR 推断 `calibration_mode`：`none` / `display_only` / `relative_stretched` / `uncalibrated_signed_float` / `calibrated_physical`。
- `landslide4sense` 8-bit 渲染地形标记为 `display_only` 且策略角色为 `cross_domain_eval_only`，不再误报 `quality_occlusion`，训练导出支持 `exclude_cross_domain=true` 一键过滤。
- `mm-dataset` 无单位有符号 `float32` 形变采用符号对称的掩膜—环带对比度（含经验底噪下限 `MAD_SCALE_FLOOR=0.003`、局部高分位 `p90` 防复活漏检与贴边自动降级为全图背景），中性记录 `relative_sign`，严禁编造 `mm/yr`。

## 三、单一事实源、4-Gate 与反事实遮挡导出

- VLM 仅接收单张干净光学图 + 极细半透明轮廓（不拼图、无网格与编号），只填写 8 个纯视觉原子槽位（`VisualEvidence`）。
- 4-Gate 区分硬拦截重跑（Gate 1 结构与低清禁微地貌、Gate 2 禁词、Gate 3 跨模态物理越界）与软告警分流（Gate 4 光学—形变隐蔽冲突队列）。
- 渲染器由同一 `AtomicEvidence` 双轨输出洁净三段式（`T5` 与扁平 `report_3layer`）以及 `T1–T4/T6` 投影（无矢量时 `T3` 标 `applicable=false` 留空）；导出器支持零额外 API 成本的反事实模态遮挡派生，并硬断言同 `group_id` 不跨划分。
- 工作台界面定位为“自动生成即就绪 + 按需人工修订”：样本库主看板展示真实文本就绪率与高价值冲突/软告警数，`空间与研判` 默认只读阅读，点“人工修订 / 编辑描述”按需改槽位或改字，不强制逐条人工点审。

## 四、灰度与批跑命令

```bash
# 1. 60 条分层离线物理干跑（不调用 API、不改库）
.venv/bin/python -m scripts.run_v5_pipeline --pilot 60 --dry-run

# 2. 60 条百炼 qwen4-max 灰度试跑（需配置 DASHSCOPE_API_KEY 且 STUDIO_OFFLINE=0）
STUDIO_OFFLINE=0 .venv/bin/python -m scripts.run_v5_pipeline --pilot 60 --profile bailian_qwen4_max

# 3. 抽检达标后一键批跑 695 条并写回数据库（自动跳过已人工 Approved 样本）
STUDIO_OFFLINE=0 .venv/bin/python -m scripts.run_v5_pipeline --pilot 0 --profile bailian_qwen4_max --max-calls 800 --write-db
```
