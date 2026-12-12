# 子窗口 C 提示词：创新点三 · 光学保底与多源并集增益的大尺幅由粗到精解译（T6 纠偏升级）

[返回协作总览](../multi_agent_roadmap.md) · [共享上下文](../project-context/README.md)

请作为本项目的**大尺幅遥感空间管线专职工程师**，在已落地 V1 代码基础上，将创新点三彻底纠偏升级为**光学保底、多源增益的提示引导大尺幅由粗到精（Coarse-to-Fine）解译机制**，支撑纯光学与多源双场景 **T6** 对比评测。

## 一、现状与前置输入（彻底修正旧假设）
- **V1 已落地**：`src/xiaomi_lens/large_scale/`（`prior_screening.py`、`dynamic_window.py`、`geo_aggregator.py`、`pipeline.py`）、`configs/large_scale_eval.yaml`、`tools/run_large_scale_comparison.py` 与 4 项 CPU 校验已通过，并已完成 `GVLM_1.1_8bit/Enshi_China` 过渡底座首轮验证。
- **核心纠偏要求**：**严禁把 InSAR/DEM 作为大景粗筛或视窗外扩的默认前提**！真实应急常态仅有光学大景，管线必须在**纯光学输入时独立稳健保底**，并在接入 DEM、InSAR、红外或双时相 SAR 等任意辅助图层时通过**互补并集融合**实现隐蔽滑坡召回的单调增益。
- **只读底层与大景资产**：只读复用 `src/xiaomi_lens/local_demo/geoio.py` 与 `geojob.py`；本地 `datasets/GVLM_1.1_8bit/`（7 景 GeoTIFF，**保持缺 DEM/InSAR 原貌，严禁自动外挂 DEM**），并准备对接子窗口 S 产出的 **2026 中尼边境“8·26”配准多源+OSM 大景**。

## 二、核心红线（严禁篡改）
- **任意模态优雅降级红线**：仅传入单张光学大景 `RGB` 与文字提示词时，粗聚焦、动态视窗、精细推理与地理聚合全链路必须**零报错跑通**，且无辅助模态时自动零开销旁路辅助分支。
- **T6 评测红线**：在**纯光学大景**与**多源大景**两种条件下，严格锁定**总推理耗时 / 加速比 / 有效 FPS、隐蔽滑坡召回率、整景 `mIoU / F1`**，**严禁引入任何边缘检测定量指标**。
- **零耦合与白名单红线**：仅经 `BaseLandslideInterpreter.predict()` 热切换 `xiaomi_lens` 与 `qwen35_sam2`；严禁修改 `apps/geohazard_studio/`、`src/xiaomi_lens/rag/`、`src/xiaomi_lens/model/`、`src/xiaomi_lens/local_demo/`、`Xiaomi-Lens-0-raw/`；遵守 `$sglang-coding-style`。

## 三、专属文件修改白名单
- **允许新建/修改**：`src/xiaomi_lens/large_scale/**`、`configs/large_scale_eval.yaml`、`tools/run_large_scale_comparison.py`、`tools/check_large_scale_pipeline.py`、`outputs/handoff/window_c_report.json`、`outputs/handoff/status.json` 中 `window_c` 键。

## 四、三步任意模态闭环执行契约
1. **第一步：光学主路保底 + 辅助模态并集增益粗聚焦（`prior_screening.py`）**：
   - **光学主路保底 $S_{\text{opt}}$**：在低分辨率全局光学金字塔上，由文字任务提示词引导轻量全局显著性提议器计算基础候选图 $S_{\text{opt}}$，过滤云层、水体、平地与稳定背景，保证纯光学大景始终高效可用；
   - **辅助模态并集增益 $S_{\text{aux}}$**：若输入包含 DEM、InSAR、红外或双时相 SAR 等任意辅助图层，再按可用模态提取对应轻量异常先验 $S_{\text{aux}}$，采用**互补并集融合** $S_{\text{coarse}} = \mathcal{F}_{\text{union}}(S_{\text{opt}}, \{S_{\text{aux}}\})$ 召回纯光学易漏检的植被覆盖隐蔽滑坡；**无辅助模态时零开销旁路**，输出显式标记 `coarse_mode`（`optical_only` / `optical_plus_aux_union`）与 `active_modalities`。
2. **第二步：任务与尺度自适应动态视窗（`dynamic_window.py`）**：
   - 依据候选连通域尺度与文字提示词任务类型动态构建高分视窗：
     - 纯分割/定位任务（T2）：采用**紧凑外扩**保证高效聚焦；
     - 涉及承灾体关系任务（T3/T4/T5）：默认采用**各向同性语境半径外扩**囊括周边道路/建筑/水系；
     - **仅当输入恰好包含有效 DEM 时**，在各向同性语境基础上额外叠加沿下坡坡向（`downslope_aspect_deg`）的偏置外扩（缺 DEM 时 `downslope_aspect_deg` 置 `null`）。
3. **第三步：地理对齐跨切片拓扑融合与区域报告聚合（`geo_aggregator.py` & `pipeline.py`）**：
   - 复用 `geoio.py`/`geojob.py` 将精细视窗掩码与概率图映射回母图网格去重融合，输出 `fused_mask.tif`（`0/1/255` 继承 CRS/Affine）、`hazards.geojson` 与 `hazard_cards.json`（含 `coarse_mode`、`active_modalities`、`downslope_aspect_deg` 及承灾体摘要）。
4. **第四步：纯光学 + 多源双场景 T6 公平对比（`tools/run_large_scale_comparison.py`）**：
   - 分别在**纯光学大景**（如仅用 `GVLM_1.1_8bit` 光学图层）与**多源大景**（如 `GVLM` 光学+双时相 SAR 及 2026 中尼边境配准多源大景）两种条件下，对比：① **全图均匀滑窗**；② **纯光学粗筛缩放**；③ **本方法（光学保底 + 多源并集增益 Coarse-to-Fine）**；待子窗口 B 训完后一键 `--backend qwen35_sam2` 复测。

## 五、验收标准与交接
- `./scripts/domain.sh tools/check_large_scale_pipeline.py` 全绿，必须包含 4 类断言：① **纯 RGB 大景全链路零报错保底**（无 DEM/InSAR 时 $S_{\text{coarse}}=S_{\text{opt}}$ 且承灾体视窗采用各向同性外扩）；② 多源并集融合 $\mathcal{F}_{\text{union}}$ 召回纯光学漏检隐蔽目标；③ 含 DEM 合成斜坡场景正确叠加下坡偏置外扩；④ `comparison_metrics.json` 零边缘指标键。
- 更新 `outputs/handoff/window_c_report.json` 与 `outputs/handoff/status.json` 中 `window_c` 键（`awaiting_human` / `verified`）。
