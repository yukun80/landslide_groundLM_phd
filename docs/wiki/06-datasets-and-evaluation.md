# 06 双核心数据集、外部原始库分层与 T1～T6 评测体系

[返回百科目录](README.md) · [上一章 · 大尺幅由粗到精管线](05-large-scale-coarse-to-fine.md) · [下一章 · GeoHazard Studio（v5）](07-geohazard-studio.md)

本页汇总当前仓库本地落盘数据的真实状态、外部只读原始公开库的四层接入规划、独立真实区域黄金测试集规划以及锁死的 T1～T6 评测口径。后续对比模型与算法设计将围绕新基准重新启动，所有新增数据操作都须遵守本页的隔离与防泄漏约束。

## 1. 本地已落盘数据实盘状态（`datasets/`）

2026-12-10 完成 4 套冗余历史数据集清理（释放约 3.96 GB），2026-12-13 完成双核心集首轮质量筛选与隔离。完整清理与筛选台账见 [本地数据集审计记录](../archive/dataset-audit-2026-12.md)。

| 本地目录 | 实盘状态（截至 2026-12-27） | 定位与保护要求 |
| --- | --- | --- |
| `datasets/landslide_lens_full_positive_v1` | 原 18,987 例经基线 `IoU >= 0.5` 筛选后留存 **10,282 例**（train 8,736 / val 749 / test 797），迁出 **8,705 例** 至 `landslide_lens_full_positive_v1_to_review` | 核心集 1 基线资产，供对照既有 `Xiaomi-Lens-0` 基线 |
| `datasets/formal_benchmark_v2` | 原 200 例评测筛选留存 **74 例**（regular 28 / hidden_conflict 21 / evidence_insufficient 25），迁出 126 例至 `formal_benchmark_v2_to_review`；补充集留存 **120 例**拒答；规则库 28 条，案例库由 57 条更新为 **22 条**，五重防泄漏 `leaks_found == 0` | 核心集 2 开发与内部消融基准 |
| `datasets/GVLM_1.1_8bit` | 1.9 GB，7 景 5376×6144 至 11008×6144 GeoTIFF（Enshi、Longchuan、Mtauchira、Nippes、Saint_Sebastian、TeHaroto、Wuxie） | V2 严格隔离跨域大景测试集。**刻意保持缺 DEM 与 InSAR 原貌**，检验纯光学大景保底与双时相 SAR 并集兼容 |

## 2. 外部只读原始公开库分层（`/home/yukun80/codes/datasets/`）

外部原始目录严禁删除或覆盖修改，按四层角色接入新基准与 V2 训练。

| 分层角色 | 数据集名称 | 规模与模态特征 | 接入前置清洗与风险控制 |
| --- | --- | --- | --- |
| Stage 1 光学形态与负例预热 | `GDCLD` | 高分光学 RGB 切片加有效区掩膜 | 已验证可用，强化纯光学形态保底 |
| Stage 1 光学形态与负例预热 | `LMHLD` | 28,185 例（19,729 / 5,637 / 2,819），4 波段 B/G/R/NIR | 无物理单位标定，仅经归一化接入并筛除空标注与重复图 |
| Stage 1 光学形态与负例预热 | `LandslideBench_agent` | 2,130 例（1,701 / 210 / 219，含 1,819 正掩码） | **高风险预警**：原始 `conversion_summary.json` 报告存在 **311 处跨划分地点重叠**与 1 处标注冲突，接入前必须按空间坐标重做隔离去重 |
| Stage 2 多源物理核心精调 | `multimodal-landslide-dataset` | RGB + DEM + InSAR 编码 5 通道（train 4,395 / val 1,689） | 无物理速率单位，采用符号对称相对形变对比，严禁编造 `mm/yr` |
| Stage 2 多源物理核心精调 | `Sen12Landslides` | 6,671 例 HDF5，双时相 Sentinel-2（10 波段）+ Sentinel-1 升降轨 VV/VH + DEM | 本地唯一兼具真 SAR、DEM 与双时相光学的大规模库；须剔除 35 例报错样本并按 `/channel_valid` 标记有效通道 |
| Stage 2 可选外部扩展 | `Haiti-MM-Landslide`（本地暂无） | 多源地震滑坡公开集 | 如需扩充由人工下载后只读放入外部盘再接入 |
| V2 严格隔离跨域测试 | `Landslide4Sense`（3,799 例，14 波段）与 `GVLM_1.1_8bit`（7 景） | 切片跨域与大景跨域 | **V2 新模型主训严禁混入**。在 Studio v5 中 `Landslide4Sense` 8-bit 渲染地形标记为 `display_only` 与 `cross_domain_eval_only` |
| 语言防遗忘辅助 | `describe_datasets`（`DisasterM3`、`MMRS-1M`、`RSGPT`） | 通用遥感图文问答 | 仅在 LoRA 阶段低比例混入语言分支，严禁进入滑坡分割评测 |

## 3. 独立真实区域黄金测试集规划（待建）

为完整覆盖 T1～T6 与同地点模态递进消融，规划由 `apps/geohazard_studio/` 结合多源栅格、OSM 承灾体矢量、确定性 GIS 统计与人工核验构建 100% 地理与时间隔离的黄金测试集。

- **首发锚点事件**。**2026 年中尼边境“8·26”特大泥石流灾害**（西藏吉隆口岸至尼泊尔拉苏瓦县，含高位冰岩崩源区、22 km 廊道、G216 国道与口岸受灾及临时堰塞湖），用于首发打通 T1～T6 与 `RGB` -> `RGB+DEM` -> `RGB+InSAR+DEM` 同地点递进消融。
- **持续扩充事件池**。国内规划纳入 2025 四川筠连“2·8”滑坡、2025 贵州大方“5·22”滑坡、2026 重庆彭水崩塌；国际规划纳入 2025 瑞士 Blatten 冰岩崩、2026 委内瑞拉强震群发滑坡、2024 印度 Wayanad 滑坡与 2024 巴新 Enga 滑坡。
- **反事实多模态视图与两类拒答**。Studio 导出器支持在零额外 API 成本下对同一样本做反事实模态遮挡派生，自动生成不同模态子集视图及对应的 `modality_overreach` 拒答标准测试题，并硬断言同一 `group_id` 不跨训练/验证/测试划分。

## 4. T1～T6 评测口径与日常回归检查命令

评测红线锁死如下。分割严格仅用分场景 `mIoU`、`F1`、`cIoU`，严禁引入任何边缘检测定量指标；拒答分 `quality_occlusion` 与 `modality_overreach` 两类统计 `Abstention F1`；问答统计 `QA Accuracy` 与 `Atomic Fact P/R`；报告评估物理一致性与清单式评审；大景评估纯光学与多源双场景的总耗时/加速比、隐蔽滑坡召回率及整景 `mIoU / F1`。

### 日常纯 CPU 回归与文档校验命令

以下检查与正式评测严格分开，修改对应模块后在仓库根目录运行。

```bash
# 全仓文档、链接、受保护基线哈希与防回流校验
python3 tools/check_docs.py
python3 .learning-work/check_static.py

# 核心算法三线纯 CPU 自检
bash -n scripts/train_qwen35_sam2.sh
bash scripts/domain.sh tools/check_model_interpreters.py
bash scripts/domain.sh tools/check_rag_framework.py
bash scripts/domain.sh tools/check_large_scale_pipeline.py

# 空间防泄漏核查（按实际隔离副本替换路径与独立输出）
bash scripts/domain.sh tools/check_spatial_leakage.py \
  --benchmark datasets/formal_benchmark_v2/benchmark.json \
  --cases datasets/formal_benchmark_v2/rag/cases.json

# 独立标注软件隔离与内部链接检查
(cd apps/geohazard_studio && .venv/bin/python -m scripts.check_isolation)
```

- **验证边界说明**。旧版检查脚本对 `GVLM` 的兼容项单列为 `--gvlm-compat`，不进入新训练和示例。`tools/calibrate_benchmark_gemini4.py --validate` 仅适用于旧版基准副本，Studio 新发布包自带清单校验信息。当前所有小样本和单元测试均不能替代独立真实区域黄金测试集的最终假设判定。
