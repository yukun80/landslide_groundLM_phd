# 本地历史数据集质量审计与清理记录

[返回共享上下文](README.md) · [数据治理原则](03-dataset-policy.md) · [未处理原始数据路线图](raw-datasets-roadmap.md)

> **执行状态（2026-12-10）**：4 套历史尝试数据集已按审批表完成跨目录解耦、历史证据归档与安全清理，累计释放空间约 **3.96 GB**；本地 `datasets/` 已收敛为双核心集 + 大尺幅实景终态，外部原始数据完全保留。

## 一、本地数据集全量审计与处置结果表

| 目录路径 | 磁盘与规模 | 来源与内容 | 质量评估 | 最终状态与去向 |
|---|---|---|---|---|
| `datasets/landslide_lens_full_positive_v1` | 全量 18,987 例（15,347 / 1,512 / 2,128） | GDCLD + L4S + 多模态滑坡完整正样本与合并文字 | 高质量核心 | **保留为核心集 1** |
| `datasets/formal_benchmark_v2` | ~267 MB；200 评测 + 300 负/拒答 SFT + 28 规则 + 57 案例 | 四场景三区域校准基准、双知识库与零泄漏审计 | 高质量核心（五重防泄漏 `leaks=0`） | **保留为核心集 2**（已接收原试点 5 例拒答样本） |
| `datasets/GVLM_1.1_8bit` | 1.9 GB；7 景大尺幅 GeoTIFF | 双时相 HR/MS/SAR 与标签，**保持缺 DEM/InSAR** | 原始大尺幅评测源 | **保留（大尺幅原始场景，检验缺失模态兼容）** |
| `datasets/pilot30_multisource` | 原 2.3 MB；30 例草稿 | 早期自动构造试点草稿，零引用 | 冗余低质 | **已清理（2026-12-10）** |
| `datasets/pilot_benchmark_gemini4` | 原 7.8 MB；40 例旧试点 | 全量 40 例已并入核心集 2 | 已被核心集 2 替代 | **已解耦并清理（2026-12-10）** |
| `datasets/landslide_benchmark_500` | 原 551 MB；500 例正样本 | 样本及同组已全量吸收进核心集 1 `test` | 已被核心集 1 吸收 | **已清理（2026-12-10）** |
| `datasets/landslide_lens_positive_v1` | 原 3.4 GB；1,000 例小集 | 999 条有效样本与文字已复用入核心集 1 | 已被核心集 1 吸收 | **已归档证据并清理（2026-12-10）** |

## 二、本次清理同步完成的解耦与归档事项

1. **旧试点 5 例拒答样本迁入核心集 2**：
   - 已将 `abstain_01`～`abstain_05` 实体目录拷入 `datasets/formal_benchmark_v2/samples/`，并重写 `benchmark.json` 与 `formal_candidates.jsonl` 中全部 30 处路径，复核 200 例文件零缺失。
   - 已将 `configs/rag_ablation.yaml`、`tools/analyze_rag_ablation.py` 默认路径切至 `formal_benchmark_v2`，并从 `configs/qwen35_sam2_stage1.yaml` / `stage2.yaml` 移除已废弃的旧试点禁止路径。
2. **历史描述复查证据原样归档**：
   - 已将原 `landslide_lens_positive_v1/description_v2/` 下 3 份 JSON 核对报告（共 2.6 KB）原样归档至 `outputs/description-v2-archive/`，同步更新 [revision-results.md](../description-v2/revision-results.md) 链接。
   - 已将 `examples/domain_predict.sh` 示例图路径切换至 `datasets/landslide_lens_full_positive_v1/samples/multimodal_landslide_sic_003370/`。
3. **历史构建脚本退役说明**：
   - `src/xiaomi_lens/full_dataset/common.py` 中用于 2026-11 构建期核对旧快照的 `check_protection` 随核心集 1 定稿自然退役；所有活跃训练、推理、评测、本地演示页与三大创新点管线均零依赖且全部通过回归自检。

外部未处理原始数据（`/home/yukun80/codes/datasets/`）严禁删除，接入规划见 [未处理原始数据路线图](raw-datasets-roadmap.md)。
