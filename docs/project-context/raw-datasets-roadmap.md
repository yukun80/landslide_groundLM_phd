# 未处理原始数据盘点与分层接入路线图

[返回共享上下文](README.md) · [数据治理与分层原则](03-dataset-policy.md) · [本地历史数据集清理记录](dataset-audit.md)

> **保护红线**：`/home/yukun80/codes/datasets/` 下全部原始数据保持**只读不清理**；本地 `datasets/GVLM_1.1_8bit/` 保持**地形数据缺失原貌**，作为跨域纯光学保底与缺地形兼容测试资产。

## 一、外部原始数据实盘盘点（`/home/yukun80/codes/datasets/`）

### 1. 已在 V1 全量集使用的公开源（只读溯源）

| 目录名 | 模态与结构 | V2 分层定位 |
|---|---|---|
| `GDCLD` | 光学 RGB 切片 + cleaned/hdf5/jsonl | **Stage 1 光学形态保底预热** |
| `multimodal-landslide-dataset` | RGB + DEM + InSAR 编码 5 通道（train 4,395 / val 1,689） | **Stage 2 多源精调 + Random Modality Dropout**（含负/拒答池） |
| `landslide4sense` | Sentinel-2 14 波段（3,799 例） | **V2 严格隔离跨域测试集**（仅 V1 老基线含其训练集） |

### 2. 本地尚未纳入主训的原始数据与外部待补源

| 接入分层 | 目录名 | 规模与模态特征 | 科研价值与前置风险控制 |
|---|---|---|---|
| **Stage 2 核心多源（P0）** | `Sen12Landslides` | 6,671 例已转 HDF5（选定 6,706 例）；**双时相 Sentinel-2（10 波段）+ Sentinel-1 升降轨 VV/VH + DEM** | 本地唯一兼具真 SAR、DEM 与双时相光学的大规模滑坡库；最适合训练模态令牌化门控 $g_m\in[0,1]$ 与随机模态丢弃泛化。须剔除 35 例报错样本并按 `/channel_valid` 标记可用通道 |
| **Stage 1 光学预热（P1）** | `LMHLD` | **28,185 例**（19,729 / 5,637 / 2,819）；4 波段 B/G/R/NIR | 扩充纯光学+红外形态多样性与负样本判别；无物理单位标定，仅经归一化接入并筛除空标注/重复图 |
| **Stage 1 光学预热（P1，须重划）** | `LandslideBench_agent` | 2,130 例（1,701 / 210 / 219，含 1,819 正掩码）；RGB + `qwen3vl_landslide_*.jsonl` | **高风险预警**：原始 `conversion_summary.json` 报告存在 **311 处跨划分地点重叠**与 1 处标注冲突；接入前必须按空间坐标重做隔离去重 |
| **Stage 2 可选外部扩展** | *`Haiti-MM-Landslide`*（**本地暂无**） | 多源地震滑坡公开集 | 待后续如需扩充多源灾害类型时由人工外部下载并只读放入 `/home/yukun80/codes/datasets/`，再按统一 Schema 接入 |
| **Stage 2 语言防遗忘（P2）** | `describe_datasets` | `DisasterM3`、`MMRS-1M`、`RSGPT` 通用遥感图文/问答库 | Stage 2 LoRA 联合微调中低比例混入以防通用遥感语言遗忘；仅用于图文问答分支，严禁混入滑坡分割评测 |

## 二、`GVLM_1.1_8bit` 跨域大景与任意模态评测约定

- `datasets/GVLM_1.1_8bit/`（7 景 5376×6144 至 11008×6144 GeoTIFF，缺 DEM/InSAR）与 `Landslide4Sense` 一并作为 **V2 严格隔离跨域测试集**，严禁混入主训练。
- 该目录刻意保持地形缺失原貌，用于检验 T6 **纯光学大景保底**（仅用灾后光学 $S_{\text{opt}}$ + 各向同性语境外扩）以及接入双时相 SAR 时的**辅助并集增益**（$\mathcal{F}_{\text{union}}(S_{\text{opt}}, S_{\text{SAR}})$）；含完整配准 DEM/InSAR + OSM 承灾体的多源 T6 与同地点模态递进评测由自建真实区域黄金测试集（首发 2026 中尼边境“8·26”泥石流）承担。
