# 04 创新点二：模态感知自校准 RAG 与观测隔离

[返回百科目录](README.md) · [上一章 · 任意模态模型与训练](03-anymod-model-and-training.md) · [下一章 · 大尺幅由粗到精管线](05-large-scale-coarse-to-fine.md)

创新点二位于 `src/xiaomi_lens/rag/`，全程保持**零 `torch`、零模型张量耦合**，所有逻辑均可在纯 CPU 环境下独立运行与测试。它在不改写底层神经网络结构的前提下，完成三件事：把多源原始观测与可视化显示彻底分离、保证训练与评测零空间泄漏、以及按当前实际可用模态动态路由地学规则与案例并执行两类分层拒答。

## 1. 模块布局与职责拆解

2026-12-25 提交 `aee42be` 补齐了跨训练、检索和大图共享的观测与快照层。现行 7 个模块如下。

| 模块文件 | 核心入口 | 职责说明 |
| --- | --- | --- |
| [snapshots.py](../../src/xiaomi_lens/rag/snapshots.py) | `discover`、`snapshot_layers`、`choose`、`read_release`、`verify_files` | 仅从 Studio 已发布清单或本机只读接口取数，区分正式审核发布与只读预览，校验文件完整性并确保预测输入不携带标准标注 |
| [observations.py](../../src/xiaomi_lens/rag/observations.py) | `observe`、`align`、`read_layer`、`optical_view`、`Layer` | 建立单窗口的有效区、量纲、覆盖率与可答范围，把原始物理浮点值与视觉显示图严格分离，并将有效数据和有效区对齐到光学网格 |
| [isolation.py](../../src/xiaomi_lens/rag/isolation.py) | `ExclusionIndex`、`preference_pairs`、`identities` | 统一管理训练、内部验证、检索案例、固定演示池和程序化偏好对的防泄漏账本，按来源、整图 SHA-256、光学 SHA-256、近似图像感知哈希和空间足迹交叉排重 |
| [knowledge.py](../../src/xiaomi_lens/rag/knowledge.py) | `load_pack` | 读取并校验 Studio 发布的离线知识包，核对父项、图表附件、页码出处、适用灾种与隔离范围，损坏包立即停止加载 |
| [rule_store.py](../../src/xiaomi_lens/rag/rule_store.py) | `RuleCard`、`RuleStore.from_json`、`RuleStore.retrieve` | 加载地学规则卡片（`rules.json`），按 `required_modalities` 与物理条件做确定性条件触发检索 |
| [case_store.py](../../src/xiaomi_lens/rag/case_store.py) | `CasePrototype`、`extract_physical_vector`、`extract_visual_descriptor` | 加载典型案例原型库（`cases.json`，涵盖正例、强混淆负例与拒答原型），计算轻量化物理和视觉特征向量并执行防泄漏守卫 |
| [retriever.py](../../src/xiaomi_lens/rag/retriever.py) | `BimodalRetriever.retrieve`、`is_evidence_insufficient_stats`、`RetrievalResult` | 检索总控。先排除当前观测不支持的知识条目，再执行拒答硬门控，并按初判不确定性或冲突选择是否触发相似案例检索 |

## 2. 模态感知路由与两类分层拒答机制

- **先过滤、再排序**。检索前先比对当前窗口的 `available_modalities` 与每条规则/案例的 `required_modalities`。例如纯光学输入只路由 `["RGB"]` 知识，不会把需要 InSAR 或 DEM 的规则送进提示词。缺少适用依据的条目直接跳过。
- **两类分层拒答（`abstention_type`）**。
  1. **`quality_occlusion`（质量或遮挡型拒答）**。当光学重度云雾遮挡、全通道有效覆盖过低或雷达严重失相干并命中硬拒答条件时激活硬门控，拒绝强行给出滑坡判别。
  2. **`modality_overreach`（缺模态越界型拒答）**。当输入仅含光学（清晰可见）而缺少 InSAR 或 DEM，但提示词追问形变活动性、毫米级年速率或精确坡度时，不把清晰光学图误标为质量遮挡，而是诚实拒答超出观测模态的问题并指明缺失图层。
- **无标定物理值红线**。当本地多模态 HDF5 的 InSAR 通道仅为 0 到 255 编码或无单位相对值时，物理摘要与规则只表述相对偏移、有效覆盖率和噪点代理，严禁编造 `mm/yr` 绝对速率。相似案例也不能替代现场量测。

## 3. 兼容消融入口与验证命令

仓库保留了旧版缓存推理与 5 组消融脚本（[infer_rag.py](../../infer_rag.py)、[configs/rag_ablation.yaml](../../configs/rag_ablation.yaml) 与 [tools/analyze_rag_ablation.py](../../tools/analyze_rag_ablation.py)），预设包含 `baseline0`、`baseline0_native`、`baseline1`、`exp_a`、`exp_b` 与 `full`，默认检索超参为 `top_k_rules: 3`、`top_k_cases: 2`、`weight_phys: 0.55`、`weight_vis: 0.45`。仅按编号回放旧结果可能沿用旧观测，不应用于评价新版统一路径。

```bash
# 1. 纯 CPU 零耦合、模态过滤、拒答门控与知识包自检
bash scripts/domain.sh tools/check_rag_framework.py

# 2. 五重空间防泄漏审计（指定隔离副本路径与独立输出）
bash scripts/domain.sh tools/check_spatial_leakage.py \
  --benchmark datasets/formal_benchmark_v2/benchmark.json \
  --cases datasets/formal_benchmark_v2/rag/cases.json

# 3. 兼容旧版单样本多源推理与纯读缓存重评（不占显存）
bash scripts/domain.sh infer_rag.py --config configs/rag_ablation.yaml --preset full \
  --images insar.png dem.png rgb.png --raw-h5 sample.h5 --output outputs/smoke_single
bash scripts/domain.sh eval/domain.py \
  --rag-cache outputs/exp_formal_rag/full_preds.jsonl \
  --benchmark datasets/formal_benchmark_v2/benchmark.json \
  --output outputs/exp_formal_rag/full_summary.json
```

## 4. 已验证范围与待补证据

- **已验证项**。纯 CPU 9 项 RAG 自检通过，覆盖先过滤后排序、合成图表与规则加载、冲突和缺观测处理、无知识库优雅退化以及零 `torch` 导入隔离。
- **待补证据**。正式离线知识包发布、冲突触发阈值校准、人工专家抽检及新基准上的全量消融比较将在新基准构建完成后执行。
