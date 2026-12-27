# 07 GeoHazard Studio 独立标注与知识库软件（v5 现行架构）

[返回百科目录](README.md) · [上一章 · 数据集与 T1～T6 评测](06-datasets-and-evaluation.md) · [Skydive 掩膜核对剧本](playbooks/skydive-mm-mask-review.md)

`apps/geohazard_studio/` 是完全独立运行的离线多源遥感地灾标注、物理统计、v5 文本生成与知识库导出软件，也是**发明专利 2** 的工程载体。它自带独立 Python 3.11 虚拟环境（`.venv`）、前端构建产物、启动脚本、测试套件和本地操作手册（见 [apps/geohazard_studio/README.md](../../apps/geohazard_studio/README.md)），严禁与 `src/xiaomi_lens/` 产生双向代码导入。

## 1. 系统分层与现行代码地图

```text
只读本地影像与清单 -> adapters / source_plan / quality_triage -> SQLite WAL v6 (workspace/database)
                                                                      ↓
浏览器 React SPA <-> FastAPI (routes / v3 / v4) <-> raster_engine / sam2_service / instance_engine / osm_gis_engine
                                                                      ↓
            v5 模态白名单管线 (provider_profiles -> model_requests -> quality_gates -> text_renderer)
                                                                      ↓
            默认只读工作台按需人工修订 -> 知识工坊 (knowledge_pack) -> 五重防泄漏审计与反事实导出 (benchmark_exporter)
```

| 层次与目录 | 核心文件 | 现行职责（截至 2026-12-27 提交 `021503f`） |
| --- | --- | --- |
| API 与存储 | `backend/main.py`、`backend/api/{routes,v3,v4}.py`、`backend/db/__init__.py`、`backend/schemas/__init__.py` | FastAPI 服务与 SPA 静态托管，SQLite WAL 版本 6，带写锁保护、版本并发校验与自动备份升级 |
| 数据接入与工作集 | `core/adapters/`、`source_plan.py`、`intake.py`、`quality_triage.py`、`cohort_planner.py`、`lineage.py`、`benchmark_merger.py` | 支持 GDCLD、mm-dataset、GVLM、通用 GeoTIFF/LabelMe/COCO 只读接入，整目录固定划分、异常隔离分流、按原图配额锁定工作集、工作集回收站与增量合并 |
| 定标物理与掩膜精修 | `raster_engine.py`、`sam2_service.py`、`instance_engine.py`、`mask_quality.py`、`mask_refinement.py`、`refinement_review.py`、`numbering.py`、`osm_gis_engine.py`、`som_renderer.py` | 自动推断 DEM/InSAR 定标模式（`none`、`display_only`、`relative_stretched`、`uncalibrated_signed_float`、`calibrated_physical`），对无单位有符号 InSAR 计算对称掩膜环带对比度（底噪下限 `MAD_SCALE_FLOOR=0.003` 与 `p90` 防漏检）；支持 SAM-2 点框精修、碎块面积过滤、按灾种 `#1` 连续编号及按来源连续核对 |
| v5 文本标注管线 | `provider_profiles.py`、`model_requests.py`、`evidence_schema.py`、`llm_providers.py`、`quality_gates.py`、`text_renderer.py`、`prompt_templates.py`、`annotations.py`、`assessment.py`、`batch_runner.py` | **2026-12-27 重构上线**。移除旧本地双模型文本起草脚本，改用统一 OpenAI-Compatible 客户端（默认百炼 `qwen4-max`，`enable_thinking: false`、`temperature: 0`）、显式防脏读缓存键、8 槽纯视觉填槽（`VisualEvidence`）、4-Gate 门禁与单一事实源双轨确定性渲染 |
| 知识工坊与导出 | `knowledge_importer.py`、`rag_workshop.py`、`knowledge_pack.py`、`leakage_audit.py`、`benchmark_exporter.py` | 离线解析教材图表与规则表，打包相对路径离线知识包；执行五重防泄漏审计；支持零额外 API 成本的反事实模态遮挡派生，硬断言同 `group_id` 不跨划分 |
| React 前端工作台 | `frontend/src/Desk.tsx`、`MultiSourceCanvas.tsx`、`SampleListPane.tsx`、`InstanceListPanel.tsx`、`AnnotationAuditPane.tsx`、`SourceReview.tsx`、`Cohorts.tsx`、`KnowledgeMedia.tsx` 等 | 定位为“自动生成即就绪 + 按需人工修订”。样本库顶部展示文本就绪率、掩膜确认数与需关注冲突告警数；“空间与研判”默认干净只读浏览，点击“人工修订 / 编辑描述”按需改槽位或改字，手改文本自动受防覆盖保护 |

## 2. v5 模态白名单管线核心机制

1. **受限纯视觉输入**。调用视觉大模型时，仅发送单张干净光学图加极细半透明轮廓（不拼图、无网格与编号），模型只填写 8 个纯视觉原子槽位（`VisualEvidence`），物理与空间数值完全由 `raster_engine.py` 与 `osm_gis_engine.py` 确定性计算。
2. **4-Gate 自动化门禁（`quality_gates.py`）**。Gate 1（结构与低清图禁微地貌）、Gate 2（禁词）与 Gate 3（跨模态物理越界）触发硬拦截重跑；Gate 4（光学与形变隐蔽冲突）触发软告警，将高价值隐蔽滑坡与云影样本自动分流至“需关注”队列。
3. **单一事实源双轨渲染（`text_renderer.py`）**。由同一份 `AtomicEvidence` 确定性渲染洁净三段式报告（`T5` 与 `report_3layer`）以及 `T1` 到 `T4`/`T6` 投影（无矢量时 `T3` 标记 `applicable=false` 留空）。
4. **策略角色与跨域隔离**。`landslide4sense` 8-bit 渲染地形标记为 `display_only` 与 `cross_domain_eval_only`，避免误报 `quality_occlusion`，训练导出支持 `exclude_cross_domain=true` 一键排除。

## 3. 常用启动、批跑与验证命令

以下命令均在 `apps/geohazard_studio/` 目录内执行。

```bash
# 启动本地工作台（http://127.0.0.1:8765，API 文档 http://127.0.0.1:8765/docs）
bash scripts/start_studio.sh

# v5 管线 60 条离线物理干跑（不调用 API、不改数据库）
.venv/bin/python -m scripts.run_v5_pipeline --pilot 60 --dry-run

# v5 管线 60 条灰度试跑（需在 .env 配置 DASHSCOPE_API_KEY 且显式允许联网）
STUDIO_OFFLINE=0 .venv/bin/python -m scripts.run_v5_pipeline --pilot 60 --profile bailian_qwen4_max

# 独立隔离、API 注册与内部文档链接校验
.venv/bin/python -m scripts.check_isolation

# 离线单元测试套件
.venv/bin/python -m pytest
```

## 4. 软件内部操作手册与协作剧本

- **逐图掩膜核对剧本**。[用 Skydive 在 GeoHazard Studio 逐张核对滑坡掩膜](playbooks/skydive-mm-mask-review.md)（含 7 组 `mm-dataset` 本地对照图与碎块清理细则）。
- **独立软件自带现行手册（位于 `apps/geohazard_studio/` 内部）**。[软件首页](../../apps/geohazard_studio/README.md) · [操作手册](../../apps/geohazard_studio/docs/guide.md) · [v5 模态白名单管线](../../apps/geohazard_studio/docs/v5-pipeline.md) · [数据与接口](../../apps/geohazard_studio/docs/design.md) · [按来源精修](../../apps/geohazard_studio/docs/mask-refinement.md) · [批量生产](../../apps/geohazard_studio/docs/batch-pipeline.md) · [工作集管理](../../apps/geohazard_studio/docs/cohorts.md) · [知识工坊](../../apps/geohazard_studio/docs/knowledge-v4.md)。
- **历史演进摘要**。V1 至 V4.2 阶段记录与本机 `dev1000` 锁定口径见 [GeoHazard Studio 历史摘要](../archive/studio-history-2026-12.md)。
