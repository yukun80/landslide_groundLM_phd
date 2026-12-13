# 数据与接口

[返回软件首页](../README.md) · [上一节 · 本地模型](local-models.md) · [下一节 · V2 验收](acceptance-report-v2.md)

## 独立结构

```text
本地只读清单与原图 → 适配器 → 统一样本及 SQLite 审核记录
                             ↓
浏览器 ↔ FastAPI ↔ 栅格处理、SAM-2、地图叠加、事实与编号提示图
                             ↓
                模型草稿 → 人工核对 → 规则和案例 → 审计与导出
```

backend/api 管理交互，backend/schemas 定义记录，backend/core 完成处理，frontend/src 提供工作台及四个新增管理页面。生产页面由后端提供。开发时可先启动后端，再运行前端的 npm run dev，代理默认连接 8765 端口。

## 原始数据

- GDCLD 按 jsonl/sample_index_*.jsonl 的 cleaned_image、cleaned_mask、cleaned_valid_mask 配对。
- mm-dataset 按 list_06/train.txt 或 val.txt 的样本名读取 rgb、dem、insar_vel、label 四份同名 TIFF。图层以 RGB 为准，必要时将其他图层最近邻配准。南向朝上的样本统一翻转到北向朝上用于显示，导出记录翻转标志和变换信息。
- GVLM 使用 img1_HR.tif、img2_HR.tif 与 label.tif。默认只读四个 1024×1024 窗口。可在 IMPORT_ROOT 下提供自定义清单，字段 id 为场景目录名，window 按左上列、左上行、宽、高排列。不外挂地形，不把常规雷达图当作形变图。
- 通用格式先设置 IMPORT_ROOT。LabelMe 读取外置图像及多边形、矩形。COCO 支持多边形及压缩和非压缩 RLE。按单类滑坡合并，混有其他类别须先选出目标标注。
- 通用 GeoTIFF 清单使用以下结构。省略辅助图层即可。地理矢量默认 WGS84。可用 paths.mask 代替 geojson，paths.valid 指定有效区，paths.coherent 指定外部二值相干有效区。还可加 IR、MS、SAR、Before。单窗口上限 16777216 像素。

```json
{"samples":[{"id":"event-001","paths":{"RGB":"after.tif","DEM":"height.tif","InSAR":"motion.tif"},"geojson":"landslides.geojson"}]}
```

## 数值与事实

原始浮点路径及统计、可视化、有效区和导出信息分开记录。保留符号和零值，排除文件声明的无效值、非有限值、-9999、-32768 及极端填充值。仅有伪彩图时禁止反算物理量。使用前须确认浮点高程以米为单位、文件已按实际物理数值存储。

形变使用对称色带，地形以 31×31 像素局部均值为参照，派生坡度、坡向及多方向阴影。沿最陡下降方向的像元序列仅供地形参考。道路距离按局部米制投影计算，50 和 100 米条件分割使用严格小于，范围统计包括边界。负形变原值条件仅表示符号，不能据此认定灾害活动性。

## 接口及存储

- POST /api/datasets/import 选择来源和清单。GET /api/samples 接受 page、page_size（1～100，默认 40）、source、split、layer、quality、status、area、q、job 和 sort=risk 或 created。返回 items、total、counts 和 sources，详情另取。
- POST /api/sam2/encode 和 /api/sam2/predict 接收样本 id、像素点 [x,y,0或1] 和矩形 [x1,y1,x2,y2]。返回二值 PNG、轮廓和耗时。内存最多保留两张，磁盘另存可恢复的特征。
- 样本接口 /api/samples/{id} 下提供 view、instances、candidate、mask、audit、osm、vectors、gis、som、refresh、draft 和 review。修改掩码与审核时校验版本。
- 本地模型 POST 接收 prompt 与 image_base64，返回 answers 对象或 text 中的 JSON。五项键为 T1 至 T5，值为字符串。外部服务仅在主动选择后调用。
- GET /api/knowledge 读取两库及报告。POST /api/export 支持 preview、benchmark_v1 和 benchmark_v2。旧 reviewed 请求走 v2 校验。每包保存 benchmark.json、benchmark.jsonl、rules.json、cases.json、leakage_audit.json、manifest.json 和相应视图文件。
- 工作区分为 database、cache、knowledge、annotations、exports、logs。测试用 checks 子目录与主库分开。空间校验比较来源编号、整图指纹、光学指纹、近似图像及地理范围。dHash 至多 2 位、pHash 至多 4 位、范围缓冲 0.002 度或中心距不超过 200 米会告警。只覆盖本次输入和配置的参考清单，不能代替独立区域的时间与地理核验。

## 编辑与一致性

- source_mask_path 只读，缺源标注时可为空。导入时按八连通区域提取，保留孔洞和多块轮廓。minimum_area_px 只过滤初始工作层。working_instances 以像素角点表示，结束点与起点相同。
- 每个实例保存 instance_id、label、source、polygon、bbox、area_px、confidence、replaced_from_raw。按当前灾种对同类实例并集取有效区，单个实例面积相加可能重复。
- POST /api/samples/{id}/instances 带 revision 与 action。可选 append、update、union、subtract、delete、clear、replace、restore、undo、redo。候选限同样本同版。旧 PUT mask 在工作层执行替换或清空。
- 原始快照保存在 revisions 的 -1 版，工作层从 0 版开始。撤销和恢复也产生新版本。对旧库升级时保留可读的原标注和当前修改，旧有 PNG 仍在 annotations。无法证明来源的旧审核需要复核。
- SQLite 采用 WAL 和 15 秒写等待。编辑、版本栈、列表索引及审计同笔提交，旧写入通过 version 拒绝。模型或地图请求不持有长写事务。
- mask_revision_hash 同时包含实例及来源信息。派生内容绑定 based_on_mask_hash 和对应灾种的有效版号，撤销回同一形状也需复核。统计、图、规则、案例及对应 v1 清单在导出时再次核对。
- 前端由 SampleListPane、MultiSourceCanvas、InstanceListPanel、AnnotationAuditPane、BatchJobDrawer 负责相应操作。Desk 协调编辑和刷新。主题变量位于 frontend/src/styles/tokens.css。
- 处理逻辑分别位于 backend/core 的 instance_engine、annotations、batch_runner、llm_providers、model_requests、leakage_audit、lineage 和 benchmark_exporter。数据库入口位于 backend/db。

## V3 增量入口

- backend/api/v3.py 提供 /api/sources 登记、预检和导入，/api/triage 批量处置，/api/hazards 与 /api/templates 维护字典和模板，/api/merge 执行预检或合并。
- core/adapters/generic.py 和 quality_triage.py 负责配对和复核。core/benchmark_merger.py 复用泄漏检查，维护版本索引。详见[动态接入](incremental.md)。
- core/hazard_taxonomy.py 与 prompt_templates.py 维护[灾种和提示词](templates.md)。样本表保留图像主键，hazard_states 保存非当前目标的派生内容。版本 3 迁移不重建旧实例。StudioTools 和 TemplateStudio 提供管理界面。

## V4 增量入口

- backend/api/v4.py 扩展原有路由。原有单批次导出与纯文字卡片仍可使用，旧引用计算时忽略缺省空数组。
- [知识工坊](knowledge-v4.md)由 knowledge_importer 负责目录与表格解析，rag_workshop 管理复核和引用，knowledge_pack 发布可迁移的知识包。前端组件为 KnowledgeMedia。
- [工作集](cohorts.md)由 cohort_planner 生成固定名单，batch_runner 只补缺项，benchmark_exporter 发布，lineage 记录首次银标。前端组件为 Cohorts。
- 首次由 V3 打开时自动将旧库、annotations 和 knowledge 备份到 workspace/backups。数据库保留原样本、操作历史和原始实例快照，刷新列表索引，新增 cohort_plans、cohort_members、silver_lineage 及任务处理结果。已有发布通过本地清单和文件校验后才补入历史。
- 恢复时先停服务，另外保存完整工作区，再将备份中的旧库放进空工作区的 database 并还原对应资料目录。不要将新旧库的日志文件混用。保留外部原始文件和本地配置。
