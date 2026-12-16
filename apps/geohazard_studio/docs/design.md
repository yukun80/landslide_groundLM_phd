# GeoHazard Studio V1.0 数据与接口

[返回软件首页](../README.md) · [上一节 · 本地模型](local-models.md) · [下一节 · V2 验收](acceptance-report-v2.md)

## 图内编号与稳定引用

- 同一张图上，编辑、撤销、精修缓存和采纳都用 working_instances 的 instance_id。新增和替换从历史最大值之后分配。旧库没有上限记录时，仅在该图首次追加或替换时查其历史。原版本、历史快照、几何摘要均不改写。
- numbering.py 按当前实例列表和灾种生成显示号，单图详情返回 instance_labels 与 label_points。画布和编号图用同一块多边形内部的点。请求 gis 和 som 可带 v 和 hazard，旧版本或错灾种须重载。
- 旧库未标明编号方式时，按每个灾种已有的文字有效性保留旧号。普通刷新不会转换有效图文。observations 的 renumber=true 只允许可写且确有跳号的旧记录。切换不改掩膜、不重置掩膜确认，旧文字和案例须复核。
- 文字保存时用 answer_numbers 保存当时序号与实例的对应。沿用过期原文时，明确引用的号码要在当前图上存在，人工核对后再传 confirmed_numbers=true。历史样本没有可靠记录时不反推旧号。
- 对外的实例文件、统计、条件分割、精修确认清单均使用本灾种图上号码。instance_numbering 记录本版图上号码到内部编号的对应，审计记录保留当时选择。案例和版本化导出均复核编号。[实测记录](acceptance-numbering.md)

## 独立结构

```text
本地只读清单与原图 → 适配器 → 统一样本及 SQLite 审核记录
                             ↓
浏览器 ↔ FastAPI ↔ 栅格处理、SAM-2、地图叠加、事实与编号提示图
                             ↓
                模型草稿 → 人工核对 → 规则和案例 → 审计与导出
```

backend/api 管理交互，backend/schemas 定义记录，backend/core 完成处理，frontend/src 提供工作台及四个新增管理页面。生产页面由后端提供。开发时可先启动后端，再运行前端的 npm run dev，代理默认连接 8765 端口。

## 登记导入

- [导入向导](imports.md)由 ImportDialog、SourceImport 和 Sources 共用选项、预检结果和范围控件。BatchJobDrawer 共用选项和来源摘要，JobProgress 区分入库与标注。GET /api/sources 每次打开向导时重新读取，登记编号与内置格式独立。
- POST /api/sources/preview 预检表单。POST /api/sources/{id}/preview 预检已登记配置。POST /api/sources/{id}/import 支持 offset、count、minimum_area_px、all_items 和 preview_key。保留原同步响应 added、total、ids，额外返回任务编号和统计。后台返回 job、background，按 /api/jobs/{job} 查看。
- source_plan.prepare 在内存中匹配清单、分配整目录和计算预检摘要。source_assignments 在 V4 的数据库中按需新增，不重写旧记录。规范化原图路径作为归属键，任务及新归属在一个事务内保存。批次保存目录配置、每项相对路径、划分和历史待审信息。
- /api/samples 可叠加 job 和 quality=historical。/api/jobs?annotations_only=true 只列标注任务。导出 split_distribution 和 split_percent 均按不同原图计数。批次结果的隔离数为查询时状态。
- 只有明确选择从头划分的已登记目录，才会在检查该目录时略过原训练清单中能按原图绝对路径确认属于该次重划的记录。当前库、参考集、补充清单与案例检查保留。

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

- POST /api/datasets/import 必须指定 source，首轮 demo 仅限独立测试区。GET /api/samples 接受 page、page_size（1～500，旧请求默认 40，页面初次 100）、source、split、layer、quality、status、area、q、job 和 sort=risk 或 created。返回 items、total、counts 和 sources。按登记标识筛选传 source_key，使用 source_groups 的 key。旧来源回退到来源名，详情另取。
- POST /api/sam2/encode 和 /api/sam2/predict 接收样本 id、像素点 [x,y,0或1] 和矩形 [x1,y1,x2,y2]。返回二值 PNG、轮廓和耗时。内存最多保留两张，磁盘另存可恢复的特征。
- 样本接口 /api/samples/{id} 下提供 view、instances、candidate、mask、audit、osm、vectors、gis、som、refresh、draft 和 review。修改掩码与审核时校验版本。
- [精修与确认](mask-refinement.md)复用任务队列。GET /api/samples/{id}/refinement 获取已生成的建议，POST 同地址可精修整图或指定实例。POST /api/samples/{id}/confirm-mask 校验图像版本、掩膜修订号、建议摘要、选中编号，人工写入缺省署名为本机用户。掩膜建议与原有点框候选分开保存，确认结果进入样本、审计和导出记录。
- 精修接口第 4 版。POST /api/mask-queue 按样本库的范围和排序返回编号和掩膜状态，浏览时以原顺序和当前范围的交集为准。来源单图确认绑定 preview_key、原范围和逐图凭据，允许先编辑再按最新保存版本确认。写入时复核成员与划分。重试同一 operation_id 和相同决定只回读匹配的最后一次确认。
- 跨天核对没有计时截止。后台只保留最近访问的 12 份预检和 12 份汇总。浏览器仅在当前页面持有带签名的压缩摘要，不保存像素或轮廓。临时预检缺失返回 410，页面合并并发恢复请求，向 POST /api/refinements/{token}/resume 交回原摘要和页面条件，再重试原操作。真实冲突不会触发自动恢复。
- 汇总提交携带原 ticket 和签名摘要。已建任务直接回读，首次创建校验原范围，运行时逐图比对版本和建议。签名只用于确认名单未被替换，不能免除现状检查。工作区首次预检会在 database 下生成 .review-key，勿分享或移除。丢失后需重新预检，已保存的标注和任务不依赖此文件。
- 当页保留传 keep_ids 和 page_key，采用传 ids，互斥且限本页。跨页 all_eligible 只取筛选内可采用项。保留写确认记录，不生成掩膜版本。POST /api/samples/{id}/withdraw-keep 按 version、最近操作和文件核对，撤回确认不撤销边界。
- 按来源预检复用 /api/jobs/preview。POST /api/refinements/{token}/page 按分类、风险和暂跳名单返回顺序与当页凭据。原 GET /api/refinements/{token} 仍可分页取摘要。GET /api/refinements/{token}/{sid}/image 按需取缩略图或局部图。POST /api/refinements/{token}/summary 固定选择。POST /api/refinements/confirm 只接收这份汇总的凭据，逐图走原确认流程，成功明细与标注同次写入。撤销前匹配提交后的版本。
- POST /api/samples/{id}/observations 只更新所选灾种的观测和编号图。相同结果重复核查不改记录。依据改变会保留旧答案和复核提示。refresh 和 draft 保留原文字能力。
- [本地联合研判](local-models.md)复用工作集、队列和审核版本。POST /api/jobs/preview 只读统计。POST /api/jobs 接受同一配方。批量研判按基础草稿、独立观察两阶段及综合四步保存。原图与灾种分别检查当前依据，跳过中途变化的记录。
- POST /api/samples/{sid}/refresh 可生成单例建议。POST /api/samples/{sid}/adopt 按版本显式采用。POST /api/samples/{sid}/recheck 需指定 version，只允许将过期的人工文字校对为当前修订稿。两者均不授予通过状态。GET /api/samples 支持 drafting 筛选。旧记录没有文字来源标记时按历史审核保守处理，不批量回写原库。
- 单张和两种批量流程在请求前与落库前核对人工状态，写入时再比对版本。遇到人工保存、证据或来源变化，旧结果不能覆盖新内容。旧模型配方仍可查询，禁止新建、续跑和重试。
- GET /api/knowledge 读取两库及报告。POST /api/export 支持 preview、benchmark_v1 和 benchmark_v2。旧 reviewed 请求走 v2 校验。每包保存 benchmark.json、benchmark.jsonl、rules.json、cases.json、leakage_audit.json、manifest.json 和相应视图文件。validity_sources 记录额外有效区引用。用 python -m scripts.verify_export 加压缩包路径可在原图可读时核对来源窗口、有效区与可用的物理统计。
- 工作区分为 database、cache、knowledge、annotations、exports、logs。测试用 checks 子目录与主库分开。空间校验比较来源编号、整图指纹、光学指纹、近似图像及地理范围。dHash 至多 2 位、pHash 至多 4 位、范围缓冲 0.002 度或中心距不超过 200 米会告警。只覆盖本次输入和配置的参考清单，不能代替独立区域的时间与地理核验。

## 编辑与一致性

- source_mask_path 只读，缺源标注时可为空。导入时按八连通区域提取，保留孔洞和多块轮廓。minimum_area_px 只过滤初始工作层。working_instances 以像素角点表示，结束点与起点相同。
- 每个实例保存 instance_id、label、source、polygon、bbox、area_px、confidence、replaced_from_raw。按当前灾种对同类实例并集取有效区，单个实例面积相加可能重复。
- POST /api/samples/{id}/instances 带 revision 与 action。可选 append、update、union、subtract、delete、delete_many、clear、replace、restore、undo、redo。候选限同样本同版。旧 PUT mask 在工作层执行替换或清空。
- 新版点框 POST /api/sam2/predict 另传 version、revision、fragment_min_area_px。工作台按图像像素数乘 100 / 1024²，四舍五入，限制到 2–100。关闭时传 1。按有效区内八连通的前景像素计数，保留达到门槛或含前景点的区域。原始候选始终可用于补充和扣减。
- 变更门槛通过 POST /api/samples/{id}/candidate/preview 回传 candidate、version、revision、fragment_min_area_px，重新计算预览。append 和 replace 提交同一候选、门槛和 preview_hash，服务端重算并拒绝内容不符或全空的结果。旧调用不带过滤参数时按旧规则处理旧候选。
- delete_many 提交 instance_ids，逐一核对内部编号，整组只写一个版本。与新候选采用共用来源、版本、任务和审核保护。记录实际受影响灾种、删除前的图上号码、面积或过滤统计。普通点选、隐藏和排序不参与决定。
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
- [工作集](cohorts.md)由 cohort_planner 生成固定名单，batch_runner 只补缺项，benchmark_exporter 发布，lineage 记录首次银标。前端组件为 Cohorts 和 CohortLibrary。
- 首次由 V3 打开时自动将旧库、annotations 和 knowledge 备份到 workspace/backups。数据库保留原样本、操作历史和原始实例快照，刷新列表索引，新增 cohort_plans、cohort_members、silver_lineage 及任务处理结果。已有发布通过本地清单和文件校验后才补入历史。
- 恢复时先停服务，另外保存完整工作区，再将备份中的旧库放进空工作区的 database 并还原对应资料目录。不要将新旧库的日志文件混用。保留外部原始文件和本地配置。

## 工作集回收站

- 启动脚本调用 scripts/start_studio.py。先占用本机端口并独占当前工作区的 jobs/studio.lock，再按需构建页面、启动服务。锁随进程退出而释放，无需手动删除文件。独立测试区可使用其他端口。
- GET /api/settings 返回 cohort_api_version。当前版本为 2，覆盖名单创建时间、草稿数、修订号、删除预览及回收站。页面只按此值判断兼容性，升级不兼容的工作集接口时同步修改服务与页面的约定及对应测试。入口页、设置与工作集响应均禁止缓存。
- 页面打开、重新联网或回到标签页时检查版本。版本不符时保留名单和输入，停用回收站及依赖工作集的操作。工作集写入前再次核对。失败时只在当前页面显示提示，只有创建、删除或恢复成功才通知其他页面更新。
- 数据库版本 6。从版本 5 升级时在 workspace/backups/before-v6-* 自动留档，仅更新列表摘要。更早版本沿用 before-v5-* 留档。cohort_plans 保留原编号和抽样配方，deleted_at 为空时名称唯一。cohort_events 按名单和变更次数保存操作、时间和名称。cohort_members 始终保留。
- GET /api/cohorts 只返回可用名单。GET /api/cohorts/trash 返回回收站摘要。GET /api/cohorts/{id}/delete-preview 返回草稿与核验数量、直接关联任务和引用关系。调用 DELETE /api/cohorts/{id}?fingerprint=预演摘要 时在同一写入事务内复查状态，过期时重新确认。
- POST /api/cohorts/{id}/restore 接收回收站记录的 revision 与可选 name。恢复时保留原始成员，不重新抽样，冲突或重复操作均拒绝。批处理创建、恢复、重试、指定范围导出及名单引用会检查可用性。
- 旧批次和已发布文件继续按原编号追溯。选择全库时仍依据样本状态判定资格。名单变更通过浏览器同源页面通知更新，服务端独立检查请求。详见[工作集回收站验收](cohort-trash.md)。
