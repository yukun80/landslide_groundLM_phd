# V4 · 按原图配额建小集，再扩到全量

[返回软件首页](../README.md) · [上一节 · 多模态知识](knowledge-v4.md) · [下一节 · 验收记录](acceptance-report-v4.md)

## 删除和恢复工作集

若“回收站不可用”并提示页面与后台版本不一致，先保存各标签页中的修改，等待批次完成或暂停。在原终端按 Ctrl+C 停止旧服务，从软件目录运行 `bash scripts/start_studio.sh`，再刷新旧标签页。端口已占用时，先确认之前的工作台是否仍在运行。请勿为同一工作区另开端口，也无需重新导入或重建名单。

暂时断线时可点“重新检查”。只会重新读取状态，不会再次执行删除。若另一页刚刚移除了名单，请打开回收站核对。只有成功读取到空名单时，页面才会显示“回收站（0）”。

1. 打开“工作集管理”，在要移除的名单下点“删除工作集”。核对名称、原图数、已有草稿和审核进度、关联批次及引用这份名单的其他工作集。点“取消”或按 Esc 退出。
2. 点“移入回收站”后，该名单从可选范围消失。原图、样本、标注、审核、已有导出和其他名单都保留。移除名单不会排除样本，样本仍可参加全库操作。
3. 需要找回时点“回收站 → 恢复工作集 → 确认恢复”。若名称已被占用，填写其他名称。保留原编号、成员和顺序，沿用每张图最新的审核及排除决定。回收站不自动清理，不提供永久删除。
4. 运行或排队中的关联批次会阻止删除，请先暂停或等待结束。暂停后移除名单会保留进度，恢复名单后需手动继续或重试，恢复本身不会调用模型。
5. 其他页面若正在使用该名单，样本库会解除筛选。正在编辑时可先保存，再返回样本库。批处理和导出必须重新选工作集，原预演失效。新建配额若引用了已移除的名单，应在“划分与备用样本”重新选择。
6. 例子见[工作集删除验收](cohort-trash.md)。移除 30 张试做名单后，1,000 张主集仍包含这 30 张及其草稿，200 张备用名单也不受影响。

## 工作台操作

1. “批量任务 → 扫描目录”设置各来源数量、总上限，勾选“只入库质检，不调用模型”。旧库可用“补查旧样本”。先在隔离区处理异常。未质检、待分流、已排除、已拒绝或疑似重复的图不参与抽样。
2. 在“工作集管理”填写名称、目标原图数和种子。按来源输入百分比或精确张数。例子为 500 张，三个来源各占 50%、30%、20%，对应 250、150、100 张。也可锁定当前全部活跃图。
3. 可以限定原始划分，在各自划分内按灾种组合或模态组合继续分层，或优先选择非空且无面积、碎片或类别异常的原始掩码。不会调整训练、验证、测试归属。即便只选训练集，仍核对其他划分的重复项。
4. 点击“预演抽样”查看可用、目标、预计、缺口和补入数量。停止策略要求每项满足配额。重分配策略按仍有容量的正权重来源补足，容量总和不足仍阻止锁定。预演后若入选版本变化请重新预演。
5. “锁定工作集 → 查看成员”。锁定只保存成员和顺序。新增图不会挤掉旧成员，事后隔离的图保留历史位置，停止处理并从发布中去掉。重新配额请另建工作集。
6. 在批量任务里选“指定工作集”，选定名称，先完成[按来源或逐图核对掩膜](mask-refinement.md)，再选择文字模型和付费上限。起草后先导出 v1，再在样本库用工作集筛选并逐图核验。全部目标均审核通过或核验拒答，才算该图已核验。
7. 改选“全量补标”时重新检查当前库，跳过仍有效的成果。同一原图若仅部分灾种完成，只补剩余任务。暂停后用原任务继续，失败项可单独重试。未补查的旧样本会阻止全量启动。
8. 在“导出与合并”选择指定工作集、全量已标注或实时配额切片。实时切片从已有可用标注中抽取，不新增工作集、不触发模型。先预演，确认后生成独立版本。

**计数和预算**　每张原图占一份配额。若图中既有滑坡又有岩屑坡，则有两份标注任务，每份还可派生多个图层视图。文字调用量按未完成任务估算。双模型可能逐任务各请求一次视觉和文字服务，分割另计。付费上限独立设置，默认 0。不要把 500 张等同于 500 次请求。

## 命令行

以下文件放在本机工作区。用 GET /api/cohorts/sources 返回的 key 替换 A、B、C。源库未变化且种子与配额相同时，抽取名单和顺序一致。配额小数按最大余数分配。

```yaml
# workspace/plan.yaml
name: dev_500
mode: quota_subset
target_total: 500
quota_type: percent
quotas: {A: 50, B: 30, C: 20}
seed: 42
splits: [train, val, test]
stratify: modality_group
prefer_quality: true
shortfall_policy: strict_fail
```

精确条数用 count，允许补齐用 redistribute_proportional。锁定全部用 full_active 并移除 quotas 和 target_total。将下面的 FINGERPRINT 替换为预演返回值，ID 替换为创建所得的 cohort_id。

```bash
python scripts/plan_cohort.py preview workspace/plan.yaml
python scripts/plan_cohort.py create workspace/plan.yaml --fingerprint FINGERPRINT
python scripts/plan_cohort.py list
python scripts/plan_cohort.py members ID
printf '%s\n' '{"provider":"local","max_paid_calls":0,"options":{"mask_policy":"keep","enable_osm":false}}' > workspace/recipe-offline.json
python scripts/run_batch_pipeline.py start workspace/recipe-offline.json --cohort-id ID
python scripts/run_batch_pipeline.py start workspace/recipe-offline.json --scope-mode all_active
python scripts/plan_cohort.py export workspace/export.json
```

示例使用本地事实模板。按工作集和全量执行前，各自范围内的掩膜均需核对完成。仅入库时对目录配方加 --catalog-only。已有范围的配方不再同时扫描目录。可用 options 指定默认处理选项，用 source_options 按来源覆盖。显式 max_samples 小于所选范围时会停止，不截断。

## 发布与复用

下例三行各是一份独立 export.json。加上 "preview":true 可先查看数量。命令行可读取 JSON 与 YAML 配方，接口 POST /api/exports 接受 JSON。

```jsonl
{"mode":"benchmark_v1","export_scope":"cohort","cohort_id":"ID"}
{"mode":"benchmark_v2","export_scope":"all_active"}
{"mode":"benchmark_v1","export_scope":"quota_subset","plan":{"target_total":100,"quotas":{"A":50,"B":30,"C":20},"seed":42}}
```

- v1 保留每项首次可信银标。重复导出不会覆盖，勾选“仅补首次银标缺口”或设 missing_only 为 true 可只补缺项。若首次留档时已核验，只能比较留档后的变化。建议首次起草后立即导出。
- v2 要求人工确认、当前标注和引用有效、隔离检查通过、对应原图与划分匹配。移走旧导出目录后仍可按工作集或全量发布。原有单批次指定父版本的入口仍会校验磁盘原件。
- manifest.json 中 images 计原图，samples 计灾种任务，views 计视图。来源、模态、划分按原图统计，灾种按任务统计。cohort_overlap 表示与当前可选名单的交集，archived_cohort_overlap 单列回收站名单的交集。各名单可能重叠。generation_jobs 表示实际生成任务的批次，silver_parents 记录首次银标来源。
- v1_to_v2_diff_report.json 按首次发布、批次、提示词版本、模型配方及组合列出配对数和未升级项。比率分母为配对任务。删除与替换统计操作发生情况，文字和拒答按最终内容比较。

## 开发集、备用与试做

在配额模式展开“划分与备用样本”。[本机实例](dev1000.md)展示先锁定主集，再抽试做和备用的流程。旧工作集继续按原条件运行。

- positive_only 只收正常且原始和当前掩码都非空的图。评估误报或拒答时应单独设计负样本和质量拒答组。
- guard_training 用已配置历史训练清单重新核对验证和测试，包含主动从头划分的来源。缺少清单会阻止抽取。指定该工作集运行或发布时再检查。全库操作不继承某个工作集的限定。
- aim_80_10_10 尽量按每个来源 8 / 1 / 1 分配，缺额由该来源尚可用的划分按余量补齐，不能改变原图归属。查看预演实际数量后锁定。
- balance_prefix 在同一分层内按文件名首个下划线前的名称轮流取图。只在前缀有区域含义时使用。不同前缀不代表空间互不重叠。
- within_cohort 限定在已锁定成员中抽取，适合试做。exclude_cohort 排除另一份名单，适合另留备用。两者均填工作集编号，不能相同。选用后仍重新检查当前状态与全库冲突。
