# 批量生产与版本核验

[返回软件首页](../README.md) · [上一节 · 操作手册](guide.md) · [下一节 · v5 文本管线](v5-pipeline.md)

## 已有工作集批量研判

在“批量任务”选“指定工作集”，先[逐张确认掩膜](mask-refinement.md)，再选仅处理文字与 OpenAI-Compatible 模型配置。详见[v5 文本标注管线](v5-pipeline.md)。按需填写[研判配方](../recipes/assessment.yaml)的工作集编号，在本目录执行以下命令。省略 provider 时使用本地事实模板。

```bash
python -m scripts.run_batch_pipeline preview recipes/assessment.yaml
python -m scripts.run_batch_pipeline start recipes/assessment.yaml
```

预检显示当前符合条件的任务、人工保护、可复用及冲突数量。正式启动重新核对。启动前保存手上的编辑。生成期间可以人工修订，若页面提示版本变化请保留输入并刷新核对。暂停在当前请求结束后生效。程序中断后可继续，不会主动重发付款状态不明的请求。切换全量请明确选择“全量补标”。

## 先做一次离线试验

在软件目录激活 Python 环境。下列命令使用三条本机路径，读取固定 24 例，不连接模型和地图服务。重复使用同一测试区时已完成的记录会保留。独立试验请换一个只含英文字母和数字的名称。

```bash
source .venv/bin/activate
export STUDIO_TEST_PROFILE=demo24 STUDIO_OFFLINE=1
python -m scripts.run_batch_pipeline start recipes/acceptance_offline.yaml
STUDIO_PORT=8766 bash scripts/start_studio.sh
```

若批次在起草前暂停，在样本库按任务编号核对掩膜，再从批量任务继续。打开 [测试工作台](http://127.0.0.1:8766)。测试区的文件位于 workspace/checks/demo24，所有审批均标记为软件测试。返回正式工作区前在终端执行 unset STUDIO_TEST_PROFILE。主库拒绝模拟请求。

首轮 12 张示例只在独立测试区的导入向导中提供。配置好三个原始目录后也可以单独运行下方命令。程序只处理清单中的原图，跳过待分流和排除项。

```bash
STUDIO_TEST_PROFILE=demo12 STUDIO_OFFLINE=1 python -m scripts.check_demo
```

可选的 scripts.check_live 需要同时指定同一测试区和对应服务端口，并配置 SAM-2。示例未全部完成分流时会停止，避免把别的样本当作示例。正式库不能运行这两个示例检查。

## V4.1 登记目录

- 见[导入向导与数据划分](imports.md)。登记目录在数据源管理、导入向导和任务中心使用同一套配对和划分规则。只入库任务不生成文字，不进入标注批次的合并和导出下拉列表。
- 批次列表记录暂停、失败和中断。恢复会继续处理未完成的项，明细按任务顺序分页。点“仅重试此项”只重试当前记录，“重试全部”覆盖该批次所有页的失败项，操作前看按钮中的总数。
- CLI 在配方中指定 catalog_only 为 true，datasets 项填 source 为 generic_dir、source_id 为登记编号、all_items 为 true。未显式限制总量时，登记目录仅入库的上限为 100 万张。显式上限不足会提示修改。运行命令见本页下方。

## V4 工作集

若要限制算力使用，先对目录运行只入库质检，再选择指定工作集处理。全量补标跳过已完成任务。正式使用前核对原图数、灾种任务数与付费上限。见[工作集与全量发布](cohorts.md)。

## V3 扩展

- [通用目录](incremental.md)可在配方中通过 source_id 引用。启动时记录配方副本，移除登记不影响已创建任务。
- 已隔离或被排除项跳过模型。已有空掩码须先由人分流，缺少掩码的图可生成候选。分流或修订后可在工作台刷新，也可从同一目录重建批次。
- [灾种模板](templates.md)按目标分别生成。已保存的审核不随模板编辑而重写。

## 正式配方与单卡分工

“批量任务”支持直接填写与粘贴 YAML 或 JSON。参照 [正式配方示例](../recipes/batch_example.yaml) 或 [验收配方](../recipes/acceptance_offline.yaml)。示例中的付费上限为 0，配置真实服务与上限后再启用外部调用。无模型可选“本地事实模板”和“保留现状”。

|阶段|逐项处理与约束|
|---|---|
|A 入库|每个 datasets 条目填写 source、root、split、offset、count。内置来源可留空 root。通用格式填写目录内的 index。GVLM 限 test，windows 指定每个场景的窗口。max_samples 限制整个批次。|
|A 质检|空掩码、占比超过 85% 或低于 0.05%、碎片超过 max_fragments（默认 100）会提示复核。consistency 可开启模型一致性复查。占比、碎片和一致性只用于分流。|
|B 候选|mask_policy 可取 keep、required 或 candidate。candidate 在缺掩码或得分低于 threshold（默认 0.6）时调用分割服务。refine_sam2 可追加框选精修。|
|B 替换|默认只存候选。auto_replace_low_quality 需主动开启，候选占比在 0.05%～85% 且置信度不低于 0.7 才可替换。已编辑或已核验的工作层跳过自动替换。|
|C 统计|浮点高程、形变按各自有效区处理。无坐标记录 skipped_no_crs，有坐标且 enable_osm 关闭记录 disabled_by_config。默认不开启 OSM。|
|D 文字|进入文字阶段前，仍需核对的掩膜会令批次暂停。支持 local 本地事实模板及 provider_profiles.example.json 中配置的 OpenAI-Compatible 通道（默认 bailian_qwen4_max）。自动起草不替代人工审核。|

所有来源先完成同一阶段，再进入下一阶段。每个工作区一次只运行一个批次，单项串行。使用不同模型时选“文字生成前自动暂停”或设 pause_before_text 为 true，停止分割服务、启动视觉服务后继续。独立进程和多个测试区不共享显存调度器。

## 暂停、续跑与失败

界面可查看各阶段进度、已占用次数及失败序号。暂停在当前项完成后生效。程序中断后点击继续，已完成步骤不重做。下列命令中的 JOB 替换为启动时打印的编号。

```bash
python -m scripts.run_batch_pipeline status JOB
python -m scripts.run_batch_pipeline pause JOB
python -m scripts.run_batch_pipeline resume JOB
python -m scripts.run_batch_pipeline retry JOB --items 2 7
```

失败序号从 0 开始。修复缺失文件或服务后再定向重试。需要提高额度时，续跑命令可加 --max-paid-calls 和新总次数。此上限包含已经占用的次数。付款状态不明的旧请求不会自行重发。

同一批次可用 POST /api/jobs、GET /api/jobs/{job} 与 POST /api/jobs/{job}/pause、resume、retry 操作。开始时提交 recipe 字符串。失败项可通过 seq 指定。轮询加 compact=true，完整明细用 GET /api/jobs/{job}/items，按 state、page 和 page_size 查询。记录保存在 batch_jobs 和 batch_job_items，统计与响应保存在 cache。jobs 下保留批次排查清单。

历史配方中的 Gemini、OpenAI、DeepSeek 及旧版双本地模型（dual_local/qwen/xiaomi）均已停用。含这些选项的任务只能查看，不能继续或重试。请按[v5 文本标注管线](v5-pipeline.md)新建任务，软件不会自动换用其他服务。

## 从银标到金标（按批次）

1. 完成批次后，在“导出与合并 → 批次导出与预览”选定批次并导出 v1。manifest.json 记为 auto_generated_v1，样本标记 silver 或 bronze。疑似重复进入 leakage_audit.json 的 quarantined。无坐标且无来源证明的低置信样本保留待查。
2. 回到样本库点击“开始核验”。对照原标注，修订后刷新，逐项核验并保存“通过”或“拒答”。无坐标时填写来源区域声明。仅训练集可同步案例，引用的规则和案例须已经复核。
3. 选择同一批次和对应 v1 快照，导出 v2。只保留核验时实际看到的完整视图。原始数据只读引用，附实例、统计、编号图、审核记录与 sample_id。未核验记录不会升级，过期或缺少依据的入选记录会阻断导出。
4. 差异报告 v1_to_v2_diff_report.json 以配对样本为分母。删除和替换统计两版间是否发生操作，含随后撤销的操作。文字和拒答按最终内容比较。not_promoted 列出未升级项。

复查范围包括工作区、REFERENCE_ROOT 基准、知识案例和配置的训练及补充清单。来源级声明、图像指纹与复核人共同作为无坐标证据，无法恢复缺失的经纬度。声明通过时 spatial_isolation_verified 仍为 false。训练清单中没有坐标或图像指纹的旧记录只可核对已有字段。
