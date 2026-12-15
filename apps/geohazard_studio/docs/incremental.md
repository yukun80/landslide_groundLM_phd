# 动态目录、隔离审核与增量合并

[返回软件首页](../README.md) · [上一节 · 批处理](batch-pipeline.md) · [下一节 · 灾种与提示词](templates.md)

## 登记与预检

在“数据源管理”填名称、根目录、相对匹配规则、灾种和数据划分。预检统计光学图数、匹配掩码与辅助图层、有坐标图和明显损坏图，列出前六组路径。预检不能代替全分辨率解码。保存登记后，可在[样本库导入向导](imports.md)和“批量任务”直接选择。首次确认固定整目录划分，先预检再决定。移除登记不会删除原件、标注或历史批次。

- 规则支持 {stem} 无后缀名、{name} 文件名、{parent} 相对父目录和 {rel} 完整相对路径。多张光学图可用 rgb/**/*。掩码或辅助图只写 mask/*.png 这类通配式时按同名匹配。重名冲突须细化相对规则。禁止越出根目录。
- 留空类别映射表示按二值掩码读取。多类别掩码用单通道正整数，0 为背景。未登记的像元类别进入隔离区。辅助图可填 DEM、InSAR、Before、IR、MS、SAR、valid。缺失时按实际观测处理，不补齐地形。
- 明确勾选无原始掩码时，按策略生成候选，确认前不会进入存在性负例。预期有掩码但缺文件、已有全空掩码、文件异常等先送隔离区。无坐标可填写适用前缀、区域和证据，核对后明确勾选确认。只填写区域或预检不会作出声明。相同依据重存不会因署名改变而撤回核验。
- 在配方中以 source 为 generic_dir，提供 source_id 或内嵌 directory。以下是本地配方示意，根目录换成实际位置。内置专用适配器仍可使用原有清单。

```yaml
provider: local
max_paid_calls: 0
max_samples: 20
datasets:
  - source: generic_dir
    count: 20
    enable_osm: false
    mask_policy: keep
    directory:
      name: 山谷调查
      root: ./本地目录
      rgb_glob: rgb/*.png
      mask_pattern: mask/{stem}.png
      class_map: {1: debris_flow, 2: talus_slope}
      modalities: {DEM: 'dem/{stem}.tif'}
      hazard_type: debris_flow
      split: train
      thresholds: {min_blur: 40, max_noise: 0.24}
```

## 隔离审核

1. 在隔离审核区按来源筛选，点选缩略图或本页全选。排除时必须给出原因，自动记录本机用户。最多处置本页 500 张，换页、改页大小或筛选后重新选择。一次操作针对当前页选择，版本冲突或混有不符合条件项时整组不提交。
2. 损坏、错放和无法利用的图确认排除。文件不会删除，相关案例移出可用库并在工作区备份。清晰且无正例可转有效负样本。有正例时先核查标注，不能直接转负。
3. 因阴影、云雾等确实不可判读的样本可转质量拒答。其 T1 标明质量遮挡，T2、T3 不计分。异常误报可放回正常队列。转回后重新生成并核验文字。已损坏的原件无法直接放回。
4. 入库与阶段 A 使用相同的图像规则。V2 迁移保留历史，标注待质检。首次导出或用作案例前补查。导出包的 exclusion_audit_report.json 按原因计数。若没有剩余样本，则拒绝生成空包。

|可配置字段|默认值与用途|
|---|---|
|min_size / min_valid|短边至少 16 像素，有效比例至少 0.5|
|max_dominance|单一灰度占比达到 0.995 时复核|
|min_blur|有效区灰度拉普拉斯方差低于 40 时复核|
|impulse_delta / max_noise|各通道同向偏离局部中值超过 48 灰阶，像元比例大于 0.24 时复核|
|max_stripe|行或列均值一阶差的标准差超过 35 时复核|
|min_mask / max_mask / max_fragments|原始正例占比在 0.0005 到 0.85 之外或超过 100 个连通区域时复核|

阈值作用于新入库图。已有记录不会因重新登记被自动改写。图像质检只用来安排复核，分割仍只按 mIoU 和 F1 评价。

## 合并到已有本地 Benchmark

在“导出与合并”选基座与新增来源。可用目录、JSONL、含 samples 的 JSON，或选已完成批次。批次默认按 v1 导出，填对应父版快照编号才尝试生成 v2。点击“检查冲突”后决定是否生成新版本。预检不会登记新快照。

```bash
python -m scripts.merge_benchmarks "$BASE" "$NEW" --preview
python scripts/merge_benchmarks.py "$BASE" "$NEW" --strategy quarantine_conflict
python -m scripts.merge_benchmarks "$BASE" --job "$JOB" --parent "$V1"
```

- 非标准字段可在两侧分别填映射，或使用 --base-mapping 和 --incoming-mapping。示意为 {"fields":{"sample_id":"uid","rgb":"images.0","footprint":"bounds"},"root":"图像根目录","paths":{"旧目录":"新目录"},"split":"train"}。footprint 使用经纬度西南东北次序。投影范围可映射到 bbox，并提供 bbox_crs 或行内 crs。
- 检查编号、同路径、近似图像、地理范围、来源区域。跨划分冲突始终送审。skip_existing 保留已有条目，prefer_newer 仅同图同划分、可核实更新且等级未降低时替换新索引中的旧行。默认 quarantine_conflict 输出待核对清单。无图像指纹和可读图像时无法查重，新增记录送审，基座则中止。
- 金标基座仅接收完整、已人工确认、非过期且非模拟的金标。显式勾选降为 v1 或 --downgrade 可建立混合池，仍拦截过期、排除和跨划分冲突。开发基准保留原用途。基座本身含过期、已排除、重复视图编号或跨划分冲突时须先另行整理。
- 新版位于 workspace/merges 下独立目录。benchmark.json 和 benchmark.jsonl 为公共索引，studio_subset.jsonl 仅列符合工作台格式和文件检查的任务视图。原始外部字段保存在 original_record，影像等按本机路径引用。不要移动或删除依赖目录。
- merge_manifest.json 记录父清单、映射、摘要与数量。merge_diff_report.json、conflicts.jsonl、leakage_audit.json 和 exclusion_audit_report.json 分别记录差异、待审、隔离与清洗情况。未提供坐标的记录无法证明逐片地理隔离。

