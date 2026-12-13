# V4 · 图谱、判别表与可迁移知识包

[返回软件首页](../README.md) · [下一节 · 工作集与全量发布](cohorts.md)

## 从教材到正式知识包

1. 先在其他工具中解析 PDF。打开“知识库与导出 → 导入 MinerU Markdown 目录”，指定包含 Markdown 和本地配图的目录。填入原 PDF 文件名和灾种。
2. 点击“扫描章节与图表”。检查各章节的正文、图注、表头、缩略图和警告。无标题时补录页码或条款。仅勾选所需章节，点击“收录勾选章节为待审规则”。重复编号会阻断整次写入。
3. 在规则编辑区核实原文、适用图层与灾种。来源和页码须能回查。每张图核实模态、灾种、图注和判读要点，每张表核对单位、阈值和例外条件。按附件独立勾选核验，最后点“核对并保存”。
4. 可以先导出预览包检查缺项。正式发布选“导出正式知识包”。有待审项时，正式包仅含核验通过的规则及其中已核验的附件。已核验案例还须通过隔离检查。没有可发布条目时会提示。
5. 解压后保留包内顶层目录名。整目录迁移即可，图片路径相对该目录。原始教材只读，Studio 不下载模型、不执行向量化。

## 手工增补

- 点击上传区或聚焦该区后按 Ctrl+V 粘贴截图。接受 PNG、JPEG、WebP，文件上限 20 MB，像素数上限 16,777,216。预览阶段已将图片按内容存入工作区，未勾选的章节不会成为规则。
- 粘贴 Markdown、CSV 或制表符分列的文本。每张表至少两列、一条数据，列名唯一。展开预览检查每行键值及中文摘要。空格子显示为“未填写”，不会当成零。
- 有可用视觉服务时可上传表格截图并点“截图转表草稿”。云端方式需确认发送截图，受交互预算限制。识别结果为待审草案。离线环境可用本地模型。未配置服务时请直接粘贴文本。
- 标题、正文和本地 Markdown 图链按章节提取。单份 Markdown 上限 10 MB。外链、绝对路径、跨目录引用和缺图会提示。遇到 HTML 表、跨页续表、合并单元格、多行表头或图文错位，先参照 PDF 展平表头、拆行并补齐表注。扫描无法判断表格在下一页是否仍有续行。
- 起草文字时只引用已经核验且与当前灾种、图层相符的规则。附图提供图注和判读要点，表格提供 Markdown。缺少地形或形变观测时，不从示意图补造事实。规则变更后需重做受影响的引用审核。

## 交付约定

结果在 workspace/knowledge_packs 下。目录和压缩包同名，前缀为 knowledge_official_v4 或 knowledge_preview_v4。清单中的 pack_tier 与文件名对应。正式使用须同时满足 official 和 test_only 为 false。预览包及隔离测试产物不可用于正式实验。

|文件|使用方式|
|---|---|
|rules.json|旧文字规则仍可读。figure_examples、structured_tables 和 hazard_types 缺省为空数组|
|cases.json|仅保留可用案例。已排除、待分流、过期、验证或测试来源和命中重复的案例不打包|
|assets/figures 与 assets/tables|归档图谱与可选表格截图，按类别和内容摘要命名|
|multimodal_chunks.jsonl|逐行读取 rule_text、rule_figure、rule_table 或 case_prototype。按 chunk_id 区分，表格正文按行展开|
|knowledge_manifest.json|记录条数、核验范围、图片数量、各文件校验值及隔离摘要|
|leakage_audit.json|记录对照范围、证据不足和拦截原因。仅有来源声明时不能证明逐片地理隔离|

下游先按 verified、required_modalities 和 hazard_types 筛选。空灾种列表表示通用。按 source_ref 和 source_page 追溯，取 text_payload 与 image_paths 组成模型输入。纯文本、无截图的表和案例的图像列表可为空。图片与清单校验失败时停止建库。

```bash
python scripts/verify_knowledge.py workspace/knowledge_packs/已解压的正式目录名
```

该工具独立于服务，只需 Python 和 Pillow，默认拒绝测试包和预览包。离线演示可分别传入 --allow-test 或 --allow-preview。校验完毕后由下游配置模型的输入处理、向量化与检索。
