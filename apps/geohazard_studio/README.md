# GeoHazard Studio V4.0

多源遥感地灾多任务智能标注与地学知识库构建系统。从本机任意目录导入影像，复核异常、分灾种标注，再合并到已有基准。原始数据保持只读。

## 启动

本机已配置好环境。在此目录运行以下命令后打开 [本地工作台](http://127.0.0.1:8765)。按 Ctrl+C 停止。

```bash
bash scripts/start_studio.sh
```

首次进入时选择“数据源管理”，填入本地目录并预检。已有来源仍可用“导入数据”加载。原始影像只读。浏览器连接仅限本机。服务在运行时提供 [接口文档](http://127.0.0.1:8765/docs)。

首次打开旧版库时会在 workspace/backups 自动留档后升级。正式工作区与模拟验收区隔离。默认关闭外部联网和付费调用。

## V4 工作流程

- [多模态知识工坊](docs/knowledge-v4.md)支持教材图谱、判别表和章节草案。已核验内容与预览内容分包交付。
- [按配额建小集，再扩全量](docs/cohorts.md)按原图计数，支持续标、按范围发布和追溯多批次银标。[V4 验收结果](docs/acceptance-report-v4.md)

- [目录接入、隔离审核和增量合并](docs/incremental.md) · [灾种与提示词](docs/templates.md) · [V3 验收结果](docs/acceptance-report-v3.md)
- 同图多灾种共用原图和数据划分，分别核对掩码、观测事实、文字和审核。原图没有掩码时可以先生成候选，已有空掩码先进入隔离区。
- 在“导出与合并”选择已有目录或清单，预检后生成独立新目录。已有基准保留不动。

## 标注与导出

- 单例可从“样本库 → 开始核验”进入。框选或手绘后选择“追加为新实例”或“一键替换原始掩码”。修改后用“一键刷新”重新生成统计、编号图和文字，再由审核人保存。
- 批量可从“批量任务”选择各目录、划分、掩码策略和文字方式。先导出 v1，逐例核验后按工作集或全量导出 v2。没有坐标的样本可跳过地图分析。
- [操作手册](docs/guide.md) · [批处理与版本](docs/batch-pipeline.md) · [本地模型及费用控制](docs/local-models.md) · [数据与接口](docs/design.md)
- [V2 验收与证据](docs/acceptance-report-v2.md) · [V1 历史验收](docs/acceptance-report.md)

## 新机器安装

建议 Python 3.11、Node.js 22 和 npm。先在本目录创建专属环境，将示例配置复制到本地，再把样本目录、权重路径和模型服务改为实际值。请勿覆盖已有配置。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
cd frontend
npm ci
npm run build
cd ..
```

在线精修还需要与显卡匹配的 PyTorch、torchvision、官方 SAM-2 包和 SAM 2.1 Base+ 权重。本机验证组合为 2.8.0+cu128、0.23.0+cu128 和 pyproject.toml 固定版本。已安装匹配的 PyTorch 后可运行以下命令。缺少模型时仍可手绘。

```bash
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation '.[sam]'
```

## 使用与维护

- 完成安装后运行 python -m scripts.check_isolation 和 python -m pytest。浏览器验收额外需要 Playwright 的 Chromium，使用 python tests/browser_v4.py。
- 仅通过标准文件或配置的 HTTP 服务与外部系统交换结果，无训练工程导入依赖。
- 本地配置保存在 .env，工作数据保存在 workspace/。备份时请同时保留原始文件、标注版本和数据库。
- 预览包包含未审核信息，不可直接用作独立黄金集。核验包要求人工审核、知识适用条件复核及隔离检查通过。
- 独立运行所需的源代码、依赖、启动脚本、测试与本手册均在本目录内。第三方依赖和权重另行安装。
