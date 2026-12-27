# 项目协作与文档规则

本文件规定 AI 在本仓库的工作方式。项目目标、模块边界与外部契约统一写在 [SPEC.md](SPEC.md)，面向人类阅读的实现详解统一写在 [docs/wiki/README.md](docs/wiki/README.md)。

## 1. 文档与迭代闭环（强制）

1. **开工前先读总纲**。编写代码、修改配置或执行实验前，先阅读 [SPEC.md](SPEC.md)，核对红线、模块边界与当前阶段。
2. **先改 SPEC，再实现代码**。当用户提出新需求或调整架构、接口、数据口径与评测规则时，先将变更更新到 [SPEC.md](SPEC.md)，再实现对应代码。
3. **保持 SPEC 精炼**。[SPEC.md](SPEC.md) 只给 AI 看，只写大纲、边界与契约（上限 260 行），不写函数实现细节、调试过程或阶段流水账，留出代码组织空间。
4. **阶段同步 Wiki**。完成里程碑功能、重构架构或用户要求同步文档时，更新 [docs/wiki/](docs/wiki/README.md) 对应章节；涉及标注软件改动时，同步更新 [apps/geohazard_studio/README.md](apps/geohazard_studio/README.md) 及其 `docs/` 现行手册。
5. **归档只读不污染主线**。历史记录放在 [docs/archive/](docs/archive/README.md) 只读留存，不再回填过期草稿；`docs/xiaomi-lens-0/` 原位保留供基线查阅。

## 2. 五条全局红线速览（细则见 SPEC.md）

- **任意模态优雅降级**。任何模块不得假设 `InSAR` 或 `DEM` 必然存在，仅输入 `RGB` 与文本提示时全链路必须零报错跑通并触发缺模态越界拒答。
- **评测指标锁死**。T1～T6 指标锁死；分割严格仅用分场景 `mIoU / F1 / cIoU`，严禁引入边缘检测定量指标，严禁编造 `mm/yr`。
- **基线保护与目录隔离**。严禁改动 `Xiaomi-Lens-0-raw/` 或破坏 `Xiaomi-Lens-0` 训练、推理与评测管线；`apps/geohazard_studio/` 与 `src/xiaomi_lens/` 严禁互相导入；`src/xiaomi_lens/rag/` 严禁导入 `torch`。
- **数据只读与删前审批**。`datasets/GVLM_1.1_8bit/` 保持缺地形原貌；`/home/yukun80/codes/datasets/` 严禁清理；任何数据集删除前须解除依赖并经人工审批。
- **诚实验证与历史不可改写**。交付前用实际工具验证，不把未经验证的草稿当作完成结果，不覆盖历史验证 JSON 证据。

## 3. 编码与沟通约定

- 编写、修改和审查 Python 代码默认遵循 `$sglang-coding-style`，沿用项目中文说明，保留纯 CPU 检查与可选依赖按需加载。
- 用简单直白的中文汇报做了什么、跑了什么检查、结果怎样；最终回复避免代码腔和无意义堆砌。
- 发现问题先修复并复查，只有确实需要人工拍板或触发外部权限时再暂停说明。

## 4. 交付前强制检查

每次修改文档、接口或配置后，在仓库根目录运行以下校验并确认全部通过。

```bash
python3 tools/check_docs.py
python3 .learning-work/check_static.py
```

修改 `apps/geohazard_studio/` 时，额外运行独立隔离与内部链接检查。

```bash
(cd apps/geohazard_studio && .venv/bin/python -m scripts.check_isolation)
```
