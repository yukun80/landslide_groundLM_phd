# 多模态遥感滑坡统一解译研究仓库

本仓库在完整保留 `Xiaomi-Lens-0` 微调基线的前提下，构建任意模态自适应的滑坡多任务统一解译框架（`src/xiaomi_lens/`），并配套独立离线标注与知识库构建软件（`apps/geohazard_studio/`）。

## 核心入口

- **[项目总纲 SPEC.md](SPEC.md)**。给 AI 与研发协作看的现行大纲，定义研究目标、五条红线、模块边界、外部契约、数据集分层与当前阶段。
- **[项目百科 docs/wiki/](docs/wiki/README.md)**。给人阅读与学习的现行实现手册，按最新代码梳理系统架构、三大创新模块、评测方法与标注软件原理。
- **[协作规则 AGENTS.md](AGENTS.md)**。AI 迭代闭环（更新 `SPEC.md` -> 实现 -> 同步 `docs/wiki/`）与交付前校验命令。
- **[GeoHazard Studio 标注软件](apps/geohazard_studio/README.md)**。独立离线标注、SAM-2 精修、v5 模态白名单文本生成与知识库打包软件。
- **[Xiaomi-Lens-0 基线源码教程](docs/xiaomi-lens-0/README.md)**。原位保留的 73 份基线算法逐层学习文档与函数速查。
- **[历史归档 docs/archive/](docs/archive/README.md)**。V1 基线、数据集清理审计与标注软件早期版本的精简只读记录。

## 常用校验命令

```bash
# 全仓文档结构、链接、防回流与受保护基线哈希检查
python3 tools/check_docs.py

# 标注软件目录隔离、API 注册与内部文档链接检查
(cd apps/geohazard_studio && .venv/bin/python -m scripts.check_isolation)
```
