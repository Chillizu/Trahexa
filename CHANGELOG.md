# 📋 Folunar_ 项目变更日志

> 格式与全局 `~/.pi/agent/CHANGELOG.md` 保持一致。
> 项目级变更记录在此，系统级变更记录在全局文件。

| # | 日期 | 类别 | 操作 | 文件/路径 | 详情 | 状态 |
|---|------|------|------|-----------|------|------|
| 1 | 2026-06-03 | project | Clone 仓库并初始化 venv | `~/Projects/Folunar_/` | `gh repo clone Chillizu/Folunar_` → 创建 `.venv` → 安装核心依赖 (torch, transformers, peft, chromadb, pyyaml, docker, datasets, accelerate) + 开发工具 (black, isort, mypy, pytest) | ✅ |
| 2 | 2026-06-03 | doc | 重建 AGENTS.md 为完整知识库 | `AGENTS.md` | 覆盖五层架构、模块 API、任务集、当前状态、命令速查、依赖清单、三阶段路线图 | ✅ |
| 3 | 2026-06-03 | doc | 创建 requirements.txt | `requirements.txt` | `pip freeze` 导出 115 个依赖包 | ✅ |
| 4 | 2026-06-03 | doc | 创建 PLAN.md 全面执行计划 | `PLAN.md` | 三阶段路线图、硬件基线、自检结果、CoT/好奇心设计、风险清单、代码变更清单、成本预估 | ✅ |
| 5 | 2026-06-03 | config | 修复 `phase1_tasks.yaml` 注释 | `config/phase1_tasks.yaml` | 训练任务注释从 10 修正为 15（YAML 实际包含 15 个任务） | ✅ |
| 6 | 2026-06-03 | config | 安装 sentence-transformers | `.venv/` | `pip install sentence-transformers` — 技能库/课程模块所需依赖 | ✅ |
| 7 | 2026-06-03 | config | 更新 AGENTS.md 路线方向 | `AGENTS.md` | 从 Colab/CUDA/Qwen2.5 路线切换为本地 CPU/DeepSeek-R1/gemma4 协同路线 | ✅ |
| 8 | 2026-06-03 | git | 创建 dev 分支并推送 | `dev` 分支 | `git checkout -b dev` → commit AGENTS.md + PLAN.md + requirements.txt 改动 → `git push origin dev` → `main` 保持原样 | ✅ |
| 9 | 2026-06-03 | config | 更新全局 Git 双树策略 | `~/.pi/agent/AGENTS.md` | 从"决不 push dev"改为"dev 频繁 commit+push，milestone squash-merge 到 main 后再 push main" | ✅ |
| 10 | 2026-06-03 | doc | 创建项目 CHANGELOG.md | `CHANGELOG.md` | 本文件 | ✅ |
