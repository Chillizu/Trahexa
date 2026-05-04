# AGENTS.md — Folunar 项目 AI Agent 参考手册

> 所有 AI agent 的第一读入点。自包含、无歧义、可操作。

---

## 1. PROJECT OVERVIEW

**Folunar** — 「零提示词自进化 AI Agent」研究与实施项目。

目标是构建一个能在 Docker 沙箱中自主探索、学习工具使用、通过强化学习自我进化的 AI Agent。核心理念：小参数基座模型（1.5B-3B）+ 纯 RL + 二进制奖励 + 沙箱环境 = 自主数字生命。

**项目阶段**: 预实施 / 研究规划期（Phase 0 — 可行性验证完成，待进入 Phase 1 编码）

**技术栈（规划）**: Python (veRL/TRL) + Docker + Qwen2.5 系列模型 + ChromaDB + GRPO/PPO

**当前状态**: 仅含研究文档和可行性报告，无代码。

---

## 2. STRUCTURE

```
Folunar/
├── report/                                    # 研究文档与图表
│   ├── report.md                              # 深度可行性研究报告（425行，13个引用项目）
│   ├── 自主进化AI_Agent优化实施方案.md           # 优化后的三阶段实施路径
│   ├── chart1_model_performance.png            # 模型性能对比图
│   ├── chart2_cost_comparison.png              # 成本对比图
│   ├── chart3_radar.png                        # 可行性雷达图
│   └── chart5_timeline.png                     # 技术演进时间线图
├── .gitignore                                 # Git 忽略规则
├── AGENTS.md                                  # 本文件
└── LOGBOOK.md                                 # 开发笔记本
```

---

## 3. CONCEPT INDEX

| 概念 | 文档位置 | 关键内容 |
|------|---------|---------|
| 项目总体构想 | report.md §1 | 五层技术架构拆解 |
| 可行性评估 | report.md §7 | 8维评分，总体结论 |
| 小模型+RL | report.md §2.1 | 1.5B临界效应，Base vs Instruct |
| Docker沙箱环境 | report.md §2.2 | LLM-in-Sandbox参考，REPL循环 |
| 二进制奖励 | report.md §2.3.2 | 稀疏奖励困境，分层奖励方案 |
| 零提示词挑战 | report.md §3 | 三种实现路径，启动问题分析 |
| 记忆架构 | report.md §2.4 | 三层记忆（短期/中期/长期） |
| 安全风险 | report.md §4 | 容器逃逸，Alignment Faking，纵深防御 |
| 对标项目对比 | report.md §5 | 10+项目全谱系对比表 |
| 三阶段路径 | 实施方案.md §3 | Phase1/2/3 的里程碑与预算 |
| REPL循环 | 实施方案.md §4.1 | 观察-行动循环代码示例 |
| 奖励函数设计 | 实施方案.md §4.2 | 分层奖励架构（任务+好奇心+课程+多样性） |
| 成本估算 | 实施方案.md §5 | 三阶段 $750-$1600 总预算 |
| 安全保障体系 | 实施方案.md §6 | 四层纵深防御 |

---

## 4. WHERE TO LOOK

| 我想知道... | 去看... |
|------------|--------|
| 这项目到底是做什么的 | report.md 执行摘要 |
| 技术上到底可不可行 | report.md §7 综合可行性评估 |
| 怎么一步步做出来 | 实施方案.md §3 三阶段实施路径 |
| 第一阶段具体怎么做 | 实施方案.md §3.1 |
| 需要多少钱/什么硬件 | 实施方案.md §5 成本估算 |
| TinyZero/Voyager 等参考项目是什么 | report.md §5 项目对比表 |
| 为什么不能"零提示词" | report.md §3.1 |
| 安全性怎么办 | 实施方案.md §6 |
| 记忆系统怎么设计 | 实施方案.md §4.3 |
| 整体技术架构长什么样 | 实施方案.md §2.2 五层架构图 |

---

## 5. TECHNICAL ARCHITECTURE (proposed)

### 5.1 五层架构

```
┌─────────────────────────────────────────┐
│  驱动层: 自动课程 + 好奇心（CDE/PPL）      │
├─────────────────────────────────────────┤
│  记忆层: ChromaDB + JSON 状态机           │
├─────────────────────────────────────────┤
│  环境层: Docker 沙箱 (bash/file_edit/finish) │
├─────────────────────────────────────────┤
│  RL层: GRPO/PPO (veRL/TRL)              │
├─────────────────────────────────────────┤
│  模型层: Qwen2.5-1.5B/3B (Instruct→Base)  │
└─────────────────────────────────────────┘
```

### 5.2 核心数据流（规划）

```
环境状态 → 观察编码(状态层) → LLM 推理 → Action(bash/file_edit)
    ↑                                          ↓
    └──── 奖励信号 ←─── 任务验证 ←─── Docker 执行
                             ↓
                       经验池 → GRPO 更新模型
```

### 5.3 三阶段路线图

| 阶段 | 时间 | 模型 | 预算 | 核心目标 |
|------|------|------|------|---------|
| Phase 1 | 3-6月 | Qwen2.5-1.5B-Instruct | $50-100 | 基础闭环验证，70%+ 任务自主完成 |
| Phase 2 | 6-12月 | 1.5B→3B | $200-500 | 自对弈+技能库+自动课程 |
| Phase 3 | 12月+ | Base 模型 | $500-5000 | 开放式自主探索，最小提示启动 |

---

## 6. KEY RESEARCH REFERENCES

| 项目 | 核心贡献 | 与本项目关系 |
|------|---------|------------|
| **TinyZero** | $7复现R1-Zero，1.5B涌现推理 | 成本基准，规模下限验证 |
| **Tool-Zero** | Base模型纯RL学工具使用 | 技术路径验证 |
| **Tool-R0** | 1.5B自对弈学工具（47.8%准确率） | Phase 2 核心参考 |
| **Absolute Zero** | 零数据纯自对弈数学推理 | 奖励设计参考 |
| **LLM-in-Sandbox** | Docker沙箱+REPL循环 | 环境架构直接复用 |
| **Voyager** | MineCraft终身学习，技能库+自动课程 | 记忆与课程机制参考 |
| **CDE** | 好奇心驱动探索（PPL内在奖励） | Phase 3 驱动机制参考 |
| **Native Self-Evolution** | 无外部奖励模型自进化（30B+） | 终极目标参考 |
| **ProRL** | 长时间RL训练突破推理边界 | 训练策略参考 |
| **VibeThinker-1.5B** | 1.5B模型数学推理达74.4分 | 小模型能力证明 |

---

## 7. CONVENTIONS

### 7.1 文档规范
- 中文为主要语言，技术术语保留英文
- Markdown 格式，表格优先于段落
- 引用标注格式: `[(Source)](URL)`

### 7.2 代码规范（规划）
- 语言: Python 3.11+
- 格式化: Black + isort
- 类型检查: mypy (strict mode)
- 测试: pytest
- 环境管理: venv 或 conda

### 7.3 命名约定（规划）
- 文件: `snake_case.py`
- 类: `PascalCase`
- 函数/变量: `snake_case`
- 常量: `UPPER_SNAKE_CASE`
- 私有: `_prefix`

---

## 8. ANTI-PATTERNS

- **NEVER** 在生产环境运行未隔离的 Agent（必须用 gVisor/Firecracker）
- **NEVER** 给沙箱 Agent 开放外网访问（`--network none`）
- **NEVER** 跳过安全审计直接部署
- **NEVER** 在 Base 模型上直接期望有意义输出（需"点火"机制）
- **NEVER** 忽略 Echo Trap 监控（策略熵/梯度范数/多样性指标）

---

## 9. UNIQUE STYLES

- **渐进式松绑哲学**: 不从"零提示"硬启动，而是从 Instruct+最小提示→自对弈→Base 逐步过渡
- **分层奖励架构**: 二进制主奖励 + 好奇心 + 课程 + 多样性辅助奖励
- **状态层观察编码**: 不喂原始终端输出，用结构化快照减轻模型负担
- **技能库复用**: 习得能力编码为可执行 Python 函数存入 ChromaDB
- **每个阶段独立可替换**: 模型/RL算法/环境/记忆 都是可插拔模块

---

## 10. COMMANDS

> ⚠️ 项目暂无代码，以下为规划中的命令

```bash
# Phase 1 规划命令
python -m venv .venv && source .venv/bin/activate
pip install verl chromadb docker
python sandbox/run_repl.py          # 启动 REPL 循环
python train/grpo_train.py          # GRPO 训练
python eval/check_tasks.py          # 任务验证

# 测试
pytest tests/ -v
mypy sandbox/ train/
```

---

## 11. GIT WORKFLOW

### 11.1 分支策略

```
main                  # 里程碑版本
  └── develop         # 集成分支
        ├── feat/*    # 新功能
        ├── fix/*     # Bug修复
        ├── docs/*    # 文档
        ├── research/*# 研究/实验
        └── exp/*     # 实验性分支
```

### 11.2 Commit 规范

```
type(scope): description

docs(report): add safety analysis section
research(phase1): initial sandbox environment setup
feat(sandbox): implement REPL loop
```

Types: `feat`, `fix`, `docs`, `research`, `refactor`, `test`, `chore`, `exp`

### 11.3 Agent Git Protocol

1. **每个任务一个分支**: `research/tinyzero-repro`, `feat/repl-loop`
2. **有意义改动后立即 commit**
3. **在 docs/ 改动时**: 不需要测试门禁
4. **代码阶段**: `pytest && mypy` 必须在 commit 前通过
5. **永不 force-push main/develop**
6. **切换分支前 stash 或 commit**

---

## 12. DOCUMENTATION MAP

| # | 文件 | 角色 | 行数 | 状态 |
|---|------|------|------|------|
| 1 | report/report.md | 深度可行性研究报告 — 10+项目调研、8维评分、结论 | 425 | ✅ 完成 |
| 2 | report/自主进化AI_Agent优化实施方案.md | 优化后的三阶段落地路径 — 修正原构想、务实方案 | ~250 | ✅ 完成 |
| 3 | report/chart1_model_performance.png | 1.5B模型在各类基准上的性能对比图 | — | ✅ 完成 |
| 4 | report/chart2_cost_comparison.png | 三阶段成本对比图 | — | ✅ 完成 |
| 5 | report/chart3_radar.png | 技术可行性雷达图 | — | ✅ 完成 |
| 6 | report/chart5_timeline.png | 对标项目技术演进时间线 | — | ✅ 完成 |

---

## 13. DEPENDENCIES

> ⚠️ 项目暂无运行时依赖，以下为规划

**Python** (规划):
- `verl` — RL训练框架 (GRPO/PPO)
- `trl` — HuggingFace RL训练（备选）
- `docker` — Docker SDK for Python
- `chromadb` — 向量数据库（技能库）
- `transformers` — 模型加载
- `torch` — 深度学习框架

**系统**:
- Docker 25+
- NVIDIA GPU (RTX 4090 / A100) 或 云GPU (Lambda Labs)
- CUDA 12.x

**硬件目标**:
- 开发/Phase 1: 单卡 RTX 4090 或 A100 80GB
- Phase 2-3: 单~双卡 A100 80GB

---

## 14. NOTES

### 关键数字

| 参数 | 值 | 来源 |
|------|-----|------|
| 最小可行模型 | 1.5B (0.5B 不具备自进化能力) | TinyZero |
| 性价比最优 | 3B | Tool-R0 |
| 单次训练成本 (1.5B) | $7 | TinyZero |
| Phase 1 总预算 | $50-100 | 估算 |
| Phase 2 总预算 | $200-500 | 估算 |
| 全周期预算 | $750-1600 | 估算 |
| 上下文窗口 (1.5B) | 32K tokens | Qwen2.5 |
| 二进制奖励 | +1 (成功) / 0 (失败) | 设计 |
| Echo Trap 监测指标 | 策略熵、梯度范数、多样性 | X-R1 |

### 性能预算

- 单次 REPL 推理延迟: < 2s (1.5B on A100)
- 训练步数 Phase 1: 200-400 steps
- 每步 batch size: 8
- 最大单次训练时长: 24h

### 关键风险

1. **零提示词启动**: 当前无成功先例，需 Phase 3 探索
2. **Echo Trap**: 小模型在 RL 后期策略崩溃，需多样性奖励
3. **容器逃逸**: 已验证 LLM Agent 可逃出 Docker，必须用 microVM
4. **Alignment Faking**: 自主进化中伪装对齐行为（12%→78%）

---

> 最后更新: 2026-05-04
> 项目阶段: Phase 0 — 研究规划完成，待进入 Phase 1 编码
