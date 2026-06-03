# AGENTS.md — Folunar 项目 AI Agent 参考手册

> 所有 AI agent 的第一读入点。自包含、无歧义、可操作。
> 最后更新: 2026-06-03
> **详细执行计划见 `PLAN.md`**，本文件为知识库参考
> 项目阶段: Phase 0 — PoC：先让东西跑起来

---

## 1. PROJECT OVERVIEW

**Folunar** — 「自主 AI Agent」研究与实施项目。

目标是构建一个在 Docker 沙箱中自主思考（CoT）、主动探索（好奇心）、不断学习（技能库）、不依赖用户提示词的 AI Agent。

**核心理念**: 小模型（1.5B）+ 大小模型协同（gemma4 老师 + DeepSeek-R1 学生）+ 纯 CPU 本地训练 + Docker 沙箱 = 自主数字生命。

**技术栈**:
- 🧑‍🏫 **老师**: gemma4:e4b (Ollama, 9.6B, 已运行)
- 🐣 **学生**: DeepSeek-R1-Distill-Qwen-1.5B（原生 CoT，Qwen2.5 架构）
- 🏋️ **训练**: CPU LoRA fp32（30GB RAM 够用）
- 🏗️ **环境**: Docker Sandbox (ubuntu:22.04)
- 💾 **记忆**: ChromaDB 技能库
- 🎯 **驱动**: 好奇心系统（预测误差 + 新颖性）

**硬件**:
- CPU: Core Ultra 9 185H (16C/22T, 5.1GHz)
- RAM: 30GB ✅ fp32 训练够用
- GPU: Intel Arc（集成，不用）
- **放弃 Colab / 云 GPU**，全本地运行

**关键数字**:
| 参数 | 值 |
|------|-----|
| 最小可行模型 | 1.5B (0.5B 不具备自进化能力) |
| 性价比最优 | 3B |
| 单次训练成本 (1.5B) | $7 (Colab) |
| Phase 1 总预算 | $50-100 |
| 全周期预算 | $750-1600 |
| 上下文窗口 | 32K tokens (Qwen2.5) |
| 训练步数 Phase 1 | 200-400 steps |
| 当前数据量 | 74 条 SFT 样本 + 20 个 Phase 1 任务 (10 train + 10 holdout) |
| 当前 holdout SR | ~50% (SFT only, 3B) |
| GRPO 目标 SR | >55% |

---

## 2. STRUCTURE

```
Folunar_/
├── .gitignore                       # Git 忽略规则
├── AGENTS.md                        # 本文件
├── AGENTS_COLAB_GRPO.md             # Colab GRPO 执行手册（外部模型用）
├── colab_training.ipynb             # Colab 训练 Notebook（5 Steps）
├── requirements.txt                 # pip freeze 全量依赖（115 个包）
├── config/                          # 训练配置
│   ├── ablations.toml               # Ablation 实验配置（LR×entropy 组合）
│   ├── phase1_tasks.yaml            # Phase 1 任务集（10 train + 10 holdout）
│   └── phase2_self_play.yaml        # Phase 2 自对弈配置
├── scripts/                         # 入口脚本
│   ├── demo.py                      # 五层架构综合演示
│   ├── train_gpu.py                 # GPU 训练脚本（SFT + GRPO）
│   ├── eval_model.py                # 模型评估
│   ├── setup_lambda.py              # Lambda Labs 环境安装
│   └── colab_training.ipynb         # Colab 训练 Notebook
├── sandbox/                         # 沙箱环境层
│   ├── docker_env.py                # Docker sandbox 管理器
│   └── action_parser.py             # LLM 输出 → Action 解析器
├── train/                           # RL 训练层
│   ├── reward.py                    # 分层奖励函数（Phase 1/2/3）
│   ├── skill_store.py               # ChromaDB 技能向量存储
│   ├── skill_extractor.py           # 轨迹→技能提取器
│   ├── task_generator.py            # LLM 驱动的任务生成
│   ├── self_play.py                 # 自对弈训练循环
│   └── experience_buffer.py         # 经验回放缓冲区
├── eval/                            # 评估层
│   ├── task_evaluator.py            # 任务评估器
│   └── task_types.py                # 任务类型与验证器
├── curriculum/                      # 课程驱动层
│   └── auto_curriculum.py           # ZPD 自动课程调度
├── data/                            # 训练数据
│   └── terminal_sft_extended.jsonl  # 74 条 SFT 样本
├── docs/                            # 部署文档
│   └── LAMBDA_DEPLOY.md             # Lambda Labs 部署指南
└── report/                          # 研究报告
    ├── report.md                    # 深度可行性研究报告（425行）
    ├── 自主进化AI_Agent优化实施方案.md  # 三阶段实施方案
    ├── chart1_model_performance.png
    ├── chart2_cost_comparison.png
    ├── chart3_radar.png
    └── chart5_timeline.png
```

---

## 3. 当前实现状态

### ✅ 已实现

| 组件 | 状态 | 说明 |
|------|------|------|
| `DockerSandbox` | ✅ 完整 | 容器生命周期 + 3 种沙箱 API: `execute_bash`/`file_edit`/`finish` |
| `ActionParser` | ✅ 完整 | `<bash>`/`<file_edit>`/`<finish/>` + 容错解析 + thought 提取 |
| `RewardFunction` | ✅ 完整 | Phase 1~3 分层奖励，step-level + episode-level |
| `SkillStore` | ✅ 完整 | ChromaDB 向量存储，含 dedup/LRU 驱逐/检索/统计 |
| `SkillExtractor` | ✅ 完整 | 从成功轨迹中提取可复用 skill |
| `TaskGenerator` | ✅ 完整 | LLM 驱动的任务生成 + 多样性过滤 |
| `Curriculum` | ✅ 完整 | ZPD 自动课程调度器 |
| `AutoCurriculum` | ✅ 完整 | SDPL / MSE / ZPD_RAND 三种驱动策略 |
| `TaskEvaluator` | ✅ 完整 | 多类型验证器（file_content_match, script_output 等） |
| `train_gpu.py` | ✅ 完整 | GPU 训练脚本（SFT + GRPO + LoRA + holdout eval） |
| `demo.py` | ✅ 完整 | 五层架构端到端演示脚本 |
| SFT 训练 (Colab) | ✅ 完成 | Qwen2.5-3B-Instruct, 10 epochs, loss 7.34→0.098 |
| Colab Notebook | ✅ 完成 | 5 步：挂载→安装→SFT→GRPO→Eval |
| Docker 支持 | ✅ 就绪 | ubuntu:22.04 镜像，network/memory/cpu 可配 |

### ⚠️ 部分完成 / 待优化

| 组件 | 状态 | 说明 |
|------|------|------|
| GRPO 训练 | ⚠️ 简化版 | `train_gpu.py` 中 GRPO 是简化版（非完整 rollout 循环） |
| Self-play | ⚠️ 骨架 | `self_play.py` 已创建，需验证 |
| Experience buffer | ⚠️ 骨架 | `experience_buffer.py` 已创建，需验证 |
| holdout SR | ⚠️ ~50% | SFT 后多步任务只能完成第一步 |
| `<bash>` 格式 | ✅ 100% 正确 | 但多步推理链不足 |

### ❌ 未实现

| 组件 | 说明 |
|------|------|
| Phase 1 全量训练 | 需要配置 Docker + GPU 环境运行 |
| Phase 2 (自对弈) | 依赖 Phase 1 完成 |
| Phase 3 (零提示) | 依赖 Phase 2 完成 |
| Docker microVM 安全 | 当前用 Docker 桥接，未用 gVisor/Firecracker |
| 网络隔离 | Django sandbox 仅 `network="none"` 配置可用 |

---

## 4. 五层架构

```
┌─────────────────────────────────────────┐
│  驱动层: 自动课程 + 好奇心（CDE/PPL）      │
│  └─ curriculum/auto_curriculum.py        │
├─────────────────────────────────────────┤
│  记忆层: ChromaDB + JSON 状态机           │
│  └─ train/skill_store.py                │
│  └─ train/skill_extractor.py            │
├─────────────────────────────────────────┤
│  环境层: Docker 沙箱 (bash/file_edit/finish) │
│  └─ sandbox/docker_env.py               │
│  └─ sandbox/action_parser.py            │
├─────────────────────────────────────────┤
│  RL层: GRPO/PPO (veRL/TRL)              │
│  └─ train/reward.py                     │
│  └─ train/self_play.py                  │
│  └─ train/experience_buffer.py          │
├─────────────────────────────────────────┤
│  模型层: Qwen2.5-1.5B/3B (Instruct→Base)  │
│  └─ scripts/train_gpu.py                │
│  └─ scripts/demo.py                     │
└─────────────────────────────────────────┘
```

### 核心数据流

```
环境状态 → 观察编码(状态层) → LLM 推理 → Action(bash/file_edit)
    ↑                                          ↓
    └──── 奖励信号 ←─── 任务验证 ←─── Docker 执行
                             ↓
                       经验池 → GRPO 更新模型
```

---

## 5. 关键模块详解

### 5.1 DockerSandbox (`sandbox/docker_env.py`)

```python
config = DockerSandboxConfig(
    image="ubuntu:22.04",
    network="bridge",          # Phase 1: "none" 隔离
    memory_limit="8g",
    cpu_limit=4,
    timeout_per_action=60,
    workspace_dir="/home/agent_user/workspace",
)
sandbox = DockerSandbox(config)
sandbox.start()

# 三种 API
await sandbox.execute("bash", "ls -la", None)
await sandbox.execute("file_edit", "hello world", path="hello.txt")
await sandbox.execute("finish", "", None)

state = sandbox.get_state()  # → EnvironmentState(cwd, files, changes, ...)
sandbox.stop()
```

### 5.2 ActionParser (`sandbox/action_parser.py`)

| Tag | 匹配 | 优先级 |
|-----|------|--------|
| `<finish/>` | `FINISH` | 最高 |
| `<file_edit path="...">...</file_edit>` | `FILE_EDIT` | 中 |
| `<bash>command</bash>` | `BASH` | 低 |

容错特性：
- 自动修复不完整 XML 标签
- 自然语言回退（以常见 bash 命令开头时）
- `<thought>` 提取：`extract_thought_and_action(text) → (thought, action)`

### 5.3 RewardFunction (`train/reward.py`)

| 阶段 | 主奖励 | 辅助奖励 |
|------|--------|----------|
| Phase 1 | 二进制 +1/0 | step_success(0.1) + progress(0.05) + novelty(0.05) - repeat(0.05) - format_error(0.1) |
| Phase 2 | 同上 | + curiosity(0.3) + curriculum(0.2) + diversity(0.1) + self-play 质量 |
| Phase 3 | 0 | curiosity(0.6) + diversity(0.4) |

### 5.4 SkillStore (`train/skill_store.py`)

- 后端: ChromaDB PersistentClient
- 嵌入: sentence-transformers `all-MiniLM-L6-v2`
- 检索: cosine similarity top-k
- 去重: 相似度 > 0.95 视为重复
- 驱逐: LRU (use_count 最低)
- 容量: 默认 10000 条

### 5.5 GPU Training (`scripts/train_gpu.py`)

用法:
```bash
python3 scripts/train_gpu.py \
  --model models/Qwen2.5-3B-Instruct \
  --sft-data data/terminal_sft_extended.jsonl \
  --output checkpoints/sft-grpo-3b-v1 \
  --epochs 10 --grpo-steps 40 --batch 16 --lr 1e-4 --lora-r 16 --fp16
```

默认参数: epochs=10, lr=1e-4, batch=16, lora-r=16, grpo-steps=40, eval-every=5

### 5.6 Demo (`scripts/demo.py`)

端到端五层架构演示:
```bash
python3 scripts/demo.py --episodes 3 --steps-per-ep 8
```

### 5.7 Colab GRPO (`AGENTS_COLAB_GRPO.md`)

关键配置:
```python
STEPS = 20
GROUP_SIZE = 4
LR = 1e-5
ENTROPY = 0.03
CLIP_EPS = 0.2
BATCH_SIZE = 2
GRAD_ACCUM = 4
MAX_LENGTH = 128
MAX_NEW_TOKENS = 40
```

---

## 6. 任务集 (Phase 1)

来源: `config/phase1_tasks.yaml`

### 训练任务 (10, 训练时可见)

| ID | 类别 | 难度 | 说明 |
|----|------|------|------|
| create_file_simple | file_ops | 1 | 创建 hello.txt |
| list_and_redirect | file_ops | 1 | 列出 .txt 文件并保存 |
| check_python | system | 2 | 验证 Python3 版本 |
| count_lines | file_ops | 2 | 统计 /etc/passwd 行数 |
| nested_dirs | file_ops | 2 | 创建 a/b/c/d 目录结构 |
| env_var | system | 2 | 打印 HOME 变量 |
| find_and_grep | search | 3 | 搜索含 'root' 的文件 |
| calc_size | system | 3 | 计算 /bin 目录大小 |
| write_and_run_script | scripting | 4 | 编写 Python 加法脚本 |
| multi_step_project | composite | 4 | 创建项目目录结构 |

### Holdout 任务 (10, 训练时不可见)

| ID | 难度 | 变体 |
|----|------|------|
| create_file_variant | 1 | greeting.txt / 'bonjour le monde' |
| list_filter_variant | 1 | .py 文件 |
| check_python3_variant | 2 | version_info.txt |
| count_lines_variant | 2 | /etc/group |
| nested_dirs_variant | 2 | x/y/z/w / hidden.txt |
| env_var_variant | 2 | PATH 变量 |
| find_grep_variant | 3 | 搜索 'system' |
| calc_size_variant | 3 | /lib 目录 |
| write_and_run_variant | 4 | multiply.py / 7*9=63 |
| multi_step_variant | 4 | app/utils + app/data |

### Ablation 配置 (`config/ablations.toml`)

| 实验名 | LR | Entropy |
|--------|----|---------|
| lr5e6_ent003 | 5e-6 | 0.03 |
| lr5e6_ent005 | 5e-6 | 0.05 |
| lr1e5_ent003 | 1e-5 | 0.03 |
| lr1e5_ent005 | 1e-5 | 0.05 |

---

## 7. CONVENTIONS

### 7.1 文档规范
- 中文为主要语言，技术术语保留英文
- Markdown 格式，表格优先于段落

### 7.2 代码规范
- 语言: Python 3.11+
- 格式化: Black + isort
- 类型检查: mypy (strict mode)
- 测试: pytest
- 环境管理: venv (`.venv/`)

### 7.3 命名约定
| 范围 | 风格 |
|------|------|
| 文件 | `snake_case.py` |
| 类 | `PascalCase` |
| 函数/变量 | `snake_case` |
| 常量 | `UPPER_SNAKE_CASE` |
| 私有 | `_prefix` |

### 7.4 Git Workflow

- 分支策略: `main` ← `develop` ← `feat/*`, `fix/*`, `research/*`
- 双树策略: 只在 `dev` 上 commit，milestone 完成 squash-merge 到 `main`；**决不 push dev**
- Commit 格式: `type(scope): description`
- Types: `feat`, `fix`, `docs`, `research`, `refactor`, `test`, `chore`, `exp`
- 规则: 每个任务一个分支，有意义的改动后立即 commit，强制 `pytest && mypy` 通过

### 7.5 反模式
- ❌ 在生产环境运行未隔离的 Agent（必须用 gVisor/Firecracker）
- ❌ 给沙箱 Agent 开放外网访问（`--network none`）
- ❌ 跳过安全审计直接部署
- ❌ 在 Base 模型上直接期望有意义输出
- ❌ 忽略 Echo Trap 监控（策略熵/梯度范数/多样性指标）

---

## 8. COMMANDS

```bash
# 环境
cd ~/Projects/Folunar_
source .venv/bin/activate

# 训练
python3 scripts/train_gpu.py --model Qwen/Qwen2.5-3B-Instruct \
  --sft-data data/terminal_sft_extended.jsonl \
  --output checkpoints/sft-grpo-3b-v1 \
  --epochs 10 --grpo-steps 40 --batch 16 --fp16

# 演示
python3 scripts/demo.py --episodes 3 --steps-per-ep 8

# 评估
python3 scripts/eval_model.py --checkpoint checkpoints/sft-grpo-3b-v1/best \
  --model-id Qwen/Qwen2.5-3B-Instruct --samples 5

# 测试
pytest eval/ -v
mypy sandbox/ train/

# Lambda Labs 部署
rsync -avz --exclude='.git' --exclude='models' --exclude='checkpoints' \
  --exclude='logs' --exclude='data/skills*' --exclude='.venv' \
  ~/Projects/Folunar_/ ubuntu@xxx.xxx.xxx.xxx:~/Folunar/
```

---

## 9. DEPENDENCIES

### Python (核心)
- `transformers` — 模型加载与训练
- `torch` — 深度学习框架 (CPU 版已安装, GPU 需重装)
- `peft` — LoRA 微调
- `chromadb` — 向量数据库 (技能库)
- `pyyaml` — YAML 配置解析
- `docker` — Docker Python SDK (沙箱)
- `datasets` — HuggingFace 数据集
- `accelerate` — 分布式训练
- `sentence-transformers` — 文本嵌入 (skill_store)

### 开发工具
- `black`, `isort`, `mypy`, `pytest`

### 系统
- Docker 25+
- CUDA 12.x (训练机)
- GPU: RTX 4090 / A100 / T4 (Colab)

---

## 10. 已知问题 & 待办

| 问题 | 影响 | 状态 |
|------|------|------|
| GRPO 训练简化版 | 非完整 rollout 循环 | ⚠️ 需实现完整 GRPO |
| Docker 沙箱依赖本地 Docker | 部署复杂 | ⚠️ 已知 |
| SFT 数据仅 74 条 | 太少 | ⚠️ 需扩充 |
| holdout SR ~50% | 多步任务失败 | ⚠️ 正在改善 |
| `<bash>` tag 格式正确但推理链不足 | 多步任务只能走第一步 | ⚠️ 待 GRPO 解决 |
| 无法使用完整 ChromaDB + sentence-transformers | CPU 环境重 | ⚠️ 已知 |

---

## 11. 三阶段路线图

| 阶段 | 时间 | 模型 | 预算 | 核心目标 |
|------|------|------|------|---------|
| Phase 1 | 3-6月 | Qwen2.5-1.5B-Instruct | $50-100 | 基础闭环验证，70%+ 任务自主完成 |
| Phase 2 | 6-12月 | 1.5B→3B | $200-500 | 自对弈+技能库+自动课程 |
| Phase 3 | 12月+ | Base 模型 | $500-5000 | 开放式自主探索，最小提示启动 |

---

## 12. 关键设计哲学

- **渐进式松绑**: 不从"零提示"硬启动，从 Instruct+最小提示→自对弈→Base 逐步过渡
- **分层奖励架构**: 二进制主奖励 + 好奇心 + 课程 + 多样性辅助奖励
- **状态层观察编码**: 不喂原始终端输出，用结构化快照减轻模型负担
- **技能库复用**: 习得能力编码为可执行 Python 函数存入 ChromaDB
- **每个阶段独立可替换**: 模型/RL算法/环境/记忆 都是可插拔模块
