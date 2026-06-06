# PLAN.md — Folunar 完全体计划

> 最后更新: 2026-06-03
> 建一个在 Docker 沙箱里自主探索、自己思考、不依赖用户的 AI Agent

---

## 📌 目 标

一个能**自己运行**的系统：
- 每天在 Docker 沙箱里自主探索
- 自己思考怎么做（CoT），自己决定做什么（好奇心）
- 学到的技能不会忘（技能库）
- 不需要用户告诉它"下一步干嘛"

---

## 📊 硬件基线（实话实说）

| 项目 | 值 | 对计划的影响 |
|------|-----|------------|
| CPU | Core Ultra 9 185H (16C/22T, 5.1GHz) | 🟢 **强** — 1.5B 推理 ~1-3s/步，够用 |
| RAM | 30GB (24GB 可用) | 🟢 **足** — 1.5B fp32 ~6GB，余量 18GB+ |
| GPU | Intel Arc Graphics (集成，无独立显存) | 🔴 **不能 CUDA 训练** |
| Docker | ❌ 未安装 | 🔴 必须先装（`pacman -S docker`） |
| Ollama | ✅ gemma4:e4b (9.6GB) 已运行 | 🟢 强大的"老师"可直接用 |
| PyTorch | 2.12.0+cpu (venv) | 🟢 CPU 版就绪 |
| 磁盘 | 194GB 可用 | 🟢 模型和数据够放 |
| 网络 | 需要下载模型（~3GB） | 🟢 一次性的 |

**关键补充**: 30GB RAM 够 1.5B 模型全精度 fp32（~6GB）+ LoRA 训练（~2GB），不需要 4-bit 量化。直接跑 fp32 即可。

**一句话结论**: 推理和开发完全够用，训练靠 CPU 慢慢跑。不需要买任何硬件。

---

## 🔍 自检结果（写在计划前面的实话）

写计划前我把整个代码库审计了一遍，发现的问题：

| # | 问题 | 状态 | 影响 |
|---|------|------|------|
| 1 | **Docker 未安装** | ❌ | 整个沙箱层不能跑 |
| 2 | **sentence-transformers 未安装** | ✅ 已修 | 技能库/课程模块需要 |
| 3 | **phase1_tasks.yaml 注释说 10 个训练任务，实际 15 个** | ⚠️ 不影响运行 | 文档不一致 |
| 4 | **demo.py 硬编码了不存在的 v7 checkpoint** | ❌ | 直接跑会崩溃 |
| 5 | **train_gpu.py 全篇 CUDA 代码，CPU 需要改** | ⚠️ | 需要适配 |
| 6 | **没有任何 Ollama 调用代码** | ❌ | 需要新建模块 |
| 7 | **DeepSeek-R1-Distill 用 `<think>` 标签，现有代码用 `<thought>`** | ⚠️ | 训练后统一 |
| 8 | **self_play.py 和 experience_buffer.py 从未运行过** | ⚠️ | 逻辑未验证 |
| 9 | **colab_training.ipynb / setup_lambda.py 标注废弃** | ⚠️ | 文档清理 |

计划会逐步解决以上所有问题。

---

## 🏗️ 架构总览

```
┌─────────────────────────────────────────────────────────┐
│                   🧠 元认知层                            │
│  ┌────────────┐  ┌───────────┐  ┌──────────────────┐   │
│  │ CoT 推理   │  │ 好奇心模块  │  │ 自我目标生成      │   │
│  │ 想→做→验→学│  │ 预测误差    │  │ 自己找事做        │   │
│  │            │  │ +新颖性    │  │                  │   │
│  └─────┬──────┘  └─────┬─────┘  └────────┬─────────┘   │
│        └───────────────┼──────────────────┘             │
└────────────────────────┼────────────────────────────────┘
                         │
┌────────────────────────┼────────────────────────────────┐
│                    🔄 行动循环                           │
│  观测环境 → 思考(CoT) → 决策 → 行动(bash) → 观测结果    │
│                             ↕                           │
│  奖励信号(任务+好奇心+新颖性) → 经验池 → 学习更新        │
└─────────────────────────────────────────────────────────┘
                         │
┌────────────────────────┼────────────────────────────────┐
│                    🛠️ 能力层                            │
│  Bash 操作 │ 文件系统 │ 外部搜索(man/help) │ 技能库     │
└─────────────────────────────────────────────────────────┘
                         │
┌────────────────────────┼────────────────────────────────┐
│                    🌍 环境层                            │
│  Docker Sandbox (ubuntu:22.04, network=none 隔离)       │
│  三个沙箱 API: execute_bash / file_edit / finish       │
└─────────────────────────────────────────────────────────┘
```

**训练架构（大小模型协同）**:

```
                    🧑‍🏫 老师: gemma4:e4b (Ollama)
                    "已经很强了，用来教学生"
                   /        |         \
         生成 CoT 数据    评估/打分    兜底救援
              ↓            ↓            ↓
        🐣 学生: DeepSeek-R1-Distill-Qwen-1.5B
              (你要训练的模型，CPU LoRA，fp32 够用)
              ↓
         🏗️ Docker 沙箱
              (执行命令，反馈结果)
```

---

## 🗺️ 三阶段计划

### Phase 0 — PoC: 让东西跑起来（2-3 天）

**目标**: 不管用什么模型，先把整个链条走通一遍。

```
Ollama(gemma4) → 思考 → 输出命令 → Docker 执行 → 看结果 → 再思考…
```

| 步骤 | 做什么 | 验证标准 |
|------|--------|---------|
| 0.1 | 安装 Docker 并启动服务 | `docker run hello-world` 成功 |
| 0.2 | 写 `ollama_client.py` 调用 gemma4 API | 能从 Python 拿到模型回复 |
| 0.3 | 写 `poc_loop.py`：Ollama 思考 → Docker 执行 → 循环 | 5 步连续 bash 执行成功 |
| 0.4 | 验证 ActionParser、RewardFunction 和管道集成 | 解析正确、奖励计算正确 |
| 0.5 | 用 gemma4 跑一遍 Phase 1 的 holdout 任务 | 记录 gemma4 的"满分表现"作为基线 |

**交付物**:
- `scripts/poc_loop.py` — 端到端 PoC 脚本
- `train/ollama_client.py` — Ollama API 封装
- gemma4 在 10 个 holdout 任务上的基准分数（作为学生模型的目标）

---

### Phase 1.5 — 轻量 SFT：只教格式（1 天）

**目标**: 让模型学会 `<thought>+<bash>` 输出格式，不教具体命令内容。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 1.1 | ✅ 下载 DeepSeek-R1-Distill-Qwen-1.5B | 已完成 |
| 1.2 | ✅ 数据生成器 + 参数随机化 | 已完成 |
| 1.3 | ✅ 首轮 SFT 训练（250 条，已跑完） | 已完成 |
| 1.4 | 生成 ~100 条超多样化格式数据，覆盖 30+ 不同命令 | ~15 分钟 |
| 1.5 | SFT 训练（1 epoch，只教格式不教内容） | ~1 小时 |
| 1.6 | 验证格式正确率 > 90% | ~10 分钟 |

**数据策略**: 每条数据用不同命令，故意让模型**不能死记硬背**
```
# 不用重复同一命令
ls -la / echo hello / find . -name "*.py" / grep root / wc -l /
touch file / mkdir dir / cat file / head -5 / tail -3 /
du -sh / df -h / date / pwd / whoami / sort / uniq /
... 30+ 种，每条只用一次
```
**核心**: 让模型学会通用格式 `<thought>xxx</thought>\n<bash>xxx</bash>`，不学具体映射。

---

### Phase 1.6 — GRPO：在试错中学习工具（3-5 天）

**目标**: 不给标准答案，模型在沙箱里自己试→错→试→对，理解命令的**效果**而非文本关联。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 1.6.1 | 写 `train_grpo.py`：GRPO 训练循环 | ~2 小时 |
| 1.6.2 | 定义 Phase 1 奖励函数（exit_code + 格式 + 新颖性） | ~30 分钟 |
| 1.6.3 | 运行 GRPO 训练（20-40 steps，每组 4 个 rollout） | **~3-6 小时** |
| 1.6.4 | 评估 holdout SR | ~30 分钟 |
| 1.6.5 | 不足预期则补步数重训 | 迭代 |

**GRPO 流程**:
```
① 给任务: "看看 /etc 目录里有什么"
② 模型生成 4 种不同回答（rollout）:
   cat /etc  → exit=1 ❌ 奖励 -0.1
   ls /etc   → exit=0 ✅ 奖励 +1.0
   find /etc → exit=0 ✅ 奖励 +0.8
   echo /etc → exit=0 ❌ 但没做事 奖励 +0.0
③ GRPO 算优势:
   ls 比平均好很多 → 强正向
   echo 比平均差 → 负向
④ 模型更新: 倾向输出 ls/find 这样的命令
⑤ 下一轮: 模型会试试 ls -la, ls -l, find . -name...
```

---

### Phase 2 — 好奇心驱动探索

**目标**: 不给任务，模型自己会主动探索环境。

**前提**: Phase 1.6 后模型已熟练掌握 20+ 命令。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 2.1 | 实现好奇心模块（预测误差 + 新颖性） | ~1 天 |
| 2.2 | 集成到 GRPO 奖励中（curiosity_weight=0.3） | ~2 小时 |
| 2.3 | 无任务探索测试：沙箱里放个新文件，模型会不会自己去看 | ~1 天 |
| 2.4 | 自我目标生成（"我想知道那个文件是什么"） | ~2 天 |

---

### Phase 3 — 转向 Base 模型 + 完全自主

**目标**: 彻底脱离指令跟随模式，模型自主设定目标和探索。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 3.1 | 切换到 Qwen2.5-1.5B-Base（无指令偏见） | ~1 天 |
| 3.2 | Base + GRPO 完整训练（可能需要云 GPU） | ~$5-10 |
| 3.3 | 长时间自主运行测试（8h+ 无人干预） | 持续 |

**数据格式**:
```
每条训练样本包含:
  <thought>我需要在当前目录创建 hello.txt。
  可以用 echo 重定向来写文件。
  echo 'hello world' > hello.txt 正好满足要求。</thought>
  <bash>echo 'hello world' > hello.txt</bash>
```

**随机参数示例**（解决"背死书"问题）:
```python
# 不是教它"ls -la"
# 而是教它"ls"可以搭配各种参数
[ls, ls -l, ls -la, ls -lt, ls -lh, ls -R, ls -lS, ls -ltr, ls -1, ls -d */]
# 训练时随机选，验证时用没见过的组合
```

**交付物**:
- `scripts/train_local.py` — CPU 本地训练脚本
- `scripts/data_generator.py` — 利用 gemma4 生成训练数据
- `scripts/param_generator.py` — 命令参数随机化
- 学生模型 checkpoint（sft-local-v1）
- holdout SR 报告

---

### Phase 2 — 加入好奇心（1-2 周）

**目标**: Agent 不用给任务也会主动探索环境。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 2.1 | 实现 `train/curiosity.py`（预测误差 + 新颖性） | ~1 天 |
| 2.2 | 集成到 `train/reward.py` 的奖励计算中 | ~2 小时 |
| 2.3 | 集成到行动循环（探索 vs 利用 平衡） | ~1 天 |
| 2.4 | 写测试：Agent 在无任务时是否会主动 ls/探索 | ~半天 |
| 2.5 | 扩展到"命令新颖性"——主动用没用过的命令 | ~1 天 |
| 2.6 | CPU GRPO 训练（让好奇心信号驱动学习） | 过夜跑 |

**好奇心实现**:
```python
class CuriosityModule:
    def prediction_error(self, state_before, action, state_after) -> float:
        """模型预测 ≈ 实际 → 不好奇
           模型预测 ≠ 实际 → 好奇"""
        return distance(predicted, actual)

    def state_novelty(self, state) -> float:
        """这个状态见过很多次 → 不好奇
           这个状态第一次见 → 好奇"""
        return 1 - max_similarity_to_memory

    def command_novelty(self, command) -> float:
        """没用过的命令 → 好奇"""
        return command not in self.command_history
```

**交付物**:
- `train/curiosity.py` — 好奇心模块
- 更新后的 `train/reward.py`
- 好奇心驱动探索的演示日志

---

### Phase 3 — 迈向自主（2-4 周）

**目标**: Agent 能在沙箱里自主运行，自己设目标、自己学技能、自己改进。

| 步骤 | 做什么 | 预计耗时 |
|------|--------|---------|
| 3.1 | 自我目标生成（"我还不知道 X，去学一下"） | ~2 天 |
| 3.2 | 外部知识获取（man/help 自动阅读） | ~1 天 |
| 3.3 | 完整的自对弈循环（self_play.py 验证和修复） | ~3 天 |
| 3.4 | 切换到 Qwen2.5-1.5B-Base（去掉最后一点"助手"惯性） | ~1 天 |
| 3.5 | 全 GRPO 训练（可能需要云 GPU 加速） | ~$5-10 |
| 3.6 | 长时间自主运行测试（8+ 小时无人干预） | 持续 |

**交付物**:
- 完整自对弈循环
- Base 模型 GRPO checkpoint
- 8h+ 自主运行日志
- 技能库积累 10+ 可用技能

---

## 📋 每步的验证标准

| 阶段 | 验证方式 | 硬性指标 |
|------|---------|---------|
| **P0.1** | `docker run hello-world` | ✅ 成功 |
| **P0.3** | PoC 循环脚本连续执行 | ✅ 10 步 bash 不崩 |
| **P0.5** | gemma4 跑 holdout 任务 | ✅ 基线 SR 记录 |
| **P1.6** | SFT 训练完成 | ✅ loss < 0.1 |
| **P1.7** | holdout 评估 | ✅ SR > 60% |
| **P2.1** | 好奇心信号测试 | ✅ 新状态比旧状态好奇 |
| **P2.4** | 无任务探索测试 | ✅ Agent 主动 ls |
| **P3.5** | Base 模型 GRPO | ✅ SR > 70% |
| **P3.6** | 长时间自主运行 | ✅ 8h 无人干预 |

---

## ⚠️ 风险清单

| 风险 | 可能性 | 影响 | 缓解方案 |
|------|--------|------|---------|
| CPU 训练太慢，迭代不动 | 🟡 中 | 🟡 开发效率低 | 白天开发/调代码，晚上睡觉前跑训练 |
| DeepSeek-R1-Distill CoT 格式不适应 | 🟢 低 | 🟢 不影响 | SFT 数据用 `<thought>` 标签，模型会学会 |
| 1.5B 模型能力不够 | 🟡 中 | 🟡 达不到高难度任务 | 分散到简单任务，逐步提升 |
| Docker 沙箱安全风险 | 🟢 低 | 🟢 隔离的 | network=none，只给文件系统权限 |
| 数据生成质量差（gemma4 乱出命令） | 🟢 低 | 🟢 过滤即可 | 验证命令合法性后再加入训练集 |
| 好奇心系统导致行为随机化 | 🟡 中 | 🟡 训练不稳定 | 加入课程引导，控制好奇心权重 |
| **最大风险: 战线拉太长失去动力** | 🔴 高 | 🔴 项目烂尾 | **保持 P0 只花 2-3 天，快速看到成果** |

---

## 📐 代码变更清单

新建文件:

```
train/ollama_client.py      — Ollama API 封装
train/curiosity.py          — 好奇心模块
scripts/poc_loop.py         — Phase 0 PoC 循环
scripts/data_generator.py   — 利用 gemma4 生成训练数据
scripts/param_generator.py  — 命令参数随机化
scripts/train_local.py      — CPU 本地训练脚本（从 train_gpu.py 改编）
```

修改文件:

```
train/reward.py             — 加入好奇心奖励
config/phase1_tasks.yaml    — 修复注释（15 不是 10）
AGENTS.md                   — 保持同步更新
scripts/train_gpu.py        — 标注为"云 GPU 用，本地请用 train_local.py"
scripts/demo.py             — 修复硬编码路径或标注待重写
```

废弃（不删，但标注 DEPRECATED）:

```
colab_training.ipynb        — 标记 DEPRECATED，我们用本地训练
scripts/setup_lambda.py     — 标记 DEPRECATED，我们用本地训练
AGENTS_COLAB_GRPO.md        — 标记 DEPRECATED，我们用本地训练
```

执行:
```bash
cd ~/Projects/Folunar_
echo "DEPRECATED — 见 PLAN.md" | cat - colab_training.ipynb > /tmp/tmp && mv /tmp/tmp colab_training.ipynb
```

（上面这句是示意，实际保留原文件内容不动，只在开头加一行注释。）

---

## 💰 成本预估

| 项目 | 成本 | 频率 |
|------|------|------|
| 训练用电 | ~$0.10/小时 | 每周 ~10-20 小时 = ~$1-2 |
| 模型下载 | 0 | 一次性 |
| Ollama 推理用电 | ~$0.05/小时 | 开发时持续 |
| **云 GPU（可选）** | **~$5/次** | **仅在急需 GRPO 加速时** |
| **总计** | **~$5-15** | **整个项目周期** |

---

## 📌 一句话路线图

```
2 天 ─── PoC: Ollama + Docker 走通管道（今晚就能开始）
1 周 ─── SFT: 学生模型学会思考+执行
2 周 ─── 好奇心: Agent 主动探索环境
1 月 ─── Base + GRPO: 开始看到真正的自主行为
```

---

## ✅ 下一步（今晚就能做的）

```
[ ] pacman -S docker      ← 装 Docker
[ ] systemctl start docker
[ ] docker run hello-world
[ ] huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
[ ] 写 20 行 Python 调 Ollama API 拿到 gemma4 回复
[ ] 把回复里的 bash 命令丢到 Docker 里执行
```

要开始吗？
