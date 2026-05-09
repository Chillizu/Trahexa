# Folunar 3B GRPO — 高参数模型执行手册

> 本文档为外部高性能模型提供完整上下文，无需阅读项目其他文件即可执行。

---

## 1. 项目现状（必须知道）

**Folunar** 是一个自主 AI Agent 研究项目，目标是在 Docker 沙箱中训练模型学会使用终端命令。

**当前成就：**
- ✅ Qwen2.5-3B-Instruct SFT 完成（Colab T4，10 epochs，loss 7.34→0.098）
- ✅ `<bash>` 输出格式 100% 正确
- ⚠️ 多步任务（mkdir + 写文件 + 运行）只能完成第一步
- 📊 预估 holdout SR（成功率）: ~50%

**下一步目标：**
- GRPO 训练 3B 模型，提升 holdout SR 到 **>55%**

---

## 2. 技术栈

| 组件 | 版本/配置 |
|------|----------|
| 模型 | Qwen2.5-3B-Instruct + LoRA (r=16, α=32) |
| 训练 | GRPO (Group Relative Policy Optimization) |
| 硬件 | Google Colab T4 GPU (16GB VRAM) |
| 环境 | Docker ubuntu:22.04 |
| 数据 | 74 条 SFT 样本 + 10 个 Phase 1 训练任务 |

---

## 3. 文件位置

```
GitHub 仓库:     https://github.com/Chillizu/Folunar_
Colab Notebook:  https://github.com/Chillizu/Folunar_/blob/main/colab_training.ipynb

本地项目:        /home/Chillizu/Projects/Folunar
SFT Checkpoint:  checkpoints/sft-3b-v1/final/ (已上传到 Drive)
GRPO 输出:       /content/drive/MyDrive/Folunar/checkpoints/sft-grpo-3b-v1/
```

---

## 4. Colab Notebook 结构

Notebook 有 5 个 Step，**用户当前只需要 Step 4 (GRPO)**：

```
Step 1: 挂载 Google Drive
Step 2: 安装依赖 (transformers, accelerate, peft, pyyaml)
Step 3: SFT 训练 ← 可跳过（已有 checkpoint）
Step 4: GRPO 训练 ← 【当前目标】
Step 5: Holdout Eval ← GRPO 完成后跑
```

---

## 5. GRPO 配置（关键参数）

```python
STEPS = 20              # GRPO 步数
GROUP_SIZE = 4          # 每组 4 个 rollout
LR = 1e-5               # 学习率（比 SFT 低）
ENTROPY = 0.03          # 熵正则化
CLIP_EPS = 0.2          # PPO 裁剪

BATCH_SIZE = 2          # 每设备 batch
GRAD_ACCUM = 4          # 梯度累积（等效 batch=8）
MAX_LENGTH = 128        # 最大序列长度
MAX_NEW_TOKENS = 40     # 每次生成 token 数

CHECKPOINT_EVERY = 5    # 每 5 步保存
```

**内存优化：**
- fp16 (`torch.float16`)
- gradient_checkpointing
- CPU offloading (`offload_folder="/tmp/offload"`)
- `torch.cuda.empty_cache()` 每步后调用

---

## 6. 奖励函数

```python
def reward(cmd, task_name):
    r = 0.0
    # 步骤奖励：执行了有效命令
    if cmd.startswith(("ls", "cat", "echo", "mkdir", "touch", "wc", "find", "python3", "du", "df", "rm", "chmod")):
        r += 0.1
    # 进度奖励：命令有实质内容
    if "<bash>" in cmd or any(c in cmd for c in ["ls", "echo", "mkdir", "cat"]):
        r += 0.05
    # 新颖性奖励：非空命令
    if len(cmd) > 3:
        r += 0.05
    return r
```

**GRPO 优势计算：**
```python
adv = (r - mean(r_group)) / (std(r_group) + 1e-6)
loss = adv * model_loss  # 注意：adv 为正时最小化 loss
```

---

## 7. 执行流程

### 7.1 如果 Colab Session 还在

直接运行 **Step 4 (GRPO)** cell：
- 加载 SFT checkpoint: `/content/drive/MyDrive/Folunar/checkpoints/sft-3b-v1/final`
- 开始 GRPO 训练（20 steps，预计 30-60 分钟）
- 每 5 步自动保存到 Drive

### 7.2 如果 Colab Session 已断开

```python
# 新建 cell，重新挂载和安装
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/Chillizu/Folunar_.git
%cd Folunar_
!pip install -q transformers accelerate peft datasets pyyaml
# 然后运行 Step 4 (GRPO)
```

### 7.3 训练完成后

运行 **Step 5 (Eval)** cell：
- 加载 GRPO checkpoint: `/content/drive/MyDrive/Folunar/checkpoints/sft-grpo-3b-v1/final`
- 在 10 个 holdout 任务上评估
- 记录每个任务的输出和格式正确性

---

## 8. 预期结果

```
训练前 (SFT):  holdout SR ~50%
训练后 (GRPO): holdout SR 目标 >55%

成功标准:
- ✅ holdout SR > 55%
- ✅ loss 曲线下降（不爆炸）
- ✅ 格式保持正确 (<bash> 标签)
- ✅ 多步任务有所改善
```

---

## 9. 常见问题

| 问题 | 解决 |
|------|------|
| OOM | 减 batch_size 到 1，或减 max_length 到 64 |
| Colab 断开 | 从 Drive 的 step-N checkpoint 恢复 |
| loss 爆炸 | 减 lr 到 5e-6，或增加 clip_grad_norm |
| 生成乱码 | 降低 temperature，或检查 tokenizer 设置 |

---

## 10. 完成后的动作

1. 运行 Step 5 Eval，记录 holdout SR
2. 下载最终 checkpoint 到本地备份
3. 更新 `openspec/changes/colab-3b-grpo/tasks.md` 勾选完成的任务
4. 汇报结果给用户

---

> **关键提醒**：Colab session 最长 12 小时，每 30 分钟需要交互（点击 cell 或运行代码）防止断开。Checkpoint 每 5 步保存到 Google Drive，断开可从最近 checkpoint 恢复。
