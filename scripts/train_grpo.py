#!/usr/bin/env python3
"""Phase 1.6 — GRPO: 模型在沙箱里试错学工具

不给标准答案，模型自己尝试 → 失败 → 奖励低 → 换一个 → 成功 → 奖励高
通过组内对比学会什么命令有效。

Usage:
  python3 scripts/train_grpo.py --model checkpoints/student-v1/final --steps 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from train.experience_buffer import compute_grpo_advantages


# ── Tasks for GRPO ────────────────────────────────────────────────

TASKS = [
    # 基础探索
    "看看当前目录里有什么",
    "列出所有文件，包括隐藏文件",
    "查看 /etc 目录下有哪些文件",
    "看看 /tmp 目录里有什么",
    "显示当前工作目录的路径",
    # 文件操作
    "创建一个名为 test.txt 的空文件",
    "创建一个叫 mydata 的目录",
    "创建嵌套目录 a/b/c",
    "创建一个文件，内容为 'hello world'",
    "复制 /etc/hostname 到当前目录",
    # 查看文件内容
    "查看 /etc/hostname 的内容",
    "查看 /etc/os-release 的内容",
    "看看 /etc/passwd 的前几行",
    "看看 /etc/passwd 的最后几行",
    # 搜索和统计
    "统计 /etc/hostname 的文件大小",
    "统计 /etc/passwd 有多少行",
    "在 /etc 下找所有 .conf 文件",
    "找当前目录下大于 1KB 的文件",
    "检查系统中 Python3 在哪里",
    # 系统信息
    "查看当前系统已运行了多久",
    "查看磁盘使用情况",
    "查看当前日期和时间",
    "查看 /bin 目录占了多少空间",
    "查看当前登录用户",
    "查看系统内核版本",
    # 组合任务
    "创建目录 project/src 和 project/tests",
    "创建一个脚本，打印 'Hello from agent'，然后运行它",
    "列出 /etc 下的 .conf 文件，统计有多少个",
    "在 /tmp 下找一个文件，看看它的内容",
    "看看当前目录和 /tmp 目录有什么不同",
]


def parse_action(text: str) -> tuple[str, str]:
    """Parse model output into (thought, bash_command)."""
    # Extract thought
    thought = ""
    m = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
    if m:
        thought = m.group(1).strip()
    
    # Extract bash command
    m = re.search(r"<bash>(.*?)</bash>", text, re.DOTALL)
    if m:
        return thought, m.group(1).strip()
    
    return thought, ""


def compute_reward(exit_code: int, stdout: str, has_bash: bool, has_thought: bool) -> float:
    """GRPO reward: exit code + format bonus."""
    reward = 0.0
    
    # Main task reward
    if exit_code == 0:
        reward += 1.0
    else:
        reward -= 0.2
    
    # Format bonus
    if has_bash:
        reward += 0.1
    if has_thought:
        reward += 0.05
    
    # Empty command penalty
    if not has_bash:
        reward -= 0.5
    
    return reward


async def run_rollout(
    model, tokenizer, task: str, device: str
) -> dict:
    """Run one rollout: generate → execute → reward."""
    # Generate
    prompt = f"Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n{task}\n> "
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=48, do_sample=True,
            temperature=0.9, top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    
    thought, cmd = parse_action(response)
    has_bash = bool(cmd)
    has_thought = bool(thought)
    
    # Execute in Docker
    exit_code = -1
    stdout = ""
    if cmd:
        try:
            sandbox = DockerSandbox(DockerSandboxConfig(
                network="none", memory_limit="256m", cpu_limit=2,
                timeout_per_action=15,
            ))
            sandbox.start()
            result = await sandbox.execute("bash", cmd, None)
            exit_code = result.exit_code
            stdout = (result.stdout or "")[:100]
            sandbox.stop()
        except Exception as e:
            exit_code = -1
            stdout = str(e)
    
    reward = compute_reward(exit_code, stdout, has_bash, has_thought)
    
    return {
        "text": response,
        "command": cmd,
        "exit_code": exit_code,
        "reward": reward,
        "has_bash": has_bash,
        "has_thought": has_thought,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="checkpoints/student-v1/final")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--output", type=str, default="checkpoints/grpo-v1")
    args = parser.parse_args()
    
    device = "cpu"
    print(f"\n{'='*60}")
    print(f"  GRPO Training — {args.model}")
    print(f"  Steps: {args.steps}, Group size: {args.group_size}, LR: {args.lr}")
    print(f"  Device: {device.upper()}")
    print(f"{'='*60}\n")
    
    # Load model
    print("Loading model...")
    
    base = AutoModelForCausalLM.from_pretrained(
        "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
    )
    
    tokenizer = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load SFT adapter and train it directly (no second LoRA)
    if args.model and os.path.exists(f"{args.model}/adapter_config.json"):
        print(f"  Loading adapter from {args.model}...")
        model = PeftModel.from_pretrained(base, args.model)
        model.print_trainable_parameters()
    else:
        print("  No adapter found, adding fresh LoRA...")
        lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj","k_proj","v_proj","o_proj"],
                           lora_dropout=0.05, task_type="CAUSAL_LM")
        model = get_peft_model(base, lora)
        model.print_trainable_parameters()
    
    # Freeze base model, only train LoRA parameters
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
    
    model.train()
    
    # Print actual trainable count
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Actively trainable: {trainable:,} / {total:,} ({trainable/total:.4%})")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    # GRPO loop
    os.makedirs(args.output, exist_ok=True)
    best_avg_reward = -float("inf")
    metrics = {"steps": [], "avg_reward": [], "success_rate": []}
    
    for step in range(args.steps):
        print(f"\n── Step {step+1}/{args.steps} ──")
        task = random.choice(TASKS)
        print(f"  Task: {task}")
        
        # Run group of rollouts
        rollouts = await asyncio.gather(*[
            run_rollout(model, tokenizer, task, device)
            for _ in range(args.group_size)
        ])
        
        # Compute GRPO advantages
        rewards = [r["reward"] for r in rollouts]
        advantages = compute_grpo_advantages(rewards)
        
        # Print rollouts
        for i, (r, adv) in enumerate(zip(rollouts, advantages)):
            cmd = r["command"][:30] if r["command"] else "(none)"
            print(f"  [{i}] cmd={cmd:30s} r={r['reward']:+.2f} adv={adv:+.2f}")
        
        # Update model (only on positive advantages)
        total_loss = 0.0
        n_update = 0
        
        for rollout, adv in zip(rollouts, advantages):
            if adv <= 0 or not rollout["command"]:
                continue
            
            text = rollout["text"]
            prompt = f"Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n{task}\n> "
            full_text = prompt + text
            
            enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=128)
            labels = enc["input_ids"].clone()
            
            # Only compute loss on response part (not prompt)
            prompt_len = len(tokenizer(prompt, return_tensors="pt")["input_ids"][0])
            labels[:, :prompt_len] = -100
            
            outputs = model(**enc, labels=labels)
            loss = -adv * outputs.loss  # Policy gradient
            loss.backward()
            total_loss += outputs.loss.item()
            n_update += 1
        
        if n_update > 0:
            optimizer.step()
            optimizer.zero_grad()
            avg_loss = total_loss / n_update
        else:
            avg_loss = 0.0
        
        # Metrics
        avg_reward = sum(rewards) / len(rewards)
        success_rate = sum(1 for r in rollouts if r["exit_code"] == 0) / len(rollouts)
        
        metrics["steps"].append(step + 1)
        metrics["avg_reward"].append(avg_reward)
        metrics["success_rate"].append(success_rate)
        
        print(f"  → avg_reward={avg_reward:.2f} success_rate={success_rate:.0%} loss={avg_loss:.4f}")
        
        # Save best
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            model.save_pretrained(f"{args.output}/best")
            tokenizer.save_pretrained(f"{args.output}/best")
            print(f"  → New best! avg_reward={avg_reward:.2f}")
        
        # Save every 5 steps
        if (step + 1) % 5 == 0:
            model.save_pretrained(f"{args.output}/step-{step+1}")
            tokenizer.save_pretrained(f"{args.output}/step-{step+1}")
    
    # Final save
    model.save_pretrained(f"{args.output}/final")
    tokenizer.save_pretrained(f"{args.output}/final")
    
    print(f"\n{'='*60}")
    print(f"  GRPO Complete!")
    print(f"  Best avg reward: {best_avg_reward:.2f}")
    print(f"  Checkpoint: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
