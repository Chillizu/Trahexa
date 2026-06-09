#!/usr/bin/env python3
"""Base 模型 + 纯 GRPO — 零 SFT，从零开始发现 bash 格式

让模型自己发现:
1. 输出特定格式有奖励
2. <bash>命令</bash> 这种格式奖励最高
3. 命令能成功执行奖励更高

这是最接近你"从零创造"的实验。
"""

import argparse
import asyncio
import os
import random
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from train.experience_buffer import compute_grpo_advantages

PROMPT = "Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n> "

TASKS = [
    "list files",
    "check disk space",
    "show date",
    "view passwd",
    "check whoami",
]


def has_xml_tags(text: str) -> bool:
    """检测是否有任何 XML 标签"""
    return bool(re.search(r"<[^>]+>", text))


def extract_bash(text: str) -> str:
    """提取 bash 命令"""
    m = re.search(r"<bash>(.*?)</bash>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def compute_format_reward(text: str, cmd: str) -> float:
    """多层级格式奖励 — 引导模型发现格式"""
    if not text.strip():
        return -0.5  # 空输出惩罚
    
    if cmd:
        return 3.0  # 完美！有 bash 标签且有命令
    
    if "<bash>" in text or "</bash>" in text:
        return 1.5  # 部分 bash 标签
    
    if has_xml_tags(text):
        return 0.5  # 发现了 XML 标签！接近了
    
    return 0.0  # 纯文本，还没发现格式


async def run_rollout(model, tokenizer, sandbox, task: str) -> dict:
    """执行一次 rollout"""
    prompt = f"{PROMPT}{task}\n> "
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=48, do_sample=True,
            temperature=1.0, top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    
    cmd = extract_bash(response)
    
    # 执行
    exit_code = -1
    if cmd:
        try:
            sandbox.reset()
            result = await sandbox.execute("bash", cmd, None)
            exit_code = result.exit_code
        except Exception:
            exit_code = -1
    
    # 格式奖励（引导发现）
    format_reward = compute_format_reward(response, cmd)
    
    # 任务奖励（命令跑通）
    task_reward = 1.0 if exit_code == 0 else 0.0
    
    # 总奖励：格式 > 任务（先学格式，再学内容）
    total = format_reward + task_reward
    
    return {
        "text": response,
        "command": cmd,
        "format_reward": format_reward,
        "task_reward": task_reward,
        "total_reward": total,
        "exit_code": exit_code,
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/Qwen2.5-1.5B-Base/Qwen/Qwen2___5-1___5B")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output", type=str, default="checkpoints/base-grpo-v1")
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"  🌱 Base 模型 + 纯 GRPO")
    print(f"  从零开始发现 bash 格式")
    print(f"  模型: {args.model}")
    print(f"  步数: {args.steps}")
    print(f"{'='*60}\n")

    # 加载 Base 模型（无 SFT、无 Instruct）
    print("Loading BASE model (no instruct, no SFT)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, torch_dtype=torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 添加 LoRA（只训这个）
    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj","k_proj","v_proj","o_proj"],
                       lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()
    
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    # Docker
    sandbox = DockerSandbox(DockerSandboxConfig(
        network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=10
    ))
    sandbox.start()
    
    # 训练
    os.makedirs(args.output, exist_ok=True)
    best_reward = -float("inf")
    format_discovered = False
    
    for step in range(args.steps):
        task = random.choice(TASKS)
        
        rollouts = await asyncio.gather(*[
            run_rollout(model, tokenizer, sandbox, task)
            for _ in range(args.group_size)
        ])
        
        rewards = [r["total_reward"] for r in rollouts]
        advantages = compute_grpo_advantages(rewards)
        
        # 报告
        has_format = sum(1 for r in rollouts if r["format_reward"] >= 3.0)
        has_xml = sum(1 for r in rollouts if 0 < r["format_reward"] < 3.0)
        
        if not format_discovered and has_format > 0:
            format_discovered = True
            print(f"  🎉 Step {step+1}: bash 格式被发现！")
        
        for i, (r, adv) in enumerate(zip(rollouts, advantages)):
            text = r["text"][:40] if r["text"] else "(empty)"
            cmd = r["command"][:25] if r["command"] else ""
            print(f"  [{i}] fmt={r['format_reward']:+.1f} task={r['task_reward']:+.1f} "
                  f"tot={r['total_reward']:+.1f} | {text}")
            if cmd:
                print(f"       cmd: {cmd}")
        
        avg_r = sum(rewards) / len(rewards)
        print(f"  → avg={avg_r:+.2f} xml={has_xml} bash={has_format}")
        
        # GRPO update
        total_loss = 0.0
        n = 0
        for rollout, adv in zip(rollouts, advantages):
            if adv <= 0 or not rollout["text"].strip():
                continue
            text = rollout["text"]
            full = f"{PROMPT}{task}\n> {text}"
            enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=128)
            labels = enc["input_ids"].clone()
            prompt_len = len(tokenizer(f"{PROMPT}{task}\n> ", return_tensors="pt")["input_ids"][0])
            labels[:, :prompt_len] = -100
            outputs = model(**enc, labels=labels)
            loss = -adv * outputs.loss
            loss.backward()
            total_loss += outputs.loss.item()
            n += 1
        
        if n > 0:
            optimizer.step()
            optimizer.zero_grad()
        
        if avg_r > best_reward:
            best_reward = avg_r
            model.save_pretrained(f"{args.output}/best")
            tokenizer.save_pretrained(f"{args.output}/best")
    
    sandbox.stop()
    model.save_pretrained(f"{args.output}/final")
    tokenizer.save_pretrained(f"{args.output}/final")
    
    print(f"\n{'='*60}")
    print(f"  Base GRPO 完成")
    print(f"  最佳奖励: {best_reward:+.2f}")
    print(f"  格式发现: {'✅' if format_discovered else '❌'}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
