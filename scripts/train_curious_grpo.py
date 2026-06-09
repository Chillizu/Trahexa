#!/usr/bin/env python3
"""好奇心 GRPO 训练 — 将技能树 + 好奇心奖励注入训练循环

模型不再只看"命令跑没跑通"，
而是也被奖励"学了新东西"。

Usage:
  python3 scripts/train_curious_grpo.py --model checkpoints/sft-v2/best --steps 30
"""

from __future__ import annotations

import argparse
import asyncio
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
from train.curriculum import CurriculumTracker, SKILL_TREE
from train.curiosity import CuriosityModule


# ── Tasks for GRPO ────────────────────────────────────────────────

TASKS = [
    "list files in current directory",
    "list files in /etc",
    "list files in /tmp",
    "create an empty file test.txt",
    "create a directory called mydata",
    "view contents of /etc/hostname",
    "view contents of /etc/os-release",
    "count lines in /etc/passwd",
    "show current date and time",
    "check disk usage",
    "check current user",
    "search for root in /etc/passwd",
    "find all .txt files",
]

EXPLORE_TASKS = [
    "explore the sandbox, see what you can find",
    "wander around the system, discover something interesting",
    "try some commands you haven't used before",
    "use man or --help to learn a new command",
    "check if there are directories you haven't visited",
]


def build_prompt(task: str, curriculum: CurriculumTracker, cwd: str = "") -> str:
    """构建包含技能树提示的 prompt"""
    guide = curriculum.get_current_phase_guide()
    # 只取前几行，不占用太多 context
    guide_short = "\n".join(guide.split("\n")[:6])
    
    lines = [
        "Terminal.",
        f"[cwd:{cwd or '/home/agent_user/workspace'}]",
        "",
        f"任务: {task}",
        "",
        "💡 提示:",
        "  遇到不懂的命令 → man <命令> 或 <命令> --help 学它！",
        "  探索新目录、用新命令都有额外奖励。",
        "",
        guide_short,
        "",
        "你准备怎么做？",
        "> ",
    ]
    return "\n".join(lines)


def parse_action(text: str) -> tuple[str, str]:
    """Parse model output into (thought, bash_command)."""
    thought = ""
    m = re.search(r"<thought>(.*?)</thought>", text, re.DOTALL)
    if m:
        thought = m.group(1).strip()
    
    m = re.search(r"<bash>(.*?)</bash>", text, re.DOTALL)
    if m:
        return thought, m.group(1).strip()
    
    return thought, ""


async def run_rollout(
    model, tokenizer, task: str, 
    curriculum: CurriculumTracker, curiosity: CuriosityModule,
) -> dict:
    """Run one rollout with curiosity rewards — creates its own sandbox."""
    sandbox = DockerSandbox(DockerSandboxConfig(
        network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=15,
    ))
    sandbox.start()
    
    state = sandbox.get_state()
    prompt = build_prompt(task, curriculum, state.cwd)
    
    # Generate
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=48, do_sample=True,
            temperature=0.8, top_p=0.95,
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
            result = await sandbox.execute("bash", cmd, None)
            exit_code = result.exit_code
            stdout = (result.stdout or "")[:100]
        except Exception:
            exit_code = -1
    
    # ⭐ 记录到课程系统（更新进度）
    curriculum.record_command(cmd, exit_code, state.cwd)
    
    # ⭐ 计算好奇心奖励
    cr = curiosity.compute_reward(cmd, exit_code, state.cwd)
    
    # 综合奖励 = 任务奖励 + 好奇心奖励
    task_reward = 1.0 if exit_code == 0 else -0.2
    curiosity_reward = cr["total"]
    
    # 格式奖励 + 思维奖励
    format_reward = 0.1 if has_bash else -0.5
    
    # 🧠 重奖思考，重罚不思考
    if has_thought:
        format_reward += 0.5  # 有思考就给大奖励
        print(f"       🧠 有思考! +0.5")
    else:
        format_reward -= 0.3  # 没思考就惩罚
    
    # 探索步骤额外奖励思考
    if has_thought and "探索" in task or "自由" in task:
        format_reward += 0.3  # 自由探索时思考更重要
    
    # Debug: print response if empty
    if not response.strip():
        print(f"       ⚠️ 空响应! prompt_length={len(prompt)}")
    elif not has_bash:
        print(f"       ⚠️ 无bash标签! response={response[:60]}")
    
    sandbox.stop()
    
    total_reward = task_reward + curiosity_reward + format_reward
    
    return {
        "text": response,
        "command": cmd,
        "exit_code": exit_code,
        "task_reward": task_reward,
        "curiosity_reward": curiosity_reward,
        "total_reward": total_reward,
        "has_bash": has_bash,
        "has_thought": has_thought,
        "curiosity_reason": cr["reason"],
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="checkpoints/sft-v2/best")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--output", type=str, default="checkpoints/curious-v1")
    args = parser.parse_args()
    
    device = "cpu"
    print(f"\n{'='*60}")
    print(f"  🧠 好奇心 GRPO 训练")
    print(f"  模型: {args.model}")
    print(f"  步数: {args.steps} | 组大小: {args.group_size}")
    print(f"  奖励: 任务 + 好奇心 + 格式")
    print(f"{'='*60}\n")
    
    # 加载模型 — 根据 checkpoint 自动选择基座
    print("Loading model...")
    import json
    adapter_config_path = f"{args.model}/adapter_config.json"
    base_model_path = "models/deepseek-local"  # 默认
    if os.path.exists(adapter_config_path):
        with open(adapter_config_path) as f:
            cfg = json.load(f)
            base_model_path = cfg.get("base_model_name_or_path", base_model_path)
    print(f"  基座: {base_model_path}")
    
    base = AutoModelForCausalLM.from_pretrained(
        base_model_path, trust_remote_code=True, torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, args.model)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 只训练 LoRA 参数
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
    model.train()
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练参数: {trainable:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    
    # 初始化课程 + 好奇心
    curriculum = CurriculumTracker("data/curriculum_train.json")
    curiosity = CuriosityModule(curriculum)
    
    # 多样性追踪 — 让模型不走重复路径
    global_command_set = set()
    session_command_sequences = []
    print(f"  Sandbox: 每个 rollout 独立创建")
    
    # 训练循环
    os.makedirs(args.output, exist_ok=True)
    best_avg_reward = -float("inf")
    metrics = {"steps": [], "avg_reward": [], "curiosity_rate": [], "success_rate": []}
    
    print(f"\n{'='*60}")
    print(f"  开始训练")
    print(f"{'='*60}\n")
    
    for step in range(args.steps):
        t0 = time.time()
        curiosity.reset_session()
        
        # 交替：任务 vs 自由探索
        if step % 3 == 0:
            task = random.choice(EXPLORE_TASKS)
            print(f"  🔍 Step {step+1}/{args.steps}: 自由探索")
        else:
            task = random.choice(TASKS)
            print(f"  📋 Step {step+1}/{args.steps}: {task[:40]}...")
        
        # Run group of rollouts (顺序执行，避免 Docker 并发冲突)
        rollouts = []
        for ri in range(args.group_size):
            ro = await run_rollout(model, tokenizer, task, curriculum, curiosity)
            rollouts.append(ro)
            print(f"     rollout {ri+1}/{args.group_size} 完成")
        
        # Compute GRPO advantages using TOTAL reward
        rewards = [r["total_reward"] for r in rollouts]
        advantages = compute_grpo_advantages(rewards)
        
        # 多样性奖励 — 避免路径固化
        for i, r in enumerate(rollouts):
            cmd = r["command"]
            first_word = cmd.split()[0].lower() if cmd else ""
            
            diversity_bonus = 0.0
            if first_word and first_word not in global_command_set:
                # 🏆 从未见过的命令！高多样性奖励
                diversity_bonus += 0.5
                global_command_set.add(first_word)
            elif first_word and len(session_command_sequences) > 0:
                last = session_command_sequences[-1]
                if first_word == last:
                    # 连续重复同一命令 → 惩罚
                    diversity_bonus -= 0.3
                else:
                    # 用了不同命令 → 奖励
                    diversity_bonus += 0.2
            
            r["diversity_bonus"] = diversity_bonus
            r["total_reward"] += diversity_bonus
            session_command_sequences.append(first_word) if first_word else None
        
        # 重新计算 rewards（因为加了多样性奖励）
        rewards = [r["total_reward"] for r in rollouts]
        advantages = compute_grpo_advantages(rewards)
        
        # Print rollouts
        for i, (r, adv) in enumerate(zip(rollouts, advantages)):
            cmd = r["command"][:30] if r["command"] else "(none)"
            curiosity_str = r["curiosity_reason"][:40] if r["curiosity_reason"] else ""
            div_str = f"div={r['diversity_bonus']:+.1f}" if r.get('diversity_bonus',0) != 0 else ""
            print(f"  [{i}] cmd={cmd:25s} "
                  f"task={r['task_reward']:+.1f} "
                  f"cur={r['curiosity_reward']:+.1f} "
                  f"{div_str:10s} "
                  f"tot={r['total_reward']:+.1f} "
                  f"adv={adv:+.2f}")
            if curiosity_str:
                print(f"       🎯 {curiosity_str}")
        
        # GRPO update
        total_loss = 0.0
        n_update = 0
        
        for rollout, adv in zip(rollouts, advantages):
            if adv <= 0 or not rollout["command"]:
                continue
            
            text = rollout["text"]
            prompt_prefix = f"Terminal.\n[cwd:/home/agent_user/workspace]\n\n任务: {task}\n\n> "
            full_text = prompt_prefix + text
            
            enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=128)
            labels = enc["input_ids"].clone()
            
            prompt_len = len(tokenizer(prompt_prefix, return_tensors="pt")["input_ids"][0])
            labels[:, :prompt_len] = -100
            
            outputs = model(**enc, labels=labels)
            loss = -adv * outputs.loss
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
        curiosity_acts = sum(1 for r in rollouts if r["curiosity_reward"] > 0)
        curiosity_rate = curiosity_acts / len(rollouts)
        
        phase_progress = curriculum.phases[curriculum.phase_order[curriculum.current_phase_idx]].completion
        
        metrics["steps"].append(step + 1)
        metrics["avg_reward"].append(avg_reward)
        metrics["curiosity_rate"].append(curiosity_rate)
        metrics["success_rate"].append(success_rate)
        
        elapsed = time.time() - t0
        print(f"  → avg_r={avg_reward:+.2f} succ={success_rate:.0%} cur={curiosity_rate:.0%} "
              f"phase={phase_progress:.0%} loss={avg_loss:.4f} ({elapsed:.0f}s)")
        
        # 保存最佳
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            model.save_pretrained(f"{args.output}/best")
            tokenizer.save_pretrained(f"{args.output}/best")
            print(f"  🏆 新最佳！avg_reward={avg_reward:+.2f}")
        
        # 定期保存
        if (step + 1) % 10 == 0:
            model.save_pretrained(f"{args.output}/step-{step+1}")
            tokenizer.save_pretrained(f"{args.output}/step-{step+1}")
            curriculum.save()
            print(f"  💾 保存 checkpoint + 课程进度")
    
    # 结束
    curriculum.save()
    
    # 最终报告
    model.save_pretrained(f"{args.output}/final")
    tokenizer.save_pretrained(f"{args.output}/final")
    
    print(f"\n{'='*60}")
    print(f"  🎉 好奇心 GRPO 训练完成！")
    print(f"  最佳 avg_reward: {best_avg_reward:+.2f}")
    print(f"  阶段进度:")
    for pid, phase in SKILL_TREE.items():
        p = curriculum.phases[pid]
        mastered = sum(1 for s in p.skills.values() if s.mastered)
        print(f"    {phase['name']}: {mastered}/{p.total_skills}")
    print(f"  man 使用: {len(curriculum._man_commands)} 次")
    print(f"  --help: {len(curriculum._help_commands)} 次")
    print(f"  探索目录: {len(curriculum._explored_dirs)} 个")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
