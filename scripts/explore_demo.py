#!/usr/bin/env python3
"""好奇心探索演示 — 模型看着技能树自由探索

Usage:
  python3 scripts/explore_demo.py --model checkpoints/grpo-v6/best --steps 20
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from train.curriculum import CurriculumTracker, SKILL_TREE
from train.curiosity import CuriosityModule

SYSTEM_PROMPT = """You are an AI agent in a Linux terminal. You are FREE to explore.

Your goal is to learn about the environment, discover new commands,
and master your skill tree.

Rules:
- Explore freely — no assigned tasks
- When you see something interesting, investigate it
- Use `man <command>` or `<command> --help` to learn new commands
- Track what you've learned
- When you feel you've explored enough, say <finish/>
"""


def build_explore_prompt(curiosity: CuriosityModule, cwd: str, files: int) -> str:
    """Build prompt that encourages exploration."""
    guide = curiosity.get_exploration_prompt()
    return f"""{guide}

当前状态: [cwd:{cwd}] [files:{files}]

你现在想做什么？自由探索吧！
记住用 <thought> 说明你的想法，然后 <bash> 执行命令。"""


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="checkpoints/grpo-v6/best")
    parser.add_argument("--steps", type=int, default=15)
    args = parser.parse_args()

    # 加载模型
    print(f"Loading model: {args.model}")
    base = AutoModelForCausalLM.from_pretrained(
        "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, args.model)
    tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)
    model.eval()

    # 初始化课程 + 好奇心
    curriculum = CurriculumTracker()
    curiosity = CuriosityModule(curriculum)
    curiosity.reset_session()

    # Docker 沙箱
    sandbox = DockerSandbox(DockerSandboxConfig(
        network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=20
    ))
    sandbox.start()
    print(f"✅ Sandbox ready (ID: {sandbox.container.id[:12]})")

    # 展示技能树
    print("\n" + "=" * 60)
    print("  🌳 技能树总览")
    print("=" * 60)
    for pid, phase in SKILL_TREE.items():
        progress = curriculum.phases[pid]
        bar = "█" * int(progress.completion * 10) + "░" * (10 - int(progress.completion * 10))
        print(f"  {bar} {phase['name']} ({progress.completion:.0%})")

    print("\n" + "=" * 60)
    print("  🔍 开始自由探索")
    print("=" * 60)

    history = []
    total_curiosity = 0.0
    skill_gains = []

    for step in range(args.steps):
        print(f"\n{'─' * 60}")
        print(f"  Step {step + 1}/{args.steps}")
        print(f"{'─' * 60}")

        # 获取环境状态
        state = sandbox.get_state()
        prompt = build_explore_prompt(curiosity, state.cwd, len(state.files))
        prompt += "\n\n" + "\n".join(history[-4:]) + "\n> " if history else "\n> "

        # 模型生成
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=48, do_sample=True,
                temperature=0.8, top_p=0.95,
                pad_token_id=tok.eos_token_id,
            )
        response = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        # 解析
        thought_m = re.search(r"<thought>(.*?)</thought>", response, re.DOTALL)
        bash_m = re.search(r"<bash>(.*?)</bash>", response, re.DOTALL)
        thought = thought_m.group(1).strip() if thought_m else ""
        cmd = bash_m.group(1).strip() if bash_m else ""

        if re.search(r"<finish\s*/>", response, re.IGNORECASE):
            print("  🏁 Agent 结束了探索")
            break

        if thought:
            print(f"  🤔 {thought[:100]}")

        if not cmd:
            print("  ⚠️ 没有命令，跳过")
            continue

        # 执行
        print(f"  $ {cmd}")
        result = await sandbox.execute("bash", cmd, None)
        success = result.exit_code == 0
        out_preview = (result.stdout or "")[:120]

        if success:
            print(f"  ✅ exit=0")
            if out_preview:
                print(f"     {out_preview}")
        else:
            print(f"  ❌ exit={result.exit_code}")
            if result.stderr:
                print(f"     {result.stderr[:60]}")

        # 记录到课程
        curriculum.record_command(cmd, result.exit_code, state.cwd)

        # 计算好奇心奖励
        cr = curiosity.compute_reward(cmd, result.exit_code, state.cwd)
        total_curiosity += cr["total"]
        if cr["reason"]:
            print(f"  🎯 {cr['reason']}")

        if cr["total"] > 0:
            skill_gains.append((cmd, cr["total"]))

        # 历史记录
        status = "✓" if success else "✗"
        history.append(f"> {cmd}")
        history.append(f"[{status}] {out_preview[:60]}")

    # 结束
    sandbox.stop()

    print("\n" + "=" * 60)
    print("  📊 探索报告")
    print("=" * 60)
    print(f"\n总好奇心奖励: {total_curiosity:.1f}")

    print("\n技能进度:")
    for pid, phase in SKILL_TREE.items():
        progress = curriculum.phases[pid]
        if progress.total_skills > 0:
            mastered = sum(1 for s in progress.skills.values() if s.mastered)
            bar = "█" * int(progress.completion * 10) + "░" * (10 - int(progress.completion * 10))
            print(f"  {bar} {phase['name']}: {mastered}/{progress.total_skills}")

    print("\n好奇心事件:")
    for cmd, reward in skill_gains[-10:]:
        print(f"  +{reward:.1f} {cmd}")

    print(f"\n探索统计:")
    print(f"  用过命令: {len(curiosity._session_commands)} 种")
    print(f"  看过目录: {len(curriculum._explored_dirs)} 个")
    print(f"  man 查询: {len(curriculum._man_commands)} 次")
    print(f"  --help:  {len(curriculum._help_commands)} 次")

    curriculum.save()
    print(f"\n课程已保存到 {curriculum.persist_path}")


if __name__ == "__main__":
    asyncio.run(main())
