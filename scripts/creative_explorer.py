#!/usr/bin/env python3
"""创意探索系统 — 技能库 + 脚本生成 + 创造性探索

让模型在探索中积累技能、创造工具、自我进化。
不需要重新训练，通过系统设计赋予模型"创造力"。
"""

import asyncio
import json
import os
import random
import re
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from train.skill_store import SkillStore
from train.curriculum import CurriculumTracker
from train.curiosity import CuriosityModule


# ── 技能库驱动探索 ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a creative AI agent in a Linux sandbox.

You can:
1. Execute bash commands to explore
2. WRITE SHELL SCRIPTS to create reusable tools
3. Learn new skills and save them for later
4. Generate your own challenges and solve them

If you find yourself doing something repeatedly, write a script for it.
If you learn something useful, try to apply it in a new way.

To create a script:
  <thought>I'll write a script for this</thought>
  <bash>cat > script.sh << 'EOF'
  #!/bin/bash
  ... your script ...
  EOF
  chmod +x script.sh</bash>

To save a skill for later, the system will automatically record useful commands.

Be creative! Try things you haven't tried before. Combine commands in new ways."""


class CreativeExplorer:
    """创造性探索系统"""

    def __init__(self, model_path: str = "checkpoints/deepseek-diverse-v1/best"):
        print("Loading model...")
        base = AutoModelForCausalLM.from_pretrained(
            "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
        )
        self.model = PeftModel.from_pretrained(base, model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            "models/deepseek-local", trust_remote_code=True
        )
        
        # 技能库
        self.skill_store = SkillStore(
            persist_directory="data/skills_creative",
            max_skills=500,
        )
        print(f"  Skills loaded: {self.skill_store.count()}")
        
        # 课程 & 好奇心
        self.curriculum = CurriculumTracker("data/curriculum_creative.json")
        self.curiosity = CuriosityModule(self.curriculum)
        
        # 追踪
        self.scripts_created = []
        self.skills_discovered = []
        self.commands_used = set()
        self.discoveries = []
        
    def get_skill_context(self) -> str:
        """从技能库获取相关技能作为上下文"""
        if self.skill_store.count() == 0:
            return ""
        
        recent = self.skill_store.export_top(n=3)
        lines = ["\n📚 你已学会的技能:"]
        for s in recent:
            cmd_summary = "; ".join(s.commands[:2])
            lines.append(f"  • {s.description[:60]}")
        lines.append("尝试用这些技能做点新的事情！\n")
        return "\n".join(lines)
    
    def build_prompt(self, state, history: list[str], is_explore: bool = True) -> str:
        """构建包含技能上下文的 prompt"""
        parts = [f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]"]
        
        # 技能库上下文
        skill_ctx = self.get_skill_context()
        if skill_ctx:
            parts.append(skill_ctx)
        
        # 探索提示或任务
        if is_explore:
            parts.append("Explore creatively. Try something new.")
            if self.scripts_created:
                parts.append(f"You've created {len(self.scripts_created)} scripts so far. Can you write another?")
        else:
            parts.append(random.choice([
                "What interesting thing can you discover?",
                "Try combining commands in a new way.",
                "Can you write a script to automate something?",
                "What haven't you tried yet?",
            ]))
        
        # 历史
        if history:
            parts.extend(history[-6:])
        
        parts.append("> ")
        return "\n".join(parts)
    
    async def explore(self, steps: int = 30) -> dict:
        """创造性探索主循环"""
        sandbox = DockerSandbox(DockerSandboxConfig(
            network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=20
        ))
        sandbox.start()
        print(f"✅ Sandbox ready")

        history = []
        total_curiosity = 0.0
        script_attempts = 0
        self.curiosity.reset_session()

        for step in range(steps):
            state = sandbox.get_state()
            prompt = self.build_prompt(state, history, step % 2 == 0)
            
            # 生成
            enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                out = self.model.generate(
                    **enc, max_new_tokens=64, do_sample=True,
                    temperature=0.85, top_p=0.95,
                )
            resp = self.tokenizer.decode(
                out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()

            thought = re.search(r"<thought>(.*?)</thought>", resp, re.DOTALL)
            bash = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
            
            thought_text = thought.group(1).strip()[:100] if thought else ""
            cmd = bash.group(1).strip() if bash else ""
            
            print(f"\nStep {step+1}:")
            if thought_text:
                print(f"  🤔 {thought_text}")
            
            if not cmd:
                print(f"  ⚠️ (none)")
                continue
            
            cmd_first = cmd.split()[0]
            self.commands_used.add(cmd_first)
            
            # 检测脚本创建
            is_script = "cat >" in cmd and ".sh" in cmd
            if is_script:
                script_attempts += 1
            
            # 执行
            try:
                result = await sandbox.execute("bash", cmd, None)
                success = result.exit_code == 0
                out_text = (result.stdout or "")[:120]
            except Exception as e:
                success = False
                out_text = str(e)[:60]
            
            ok = "✅" if success else "❌"
            print(f"  {ok} {cmd[:60]}")
            if out_text:
                print(f"     {out_text}")
            
            # 记录到课程
            self.curriculum.record_command(cmd, result.exit_code if success else -1, state.cwd)
            
            # 好奇心奖励
            cr = self.curiosity.compute_reward(cmd, result.exit_code if success else -1, state.cwd)
            total_curiosity += cr["total"]
            
            # 技能发现：如果有用的命令
            if success and cmd_first not in ("ls", "echo"):
                skill_desc = f"{cmd_first}: {thought_text[:40] if thought_text else cmd}"
                self.skill_store.add_skill(
                    description=skill_desc,
                    commands=[cmd],
                )
                self.skills_discovered.append(cmd_first)
                if len(self.skills_discovered) <= 3 or cmd_first not in ("ls",):
                    print(f"  💡 新技能发现: {cmd_first}")
            
            # 检测脚本成功创建
            if is_script and success:
                script_name = cmd.split(">")[1].strip().split()[0] if ">" in cmd else "unknown"
                self.scripts_created.append(script_name)
                self.discoveries.append(f"Created script: {script_name}")
                print(f"  📜 脚本创建成功: {script_name}")
            
            # 记录历史
            status = "✓" if success else "✗"
            history.append(f"> {cmd}")
            history.append(f"[{status}]")

        sandbox.stop()
        
        # 保存技能库
        self.skill_store.export_top(n=20, output_path="data/creative_skills.jsonl")
        self.curriculum.save()

        return {
            "steps": steps,
            "commands_used": len(self.commands_used),
            "unique_commands": sorted(self.commands_used),
            "skills_discovered": len(self.skills_discovered),
            "scripts_created": len(self.scripts_created),
            "script_names": self.scripts_created,
            "skill_count": self.skill_store.count(),
            "total_curiosity": total_curiosity,
        }


async def main():
    explorer = CreativeExplorer()
    report = await explorer.explore(steps=25)
    
    print("\n" + "=" * 50)
    print("  🎨 创造性探索报告")
    print("=" * 50)
    print(f"\n命令多样性: {report['commands_used']} 种")
    print(f"用过的命令: {report['unique_commands']}")
    print(f"技能发现: {report['skills_discovered']} 个")
    print(f"脚本创建: {report['scripts_created']} 个")
    if report['script_names']:
        print(f"脚本列表: {report['script_names']}")
    print(f"技能库总量: {report['skill_count']}")
    print(f"好奇心总分: {report['total_curiosity']:.1f}")

if __name__ == "__main__":
    asyncio.run(main())
