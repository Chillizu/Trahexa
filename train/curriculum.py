"""技能树 & 课程系统 — 给模型一个结构化的学习路径

不是让它乱撞，而是引导它一步步掌握环境。
每个阶段有明确目标，完成后自动进入下一阶段。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

# ── 技能树定义 ──────────────────────────────────────────────────

SKILL_TREE = {
    "phase1_navigation": {
        "name": "导航与发现",
        "description": "学会在文件系统中移动和查看",
        "skills": {
            "ls": {"name": "ls - 列出文件", "commands": ["ls", "ls -l", "ls -la", "ls -lh"], "hint": "试试 ls -la 看看所有文件"},
            "pwd": {"name": "pwd - 当前路径", "commands": ["pwd"], "hint": "pwd 显示你在哪"},
            "find": {"name": "find - 搜索文件", "commands": ["find . -name '*.txt'", "find /etc -name '*.conf'"], "hint": "find 可以按名字/大小/时间找文件"},
            "which": {"name": "which - 找命令位置", "commands": ["which python3", "which ls", "which bash"], "hint": "which 告诉你命令装在哪"},
        },
        "mastery": "掌握了文件系统的导航",
    },
    "phase2_reading": {
        "name": "阅读与学习",
        "description": "学会阅读文件和文档 — 这是元能力！",
        "skills": {
            "cat": {"name": "cat - 读文件", "commands": ["cat /etc/hostname", "cat /etc/os-release"], "hint": "cat 查看文件内容"},
            "head_tail": {"name": "head/tail - 读头尾", "commands": ["head -5 /etc/passwd", "tail -3 /etc/hostname"], "hint": "head/tail 只看文件开头或结尾"},
            "man": {"name": "⭐ man - 查命令手册", "commands": ["man ls", "man find", "man grep"], "hint": "man 是学习新命令的最好方式！"},
            "help": {"name": "⭐ --help - 快速帮助", "commands": ["ls --help", "find --help", "grep --help"], "hint": "--help 比 man 更快更简洁"},
        },
        "mastery": "学会了通过文档自学新命令",
    },
    "phase3_fileops": {
        "name": "文件操作",
        "description": "创建、编辑、移动文件",
        "skills": {
            "touch_mkdir": {"name": "touch/mkdir - 创建", "commands": ["touch test.txt", "mkdir mydir", "mkdir -p a/b/c"], "hint": "touch 创建空文件，mkdir 创建目录"},
            "echo_cat": {"name": "echo/cat - 写文件", "commands": ["echo 'hello' > file.txt", "cat > file.txt"], "hint": "用 > 把输出写入文件"},
            "cp_mv": {"name": "cp/mv - 复制移动", "commands": ["cp file.txt backup.txt", "mv old.txt new.txt"], "hint": "cp 复制，mv 移动/重命名"},
            "chmod": {"name": "chmod - 权限", "commands": ["chmod +x script.sh", "chmod 755 file"], "hint": "chmod 修改文件权限"},
        },
        "mastery": "能自如操作文件系统",
    },
    "phase4_text": {
        "name": "文本处理",
        "description": "搜索、统计、处理文本",
        "skills": {
            "grep": {"name": "grep - 搜索文本", "commands": ["grep 'root' /etc/passwd", "grep -r 'error' /var/log/"], "hint": "grep 在文件里搜索文字"},
            "wc": {"name": "wc - 统计", "commands": ["wc -l /etc/passwd", "wc -w /etc/hostname"], "hint": "wc -l 数行数，-w 数字数"},
            "sort_uniq": {"name": "sort/uniq - 排序去重", "commands": ["sort /etc/passwd", "uniq /etc/shells"], "hint": "sort 排序，uniq 去重"},
            "head_tail_more": {"name": "head/tail - 只看部分", "commands": ["head -10 /etc/passwd", "tail -5 /var/log/syslog"], "hint": "head/tail 只看开头/结尾 N 行"},
        },
        "mastery": "能处理和分析文本数据",
    },
    "phase5_system": {
        "name": "系统监控",
        "description": "了解系统和硬件状态",
        "skills": {
            "df_du": {"name": "df/du - 磁盘", "commands": ["df -h", "du -sh /bin", "du -sh /etc"], "hint": "df 看磁盘总量，du 看目录大小"},
            "uname": {"name": "uname - 系统信息", "commands": ["uname -a", "uname -r"], "hint": "uname 看内核版本和系统架构"},
            "uptime_who": {"name": "uptime/who - 状态", "commands": ["uptime", "who", "id"], "hint": "uptime 看运行时间，who 看登录用户"},
            "date_cal": {"name": "date/cal - 时间", "commands": ["date", "date +%Y-%m-%d", "cal"], "hint": "date 看时间，cal 看日历"},
        },
        "mastery": "能监控和理解系统状态",
    },
}


@dataclass
class SkillProgress:
    """单个技能的掌握程度"""
    skill_id: str
    phase: str
    attempts: int = 0
    successes: int = 0
    man_used: bool = False
    help_used: bool = False
    discovered: bool = False

    @property
    def mastered(self) -> bool:
        return self.successes >= 2 or (self.man_used or self.help_used)

    @property
    def attempted(self) -> bool:
        return self.attempts > 0


@dataclass
class PhaseProgress:
    """阶段进度"""
    phase_id: str
    skills: dict[str, SkillProgress] = field(default_factory=dict)

    @property
    def mastered_skills(self) -> int:
        return sum(1 for s in self.skills.values() if s.mastered)

    @property
    def total_skills(self) -> int:
        return len(self.skills)

    @property
    def completion(self) -> float:
        if self.total_skills == 0:
            return 0.0
        return self.mastered_skills / self.total_skills

    @property
    def can_advance(self) -> bool:
        """所有技能都尝试过，大部分掌握"""
        return self.completion >= 0.6


class CurriculumTracker:
    """追踪模型的学习进度，引导探索"""

    def __init__(self, persist_path: str = "data/curriculum.json"):
        self.persist_path = persist_path
        self.phases: dict[str, PhaseProgress] = {}
        self.current_phase_idx = 0
        self.phase_order = list(SKILL_TREE.keys())
        self._command_history: list[str] = []
        self._man_commands: set[str] = set()
        self._help_commands: set[str] = set()
        self._explored_dirs: set[str] = set()
        self._total_exploration_acts = 0
        self.load()

    def load(self):
        """从文件恢复状态"""
        if os.path.exists(self.persist_path):
            try:
                with open(self.persist_path) as f:
                    data = json.load(f)
                self.current_phase_idx = data.get("phase_idx", 0)
                self._command_history = data.get("command_history", [])
                self._man_commands = set(data.get("man_commands", []))
                self._help_commands = set(data.get("help_commands", []))
                self._explored_dirs = set(data.get("explored_dirs", []))
                self._total_exploration_acts = data.get("total_exploration", 0)
                for pd in data.get("phases", []):
                    p = PhaseProgress(phase_id=pd["phase_id"])
                    for sd in pd.get("skills", []):
                        p.skills[sd["skill_id"]] = SkillProgress(**sd)
                    self.phases[p.phase_id] = p
            except: pass

        # 确保所有阶段和技能都有记录
        for pid, phase in SKILL_TREE.items():
            if pid not in self.phases:
                self.phases[pid] = PhaseProgress(phase_id=pid)
            for sid in phase["skills"]:
                if sid not in self.phases[pid].skills:
                    self.phases[pid].skills[sid] = SkillProgress(skill_id=sid, phase=pid)

    def save(self):
        """持久化进度"""
        os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)
        data = {
            "phase_idx": self.current_phase_idx,
            "command_history": self._command_history[-100:],
            "man_commands": list(self._man_commands),
            "help_commands": list(self._help_commands),
            "explored_dirs": list(self._explored_dirs),
            "total_exploration": self._total_exploration_acts,
            "phases": [
                {
                    "phase_id": pid,
                    "skills": [
                        {"skill_id": s.skill_id, "phase": s.phase,
                         "attempts": s.attempts, "successes": s.successes,
                         "man_used": s.man_used, "help_used": s.help_used,
                         "discovered": s.discovered}
                        for s in p.skills.values()
                    ]
                }
                for pid, p in self.phases.items()
            ]
        }
        with open(self.persist_path, "w") as f:
            json.dump(data, f, indent=2)

    def record_command(self, cmd: str, exit_code: int, cwd: str = ""):
        """记录模型执行的命令"""
        self._command_history.append(cmd)
        first_word = cmd.split()[0].lower() if cmd else ""

        # 记录 man 使用（元能力！）
        if first_word == "man":
            target = cmd.split()[-1] if len(cmd.split()) > 1 else ""
            if target:
                self._man_commands.add(target)
                self._total_exploration_acts += 3  # 高奖励！
        elif "--help" in cmd or "-h" in cmd.split()[-1:]:
            self._help_commands.add(first_word)
            self._total_exploration_acts += 2  # 中等奖励

        # 更新技能进度
        for pid, phase in SKILL_TREE.items():
            for sid, skill in phase["skills"].items():
                if first_word in skill["commands"][0]:
                    sp = self.phases[pid].skills[sid]
                    sp.attempts += 1
                    if exit_code == 0:
                        sp.successes += 1
                    if first_word == "man":
                        sp.man_used = True
                    if "--help" in cmd:
                        sp.help_used = True
                    sp.discovered = True

        # 记录探索过的目录
        for part in cmd.split():
            if part.startswith("/") and len(part) > 1:
                self._explored_dirs.add(part)

        self.save()

    def get_curiosity_reward(self, cmd: str, exit_code: int) -> float:
        """计算好奇心奖励"""
        reward = 0.0
        first_word = cmd.split()[0].lower() if cmd else ""

        # 🥇 最高：使用 man / --help（元学习行为）
        if first_word == "man":
            reward += 2.0
        elif "--help" in cmd:
            reward += 1.5

        # 🥈 中等：第一次使用新命令
        first_words_used = set()
        for h in self._command_history[:-1]:  # 历史中的命令
            first_words_used.add(h.split()[0].lower() if h else "")
        if first_word and first_word not in first_words_used:
            reward += 1.0

        # 🥉 基础：探索新目录
        for part in cmd.split():
            if part.startswith("/") and part not in self._explored_dirs:
                reward += 0.5

        # 探索总数奖励（持续探索有额外奖励）
        if self._total_exploration_acts > 0 and self._total_exploration_acts % 5 == 0:
            reward += 0.3

        return reward

    def get_current_phase_guide(self) -> str:
        """生成当前阶段的学习指南，给模型看"""
        if self.current_phase_idx >= len(self.phase_order):
            return "你已经完成了所有阶段！现在自由探索吧。"

        pid = self.phase_order[self.current_phase_idx]
        phase = SKILL_TREE[pid]
        progress = self.phases[pid]

        lines = [
            f"📚 当前阶段: {phase['name']}",
            f"    {phase['description']}",
            "",
            "技能进度:"
        ]

        for sid, skill in phase["skills"].items():
            sp = progress.skills.get(sid, SkillProgress(skill_id=sid, phase=pid))
            status = "✅" if sp.mastered else ("🔄" if sp.attempted else "⬜")
            attempts = f"试了{sp.attempts}次" if sp.attempted else "还没试"
            hint = f" 💡{skill['hint']}" if not sp.mastered else ""
            lines.append(f"  {status} {skill['name']} ({attempts}){hint}")

        lines.append("")
        lines.append(f"阶段完成度: {progress.completion:.0%}")
        if progress.can_advance:
            lines.append("💡 这个阶段差不多了！试试下一阶段的技能。")

        return "\n".join(lines)

    def get_phase_prompt(self) -> str:
        """生成给模型的 system prompt 的一部分"""
        return f"""## 技能学习指南

你有一个技能树需要逐步掌握。每个阶段有明确的技能清单。

当前阶段: {SKILL_TREE[self.phase_order[self.current_phase_idx]]['name']}

💡 如果你遇到不懂的命令，试试:
   man <命令>    ← 查完整手册（最高奖励！）
   <命令> --help  ← 查快速帮助（高奖励！）

探索新命令、新目录都会获得额外奖励。
系统会记录你的学习进度，掌握当前阶段后自动推进。"""
