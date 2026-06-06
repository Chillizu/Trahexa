"""好奇心系统 — 奖励探索、学习和发现

与 CurriculumTracker 配合使用。
curiosity_reward 直接注入奖励函数。
"""

from __future__ import annotations

from train.curriculum import CurriculumTracker


class CuriosityModule:
    """好奇心模块 — 给模型的探索行为加分"""

    def __init__(self, curriculum: CurriculumTracker):
        self.curriculum = curriculum
        self._session_commands: set[str] = set()
        self._session_dirs: set[str] = set()

    def reset_session(self):
        """新 session 重置"""
        self._session_commands.clear()
        self._session_dirs.clear()

    def compute_reward(self, cmd: str, exit_code: int, cwd: str = "") -> dict:
        """计算完整的好奇心奖励

        返回:
            dict 包含各项奖励分数和解释
        """
        result = {
            "man_reward": 0.0,
            "help_reward": 0.0,
            "novelty_reward": 0.0,
            "exploration_reward": 0.0,
            "learning_progress_reward": 0.0,
            "total": 0.0,
            "reason": "",
        }

        first_word = cmd.split()[0].lower() if cmd else ""
        reasons = []

        # 1. 🥇 最高奖励：使用 man（元学习）
        if first_word == "man":
            result["man_reward"] = 2.0
            reasons.append("使用了 man 来学习！+2.0")

        # 2. 🥈 使用 --help
        elif "--help" in cmd or "-h" in cmd.split()[-1:]:
            result["help_reward"] = 1.5
            reasons.append("使用了 --help 来学习！+1.5")

        # 3. 🥉 新颖命令（整个训练中从未用过）
        first_words_all = set()
        for h in self.curriculum._command_history:
            first_words_all.add(h.split()[0].lower() if h else "")
        if first_word and first_word not in first_words_all:
            result["novelty_reward"] = 1.0
            reasons.append(f"发现新命令 '{first_word}'！+1.0")

        # 4. 🏅 新颖命令（本 session 中首次）
        elif first_word and first_word not in self._session_commands:
            result["novelty_reward"] = 0.5
            reasons.append(f"本 session 首次使用 '{first_word}' +0.5")

        # 5. 🏅 探索新目录
        for part in cmd.split():
            if part.startswith("/") and part not in self.curriculum._explored_dirs:
                result["exploration_reward"] = 0.5
                reasons.append(f"探索新目录 '{part}' +0.5")

        # 6. 📈 学习进度奖励（技能掌握后给额外奖励）
        for pid in self.curriculum.phase_order:
            phase = self.curriculum.phases[pid]
            for sid, sp in phase.skills.items():
                if sp.mastered and sp.attempts == 1:
                    result["learning_progress_reward"] += 0.5
                    reasons.append(f"掌握了新技能 '{sid}'！+0.5")

        # 7. 🏆 阶段完成奖励
        if self.curriculum.phases.get(self.curriculum.phase_order[self.curriculum.current_phase_idx]):
            if self.curriculum.phases[self.curriculum.phase_order[self.curriculum.current_phase_idx]].completion >= 0.6:
                result["learning_progress_reward"] += 1.0
                reasons.append("🎉 当前阶段接近完成！+1.0")

        result["total"] = sum([
            result["man_reward"],
            result["help_reward"],
            result["novelty_reward"],
            result["exploration_reward"],
            result["learning_progress_reward"],
        ])

        result["reason"] = " | ".join(reasons) if reasons else ""

        # 记录 session 状态
        if first_word:
            self._session_commands.add(first_word)

        return result

    def get_exploration_prompt(self) -> str:
        """生成给模型的探索提示"""
        guide = self.curriculum.get_current_phase_guide()
        return f"""🔍 探索指南

你是自由的！不需要等待任务。你可以:
  1️⃣ 看看当前目录有什么 (ls -la)
  2️⃣ 阅读文件内容了解环境 (cat)
  3️⃣ 学习新命令 (man / --help)
  4️⃣ 探索其他目录 (cd / find)
  5️⃣ 试试还没用过的命令

记住: 
  - 使用 man ➕ 最高奖励！
  - 发现新命令 ➕ 探索奖励
  - 进入新目录 ➕ 探索奖励

{guide}"""
