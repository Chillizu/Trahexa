"""Reward function — computes step-level and episode-level rewards.

Supports the layered reward architecture:
  Phase 1: pure binary task reward (+1 success, 0 otherwise, -0.1 format error)
  Phase 2: task + curiosity + curriculum + diversity
  Phase 3: curiosity + diversity only (no external tasks)

See config/reward_weights.yaml for weight values per phase.
"""

from __future__ import annotations
import re
import re

from dataclasses import dataclass
from typing import Any


@dataclass
class RewardWeights:
    """Weights for the layered reward function."""
    task: float = 1.0
    step_success: float = 0.1       # reward for each successful command
    progress: float = 0.05          # reward for file/dir state changes
    curiosity: float = 0.0
    curriculum: float = 0.0
    diversity: float = 0.0
    novelty_bonus: float = 0.05     # reward for trying a new command this episode
    repeat_penalty: float = -0.05   # penalty for repeating same command 3+ times
    format_penalty: float = -0.1
    action_tag_penalty: float = -0.15   # for <action> instead of <bash>
    # Self-play specific (Phase 2)
    generator_task_easy: float = 0.0
    generator_task_hard: float = -0.2
    generator_task_good: float = 0.2
    # Self-play quality (Phase 2 additions)
    task_quality_bonus: float = 0.2       # valid self-play task generation
    task_quality_penalty: float = -0.1    # duplicate/invalid task
    skill_extraction_bonus: float = 0.5   # skill-worthy trajectory


class RewardFunction:
    """
    Computes rewards for the Agent's actions.

    Phase 1 behavior:
      - Task completed on FINISH → +1.0
      - Parse error (unparseable action) → -0.1
      - All other steps → 0.0

    The reward is sparse — the model must learn long-range credit assignment
    through GRPO's trajectory-level advantage computation.
    """

    def __init__(
        self,
        weights: RewardWeights | None = None,
        phase: int = 1,
    ):
        self.weights = weights or RewardWeights()
        self.phase = phase

    def compute(
        self,
        task_id: str,
        completed: bool = False,
        is_finish: bool = False,
        is_parse_error: bool = False,
        step_index: int = 0,
        step_count: int = 0,
        exit_code: int = -1,
        state_changes: list[str] = None,
        command: str = "",
        used_commands: list[str] = None,
        curiosity_signal: float = 0.0,
        curriculum_progress: float = 0.0,
        diversity_signal: float = 0.0,
        # Self-play specific (Phase 2)
        task_quality: str = "",  # "valid", "duplicate", or ""
        skill_worthy: bool = False,
        **kwargs,
    ) -> float:
        """Compute reward for a single step.

        Phase 1 reward sources:
        - Task completed + FINISH → +1.0
        - Successful command (exit_code=0) → +0.1
        - File/dir state changes → +0.05 per change (max 3)
        - Novel command (first use this episode) → +0.05
        - Repeated command (used 3+ times) → -0.05
        - Parse error → -0.1
        """
        reward = 0.0
        state_changes = state_changes or []
        used_commands = used_commands or []

        # Phase 1: Binary task reward + dense step rewards + diversity
        if self.phase >= 1:
            if is_finish and completed:
                reward += self.weights.task  # +1.0
            if is_parse_error:
                reward += self.weights.format_penalty
            # Penalty for using pre-trained <action> format instead of <bash>
            if command and re.search(r"<action>", command):
                reward += self.weights.action_tag_penalty  # -0.1
            if exit_code == 0 and not is_finish:
                reward += self.weights.step_success  # +0.1
            if state_changes:
                reward += self.weights.progress * min(len(state_changes), 3)
            # Novelty / repetition
            if command:
                base_cmd = command.split()[0] if command.split() else command
                count = sum(1 for c in used_commands if c.split()[0] == base_cmd)
                if count == 0:
                    reward += self.weights.novelty_bonus  # first use
                elif count >= 3:
                    reward += self.weights.repeat_penalty
        # Phase 2+: Add intrinsic rewards
        if self.phase >= 2:
            reward += (
                self.weights.curiosity * curiosity_signal +
                self.weights.curriculum * curriculum_progress +
                self.weights.diversity * diversity_signal
            )
            # Self-play task quality bonus
            if task_quality == "valid":
                reward += self.weights.task_quality_bonus
            elif task_quality == "duplicate":
                reward += self.weights.task_quality_penalty
            # Skill extraction bonus
            if skill_worthy:
                reward += self.weights.skill_extraction_bonus

        # Phase 3: No task reward, pure intrinsic
        # (handled by setting weights.task = 0.0 in reward_weights.yaml)

        return reward

    def compute_episode_reward(
        self,
        task_id: str,
        completed: bool,
        step_count: int,
        trajectory_steps: list[Any],
    ) -> float:
        """
        Compute total episode reward from trajectory.

        Used for GRPO advantage computation (group comparison).
        For Phase 1, this is simply 1.0 if completed, 0.0 otherwise.
        """
        if self.phase == 1:
            return 1.0 if completed else 0.0

        # Phase 2+: sum step-level rewards
        return sum(
            step.reward if hasattr(step, 'reward') else 0.0
            for step in trajectory_steps
        )


# ── Factory functions ────────────────────────────────────────────────

def create_phase1_reward() -> RewardFunction:
    """Create the Phase 1 reward function (binary + dense + diversity)."""
    weights = RewardWeights(
        task=1.0,
        step_success=0.1,
        progress=0.05,
        novelty_bonus=0.05,
        repeat_penalty=-0.05,
        curiosity=0.0,
        curriculum=0.0,
        diversity=0.0,
        format_penalty=-0.1,
    )
    return RewardFunction(weights=weights, phase=1)


def create_phase2_reward() -> RewardFunction:
    """Create the Phase 2 reward function (task + intrinsic)."""
    weights = RewardWeights(
        task=1.0,
        step_success=0.1,
        progress=0.05,
        novelty_bonus=0.05,
        repeat_penalty=-0.05,
        curiosity=0.3,
        curriculum=0.2,
        diversity=0.1,
        format_penalty=-0.1,
        generator_task_easy=0.0,
        generator_task_hard=-0.2,
        generator_task_good=0.2,
        task_quality_bonus=0.2,
        task_quality_penalty=-0.1,
        skill_extraction_bonus=0.5,
    )
    return RewardFunction(weights=weights, phase=2)


def create_phase3_reward() -> RewardFunction:
    """Create the Phase 3 reward function (pure intrinsic)."""
    weights = RewardWeights(
        task=0.0,
        curiosity=0.6,
        curriculum=0.0,
        diversity=0.4,
        format_penalty=-0.05,
    )
    return RewardFunction(weights=weights, phase=3)
