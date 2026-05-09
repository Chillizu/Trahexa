"""Experience buffer — stores episode trajectories for GRPO training.

Supports:
  - FIFO storage with configurable max size
  - Sampling for mini-batch training
  - Advantage computation (group-relative for GRPO)
  - Statistics tracking
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class BufferStats:
    total_episodes: int = 0
    completed_episodes: int = 0
    avg_reward: float = 0.0
    avg_steps: float = 0.0
    success_rate: float = 0.0
    buffer_size: int = 0
    buffer_max: int = 1024


class ExperienceBuffer:
    """
    FIFO buffer for episode results. Older episodes are evicted when full.

    GRPO requires group-relative advantages: for each task, multiple rollouts
    are compared against each other (not against a global value baseline).
    """

    def __init__(self, max_episodes: int = 1024):
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_episodes)
        self._max = max_episodes
        self._total_added = 0
        self._total_completed = 0
        self._reward_sum = 0.0
        self._steps_sum = 0

    def add(self, episode: Any) -> None:
        """
        Add an EpisodeResult to the buffer.

        Stores a dict representation of the episode for flexibility
        (doesn't require importing sandbox types).
        """
        ep_dict = {
            "trajectory": episode.trajectory,
            "total_reward": episode.total_reward,
            "completed": episode.completed,
            "task_id": episode.task_id,
            "step_count": episode.step_count,
            "rollout_index": episode.rollout_index,
            "task_source": getattr(episode, "task_source", "phase1"),
            "skill_id": getattr(episode, "skill_id", None),
        }
        self._buffer.append(ep_dict)
        self._total_added += 1
        if episode.completed:
            self._total_completed += 1
        self._reward_sum += episode.total_reward
        self._steps_sum += episode.step_count

    def add_batch(self, episodes: Sequence[Any]) -> None:
        """Add multiple episodes at once."""
        for ep in episodes:
            self.add(ep)

    def sample(self, n: int) -> list[dict[str, Any]]:
        """Randomly sample n episodes (with replacement if needed)."""
        import random

        if len(self._buffer) == 0:
            return []
        if n <= len(self._buffer):
            return random.sample(list(self._buffer), n)
        else:
            # With replacement
            return [random.choice(list(self._buffer)) for _ in range(n)]

    def sample_grouped(self, n_per_task: int = 8) -> list[list[dict[str, Any]]]:
        """
        Sample episodes grouped by task_id (needed for GRPO group comparison).

        Returns list of groups, where each group contains episodes for the same task.
        """
        # Group by task_id
        groups: dict[str, list[dict]] = {}
        for ep in self._buffer:
            groups.setdefault(ep["task_id"], []).append(ep)

        # Return groups with enough episodes
        valid_groups = [g for g in groups.values() if len(g) >= n_per_task]
        return valid_groups

    def sample_mixed(self, n: int, phase1_ratio: float = 0.20) -> list[dict[str, Any]]:
        """
        Sample episodes with mixed replay.

        - phase1_ratio% of samples drawn from Phase 1 episodes
        - Remaining from Phase 2 (self-play) episodes
        """
        import random

        phase1 = [ep for ep in self._buffer if ep.get("task_source") == "phase1"]
        phase2 = [ep for ep in self._buffer if ep.get("task_source") != "phase1"]

        n1 = max(1, int(n * phase1_ratio))
        n2 = n - n1

        result = []
        if phase1 and n1 > 0:
            result += random.sample(phase1, min(n1, len(phase1)))
        if phase2 and n2 > 0:
            result += random.sample(phase2, min(n2, len(phase2)))

        # Fallback: fill remaining from any source
        if len(result) < n and len(self._buffer) > 0:
            remaining = [ep for ep in self._buffer if ep not in result]
            if remaining:
                result += random.sample(remaining, min(n - len(result), len(remaining)))

        return result

    def latest(self, n: int = 10) -> list[dict[str, Any]]:
        """Get the n most recent episodes."""
        buf_list = list(self._buffer)
        return buf_list[-n:] if n < len(buf_list) else buf_list

    def stats(self) -> BufferStats:
        """Get current buffer statistics."""
        n = len(self._buffer)
        if n == 0:
            return BufferStats(buffer_max=self._max)

        completed = sum(1 for ep in self._buffer if ep["completed"])
        rewards = [ep["total_reward"] for ep in self._buffer]
        steps = [ep["step_count"] for ep in self._buffer]

        return BufferStats(
            total_episodes=self._total_added,
            completed_episodes=self._total_completed,
            avg_reward=sum(rewards) / n if rewards else 0.0,
            avg_steps=sum(steps) / n if steps else 0.0,
            success_rate=completed / n if n else 0.0,
            buffer_size=n,
            buffer_max=self._max,
        )

    def clear(self) -> None:
        """Clear the buffer."""
        self._buffer.clear()
        self._total_added = 0
        self._total_completed = 0
        self._reward_sum = 0.0
        self._steps_sum = 0

    def __len__(self) -> int:
        return len(self._buffer)

    def __bool__(self) -> bool:
        return len(self._buffer) > 0


# ── Advantage computation (GRPO) ─────────────────────────────────────

def compute_grpo_advantages(
    group_rewards: list[float],
    eps: float = 1e-8,
) -> list[float]:
    """
    Compute group-relative advantages for GRPO.

    Instead of using a value function baseline, GRPO normalizes rewards
    within a group of rollouts for the same task.

    advantage_i = (reward_i - mean(group_rewards)) / (std(group_rewards) + eps)

    This means:
    - Better-than-average rollouts get positive advantage
    - Worse-than-average rollouts get negative advantage
    """
    if len(group_rewards) < 2:
        return [0.0] * len(group_rewards)

    mean = sum(group_rewards) / len(group_rewards)
    variance = sum((r - mean) ** 2 for r in group_rewards) / len(group_rewards)
    std = math.sqrt(variance)

    if std < eps:
        return [0.0] * len(group_rewards)

    return [(r - mean) / std for r in group_rewards]


def compute_returns(
    rewards: Sequence[float],
    gamma: float = 0.99,
) -> list[float]:
    """
    Compute discounted returns for a trajectory.

    G_t = sum_{k=0}^{T-t} gamma^k * r_{t+k}
    """
    T = len(rewards)
    returns = [0.0] * T
    running = 0.0
    for t in range(T - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns
