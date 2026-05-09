"""Skill extraction from successful trajectories.

Analyzes successful episodes, extracts reusable command sequences,
and adds them to the skill store with auto-generated descriptions.
"""

from __future__ import annotations

import time
from typing import Any

from train.skill_store import SkillStore


# Common command verbs for description generation
CMD_VERBS = {
    "ls": "list", "cd": "navigate to", "cat": "view", "echo": "echo",
    "grep": "search", "find": "find", "mkdir": "create directory",
    "touch": "create file", "rm": "remove", "cp": "copy",
    "mv": "move", "head": "show first lines", "tail": "show last lines",
    "wc": "count lines", "sort": "sort", "uniq": "deduplicate",
    "cut": "cut fields", "tr": "translate characters",
    "sed": "stream edit", "awk": "process text",
    "chmod": "change permissions", "diff": "compare files",
    "tee": "tee output", "xargs": "build and execute",
    "pwd": "print working directory",
}


class SkillExtractor:
    """Extracts reusable skills from successful trajectories."""

    def __init__(
        self,
        skill_store: SkillStore,
        min_successes: int = 3,
        min_success_rate: float = 0.80,
    ):
        self.skill_store = skill_store
        self.min_successes = min_successes
        self.min_success_rate = min_success_rate
        self._pending_episodes: list[dict[str, Any]] = []
        self._extraction_count = 0

    def add_episode(self, episode: dict[str, Any]) -> None:
        """Add a completed episode for potential extraction."""
        self._pending_episodes.append(episode)

    def extract(self) -> list[dict[str, Any]]:
        """Process pending episodes and extract new skills.
        
        Returns list of extracted skill dicts.
        """
        extracted = []
        completed_ids = set()

        for ep in self._pending_episodes:
            task_desc = ep.get("task_description", "")
            traj = ep.get("trajectory", [])
            completed = ep.get("completed", False)

            if not completed or not traj:
                continue

            # Extract commands from trajectory
            commands = []
            for step in traj:
                cmd = step.get("action_content", "")
                if cmd and cmd not in commands:
                    commands.append(cmd)

            if len(commands) < 1:
                continue

            # Generate skill description
            description = self._generate_description(commands, task_desc)

            # Add to skill store (dedup handled internally)
            skill = self.skill_store.add_skill(description, commands)
            if skill:
                extracted.append({
                    "skill_id": skill.skill_id,
                    "description": description,
                    "commands": commands,
                })

            completed_ids.add(id(ep))

        # Remove processed episodes
        self._pending_episodes = [
            ep for ep in self._pending_episodes if id(ep) not in completed_ids
        ]
        self._extraction_count += len(extracted)
        return extracted

    def trigger_check(self) -> list[dict[str, Any]]:
        """Check if extraction should run (every 10 successful episodes)."""
        success_count = sum(1 for ep in self._pending_episodes if ep.get("completed"))
        if success_count >= 10:
            return self.extract()
        return []

    def _generate_description(self, commands: list[str], task_desc: str) -> str:
        """Auto-generate a human-readable skill description."""
        # Try to derive from task description first
        if task_desc and len(task_desc) > 10:
            # Truncate and clean
            desc = task_desc.replace("<task>", "").replace("</task>", "").strip()
            if desc:
                return desc

        # Fallback: build from commands
        parts = []
        for cmd in commands[:3]:
            verb = cmd.split()[0] if cmd.split() else cmd
            target = cmd.split()[-1] if len(cmd.split()) > 1 else ""
            label = CMD_VERBS.get(verb, verb)
            if target:
                parts.append(f"{label} {target}")
            else:
                parts.append(label)

        if not parts:
            return " ".join(commands[:2])
        return " by ".join(parts)

    def get_pending_count(self) -> int:
        return len(self._pending_episodes)

    def get_extraction_count(self) -> int:
        return self._extraction_count
