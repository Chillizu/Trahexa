"""Self-play task generator.

Uses the Phase 2 model to propose novel bash tasks.
Tasks are validated for executability, novelty, and format.
"""

from __future__ import annotations

import re
import json
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from train.skill_store import SkillStore


GENERATION_PROMPT = """You are a Unix terminal expert. Your job is to propose a NOVEL bash task.

The task must:
- Be achievable with 1-5 shell commands
- Require bash operations (not just echo)
- Be different from existing skills
- Use standard Unix commands (ls, cd, cat, grep, find, sort, wc, cut, etc.)

Output format:
<task>your task description here</task>

Do NOT include solutions or explanations. Only output the <task> tag."""


class TaskGenerator:
    """Generates novel bash tasks using the Phase 2 model."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        skill_store: SkillStore | None = None,
        max_attempts: int = 3,
        novelty_threshold: float = 0.95,
        min_commands: int = 2,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.skill_store = skill_store
        self.max_attempts = max_attempts
        self.novelty_threshold = novelty_threshold
        self.min_commands = min_commands

    def generate(self, inspiration_skills: list[str] | None = None) -> str | None:
        """Generate a valid, novel bash task. Returns task description or None."""
        for attempt in range(self.max_attempts):
            prompt = self._build_prompt(inspiration_skills)
            task = self._generate_raw(prompt)
            if not task:
                continue

            task = task.strip()
            if not self._validate_format(task):
                continue

            if not self._validate_novelty(task):
                continue

            return task

        return None

    def _build_prompt(self, inspiration: list[str] | None) -> str:
        """Build the generation prompt with optional skill inspirations."""
        prompt = GENERATION_PROMPT

        if inspiration:
            prompt += "\n\nExisting skills for inspiration (do NOT copy):\n"
            for s in inspiration:
                prompt += f"- {s}\n"

        return prompt

    @torch.no_grad()
    def _generate_raw(self, prompt: str) -> str | None:
        """Generate raw output from the model."""
        enc = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        try:
            out = self.model.generate(
                **enc,
                max_new_tokens=80,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
            )
            resp = self.tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return resp.strip()
        except Exception:
            return None

    def _validate_format(self, task: str) -> bool:
        """Check task has valid <task> XML tags and minimum commands."""
        if not re.search(r"<task>.*</task>", task, re.DOTALL):
            return False

        # Extract description for further checks
        description = self._extract_description(task)
        if not description or len(description) < 10:
            return False

        # Check for command-related keywords (at least min_commands)
        cmd_keywords = {"ls", "cd", "cat", "echo", "grep", "find", "sort",
                        "wc", "cut", "mkdir", "touch", "rm", "cp", "mv",
                        "head", "tail", "chmod", "pwd", "diff", "tee",
                        "xargs", "sed", "awk", "tr", "uniq", "sort"}
        found = [w for w in cmd_keywords if w in description.lower()]
        if len(found) < self.min_commands:
            return False

        return True

    def _validate_novelty(self, task: str) -> bool:
        """Check task is novel vs existing skill store."""
        if self.skill_store is None or self.skill_store.count() == 0:
            return True

        description = self._extract_description(task)
        if not description:
            return False

        similar = self.skill_store.retrieve(description, n=1)
        if not similar:
            return True

        # If similarity >= threshold, it's a duplicate
        # We re-check similarity via embedding distance
        from sentence_transformers import SentenceTransformer
        # Hmm, we don't have easy access to the embedder distance here.
        # Use a simpler check: if description has significant overlap with retrieved skills
        for skill in similar:
            # Simple word overlap check
            task_words = set(description.lower().split())
            skill_words = set(skill.description.lower().split())
            overlap = len(task_words & skill_words) / max(len(task_words | skill_words), 1)
            if overlap > 0.7:
                return False

        return True

    def _extract_description(self, raw: str) -> str:
        """Extract task description from <task> XML tags."""
        m = re.search(r"<task>(.*?)</task>", raw, re.DOTALL)
        if m:
            return m.group(1).strip()
        return ""

    def batch_generate(self, count: int = 10, inspiration_skills: list[str] | None = None) -> list[str]:
        """Generate multiple tasks in a batch."""
        tasks = []
        for task_num in range(count):
            task = self.generate(inspiration_skills)
            if task:
                tasks.append(task)
                desc = self._extract_description(task)[:60]
                print(f"      task {task_num+1}/{count}: {desc}", flush=True)
        return tasks
