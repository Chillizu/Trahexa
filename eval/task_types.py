"""Task types and loading — zero external dependencies beyond yaml.

Separated from task_evaluator.py so task definitions can be loaded
without requiring the Docker SDK to be installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml


# ── Types ───────────────────────────────────────────────────────────

@dataclass
class Verification:
    type: str
    path: str | None = None
    expected: str | None = None
    pattern: str | None = None
    script: str | None = None
    children: list[Verification] | None = None


@dataclass
class Task:
    id: str
    description: str
    category: str
    difficulty: float
    max_steps: int
    verification: Verification

    @classmethod
    def from_dict(cls, data: dict) -> Task:
        verif_data = data["verification"]
        children = None
        if verif_data.get("children"):
            children = [Verification(**c) for c in verif_data["children"]]
        return cls(
            id=data["id"],
            description=data["description"],
            category=data.get("category", "unknown"),
            difficulty=data.get("difficulty", 1),
            max_steps=data.get("max_steps", 50),
            verification=Verification(
                type=verif_data["type"],
                path=verif_data.get("path"),
                expected=verif_data.get("expected"),
                pattern=verif_data.get("pattern"),
                script=verif_data.get("script"),
                children=children,
            ),
        )


@dataclass
class EvaluationResult:
    task_id: str
    passed: bool
    failure_reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


# ── Task loading ────────────────────────────────────────────────────

def load_tasks(yaml_path: str) -> tuple[list[Task], list[Task]]:
    """Load train and hold-out tasks from YAML config."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)

    train_tasks = [Task.from_dict(t) for t in data.get("train_tasks", [])]
    holdout_tasks = [Task.from_dict(t) for t in data.get("holdout_tasks", [])]

    return train_tasks, holdout_tasks
