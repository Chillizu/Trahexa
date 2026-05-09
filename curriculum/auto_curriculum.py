"""Auto-curriculum: difficulty-sorted task queue with Thompson Sampling.

Manages task difficulty estimation, ZPD filtering, and exploration-
exploitation balanced task selection.
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from typing import Any

from sentence_transformers import SentenceTransformer


EMBED_MODEL = "all-MiniLM-L6-v2"


class Curriculum:
    """Task queue with difficulty estimation and Thompson Sampling selection."""

    def __init__(
        self,
        zpd_low: float = 0.30,
        zpd_high: float = 0.70,
        active_queue_min: int = 20,
        queue_max: int = 100,
    ):
        self.zpd_low = zpd_low
        self.zpd_high = zpd_high
        self.active_queue_min = active_queue_min
        self.queue_max = queue_max

        # Queues: each has {task_id: TaskStats}
        self.active: dict[str, TaskStats] = {}
        self.too_easy: dict[str, TaskStats] = {}
        self.too_hard: dict[str, TaskStats] = {}

        self._embedder: SentenceTransformer | None = None
        self._easy_centroid: list[float] | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def add_task(self, task_id: str, description: str) -> str:
        """Add a task with difficulty estimation. Returns assigned queue."""
        embedding = self.embedder.encode(description).tolist()
        difficulty = self._estimate_difficulty(embedding)
        stats = TaskStats(
            task_id=task_id,
            description=description,
            embedding=embedding,
            difficulty=difficulty,
            successes=0,
            failures=0,
        )

        # Assign to queue based on ZPD
        if difficulty < self.zpd_low:
            self.too_easy[task_id] = stats
            return "too_easy"
        elif difficulty > self.zpd_high:
            self.too_hard[task_id] = stats
            return "too_hard"
        else:
            if len(self.active) >= self.queue_max:
                # Evict the least-sampled task
                evict = min(self.active.values(), key=lambda s: s.total_attempts)
                del self.active[evict.task_id]
            self.active[task_id] = stats
            return "active"

    def select_task(self) -> str | None:
        """Select a task via Thompson Sampling. Returns task_id or None."""
        if not self.active:
            return None

        # Thompson Sampling: sample each task's beta distribution
        best_score = -float("inf")
        best_id = None
        for tid, stats in self.active.items():
            # Beta(α=successes+1, β=failures+1)
            alpha = stats.successes + 1
            beta = stats.failures + 1
            sample = random.betavariate(alpha, beta)
            if sample > best_score:
                best_score = sample
                best_id = tid

        return best_id

    def record_outcome(self, task_id: str, success: bool) -> None:
        """Record a task outcome and potentially reclassify."""
        stats = (
            self.active.get(task_id)
            or self.too_easy.get(task_id)
            or self.too_hard.get(task_id)
        )
        if not stats:
            return

        if success:
            stats.successes += 1
        else:
            stats.failures += 1

        # Re-classify based on updated SR
        if stats.total_attempts >= 5:
            sr = stats.success_rate
            if sr > self.zpd_high:
                # Too easy → move to easy queue
                self.active.pop(task_id, None)
                self.too_easy[task_id] = stats
            elif sr < self.zpd_low:
                # Too hard → move to hard queue
                self.active.pop(task_id, None)
                self.too_hard[task_id] = stats

    def needs_refill(self) -> bool:
        """Check if active queue needs more tasks."""
        return len(self.active) < self.active_queue_min

    def add_batch(self, descriptions: list[str]) -> int:
        """Add multiple tasks. Returns count added to active queue."""
        active_count = 0
        for desc in descriptions:
            tid = f"gen_{int(time.time())}_{len(desc)}"
            queue = self.add_task(tid, desc)
            if queue == "active":
                active_count += 1
        return active_count

    def get_stats(self) -> dict[str, int]:
        """Get queue size statistics."""
        return {
            "active": len(self.active),
            "too_easy": len(self.too_easy),
            "too_hard": len(self.too_hard),
            "total": len(self.active) + len(self.too_easy) + len(self.too_hard),
        }

    def _estimate_difficulty(self, embedding: list[float]) -> float:
        """Estimate task difficulty from embedding distance to easy centroid."""
        if self._easy_centroid is None:
            return 0.5  # default medium difficulty

        dist = self._cosine_distance(embedding, self._easy_centroid)
        # Normalize to 0-1; farther = harder
        return min(max(dist, 0.0), 1.0)

    def _cosine_distance(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        if na == 0 or nb == 0:
            return 0.5
        return 1 - (dot / (na * nb))

    def update_easy_centroid(self, descriptions: list[str]) -> None:
        """Update the easy-task centroid from known-easy task descriptions."""
        if not descriptions:
            return
        embeddings = self.embedder.encode(descriptions)
        centroid = [float(sum(dim)) / len(dim) for dim in zip(*embeddings)]
        self._easy_centroid = centroid


class TaskStats:
    """Statistics for a single curriculum task."""

    def __init__(
        self,
        task_id: str,
        description: str,
        embedding: list[float],
        difficulty: float = 0.5,
        successes: int = 0,
        failures: int = 0,
    ):
        self.task_id = task_id
        self.description = description
        self.embedding = embedding
        self.difficulty = difficulty
        self.successes = successes
        self.failures = failures

    @property
    def total_attempts(self) -> int:
        return self.successes + self.failures

    @property
    def success_rate(self) -> float:
        if self.total_attempts == 0:
            return 0.0
        return self.successes / self.total_attempts
