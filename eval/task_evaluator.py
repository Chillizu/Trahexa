"""Task evaluator — verifies whether a task has been completed.

Supports 8 verification types:
  - file_exists, file_content_match, file_content_contains
  - file_not_empty, file_contains_number
  - script_output_match, dir_exists, composite
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from sandbox.docker_env import DockerSandbox

from eval.task_types import Task, Verification, EvaluationResult, load_tasks  # noqa: F401 — re-export


# ── Evaluator ───────────────────────────────────────────────────────

class TaskEvaluator:
    """Verify task completion by running verification rules inside the sandbox."""

    def __init__(self, sandbox: "DockerSandbox"):
        self.sandbox = sandbox

    def verify(self, task: Task) -> EvaluationResult:
        """Run the verification for a single task."""
        return self._verify_rule(task.verification, task.id)

    def _verify_rule(self, rule: Verification, task_id: str) -> EvaluationResult:
        """Recursively evaluate a verification rule."""
        verifiers = {
            "file_exists": self._check_file_exists,
            "file_content_match": self._check_file_content_match,
            "file_content_contains": self._check_file_content_contains,
            "file_not_empty": self._check_file_not_empty,
            "file_contains_number": self._check_file_contains_number,
            "script_output_match": self._check_script_output_match,
            "dir_exists": self._check_dir_exists,
            "composite": self._check_composite,
        }

        verifier = verifiers.get(rule.type)
        if verifier is None:
            return EvaluationResult(
                task_id=task_id,
                passed=False,
                failure_reason=f"Unknown verification type: {rule.type}",
            )

        return verifier(rule, task_id)

    # ── Individual verifiers ──────────────────────────────────────

    def _check_file_exists(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(f"test -f '{full_path}' && echo 'EXISTS' || echo 'NOT_FOUND'")
        if "EXISTS" in stdout:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"File not found: {rule.path}",
        )

    def _check_file_content_match(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(f"cat '{full_path}' 2>/dev/null || echo 'FILE_ERROR'")
        content = stdout.strip()
        expected = rule.expected.strip() if rule.expected else ""
        if content == expected:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"Content mismatch. Expected: '{expected[:50]}', Got: '{content[:50]}'",
            details={"expected": expected, "actual": content},
        )

    def _check_file_content_contains(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(f"cat '{full_path}' 2>/dev/null || echo 'FILE_ERROR'")
        if rule.pattern and rule.pattern in stdout:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"Pattern '{rule.pattern}' not found in {rule.path}",
        )

    def _check_file_not_empty(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(
            f"test -f '{full_path}' && test -s '{full_path}' && echo 'OK' || echo 'EMPTY_OR_MISSING'"
        )
        if "OK" in stdout:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"File empty or missing: {rule.path}",
        )

    def _check_file_contains_number(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(f"cat '{full_path}' 2>/dev/null || echo ''")
        # Check if file contains at least one digit
        if re.search(r'\d', stdout):
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"No number found in {rule.path}",
        )

    def _check_script_output_match(self, rule: Verification, task_id: str) -> EvaluationResult:
        if not rule.script:
            return EvaluationResult(task_id=task_id, passed=False, failure_reason="No script specified")
        full_script = f"cd /home/agent_user/workspace && {rule.script}"
        _, stdout, stderr = self._exec(full_script)
        actual = stdout.strip()
        expected = rule.expected.strip() if rule.expected else ""
        if actual == expected:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"Script output mismatch. Expected: '{expected[:50]}', Got: '{actual[:50]}'",
            details={"stdout": actual, "stderr": stderr},
        )

    def _check_dir_exists(self, rule: Verification, task_id: str) -> EvaluationResult:
        full_path = f"/home/agent_user/workspace/{rule.path}"
        _, stdout, _ = self._exec(f"test -d '{full_path}' && echo 'EXISTS' || echo 'NOT_FOUND'")
        if "EXISTS" in stdout:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"Directory not found: {rule.path}",
        )

    def _check_composite(self, rule: Verification, task_id: str) -> EvaluationResult:
        if not rule.children:
            return EvaluationResult(task_id=task_id, passed=False, failure_reason="No children in composite rule")
        results = [self._verify_rule(child, task_id) for child in rule.children]
        failures = [r for r in results if not r.passed]
        if not failures:
            return EvaluationResult(task_id=task_id, passed=True)
        return EvaluationResult(
            task_id=task_id,
            passed=False,
            failure_reason=f"Composite failed: {len(failures)}/{len(results)} checks failed",
            details={"failures": [f.failure_reason for f in failures]},
        )

    def _exec(self, cmd: str) -> tuple[int, str, str]:
        """Execute in sandbox and return exit_code, stdout, stderr."""
        try:
            result = self.sandbox.container.exec_run(
                cmd=["bash", "-c", cmd],
                user="agent_user",
                workdir="/home/agent_user/workspace",
                demux=True,
            )
            exit_code = result.exit_code or 0
            stdout = (result.output[0] or b"").decode("utf-8", errors="replace")
            stderr = (result.output[1] or b"").decode("utf-8", errors="replace")
        except Exception as e:
            return 1, "", str(e)
        return exit_code, stdout, stderr
