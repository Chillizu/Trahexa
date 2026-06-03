#!/usr/bin/env python3
"""Phase 0 PoC — End-to-end loop: Ollama → Docker → Ollama → Docker → …

Verifies the entire pipeline works before any training happens.
Uses gemma4:e4b (teacher) to drive the sandbox, no student model needed.

Usage:
  python3 scripts/poc_loop.py --steps 5
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from train.ollama_client import OllamaClient, extract_bash, extract_thought, has_finish

SYSTEM_PROMPT = """You are an AI agent in a Linux terminal sandbox.
You can execute bash commands to explore the environment and complete tasks.

Always think step by step, then output exactly one action.

Output format:
<thought>your reasoning here</thought>
<bash>the command to execute</bash>

When the task is complete, output:
<finish/>"""


def build_prompt(history: list[str], task: str) -> str:
    """Build prompt from conversation history."""
    lines = [
        f"Task: {task}",
        "",
    ]
    for h in history[-8:]:  # last 8 exchanges
        lines.append(h)
    lines.append("\nWhat do you do next?")
    return "\n".join(lines)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5, help="max loop steps")
    parser.add_argument("--task", type=str, default="Explore the sandbox environment. List files, check what's available, and create a file with today's date.")
    args = parser.parse_args()

    # ── Init ────────────────────────────────────────────────
    print("=" * 60)
    print("   Phase 0 PoC — Ollama → Docker → Ollama → Docker")
    print("=" * 60)

    olly = OllamaClient()

    # Use 3 retries per step for gemma4 (slow model, sometimes truncates)
    max_retries = 3

    sandbox = DockerSandbox(DockerSandboxConfig(
        network="none",
        memory_limit="512m",
        cpu_limit=2,
        timeout_per_action=30,
    ))
    sandbox.start()
    print(f"✅ Docker sandbox started (ID: {sandbox.container.id[:12]})")

    # ── Loop ────────────────────────────────────────────────
    history: list[str] = []
    success_count = 0
    fail_count = 0

    for step in range(args.steps):
        print(f"\n{'─' * 60}")
        print(f"  Step {step + 1}/{args.steps}")
        print(f"{'─' * 60}")

        # Get state
        state = sandbox.get_state()
        state_str = f"[cwd:{state.cwd}] [files:{len(state.files)}] [changes:{state.changes}]"
        print(f"  State: {state_str}")

        # Retry loop for unreliable gemma4 responses
        cmd = None
        finished = False
        for attempt in range(max_retries):
            prompt = build_prompt(history, f"{args.task}\n\nCurrent state: {state_str}")

            t0 = time.time()
            response = olly.generate(prompt, system=SYSTEM_PROMPT, temperature=0.5, max_tokens=512)
            elapsed = time.time() - t0

            thought = extract_thought(response)
            cmd = extract_bash(response)
            finished = has_finish(response)

            if thought:
                print(f"  🤔 {thought[:120]}")

            if finished:
                print(f"  🏁 Ollama wants to finish (t={elapsed:.1f}s)")
                break

            if cmd:
                print(f"  Ollama ({elapsed:.1f}s): extracted cmd")
                break
            else:
                print(f"  ⚠️  Attempt {attempt + 1}: no cmd, retrying... (got: \"{response[:60]}...\")")

        if finished:
            print("  🏁 Agent finished the task")
            break

        if not cmd:
            print("  ❌ All retries exhausted, moving on")
            fail_count += 1
            continue

        # Execute in Docker
        print(f"  $ {cmd}")
        try:
            result = await sandbox.execute("bash", cmd, None)
            success = result.exit_code == 0
            out_preview = (result.stdout or "")[:200]
            err_preview = (result.stderr or "")[:100]

            if success:
                print(f"  ✅ exit={result.exit_code}")
                if out_preview:
                    print(f"     stdout: {out_preview}")
                success_count += 1
            else:
                print(f"  ❌ exit={result.exit_code}")
                if err_preview:
                    print(f"     stderr: {err_preview}")
                fail_count += 1

            # Add to history
            status = "✓" if success else "✗"
            history.append(f"> {cmd}")
            history.append(f"[{status} exit={result.exit_code}] {out_preview[:80]}")

        except Exception as e:
            print(f"  💥 Error: {e}")
            history.append(f"> {cmd}")
            history.append(f"[!] {str(e)[:60]}")
            fail_count += 1

    # ── Summary ─────────────────────────────────────────────
    sandbox.stop()

    print(f"\n{'=' * 60}")
    print(f"  PoC Complete!")
    print(f"  Total steps:  {args.steps}")
    print(f"  Successful:   {success_count}")
    print(f"  Failed:       {fail_count}")
    print(f"  Success rate: {success_count / max(success_count + fail_count, 1):.0%}")
    print(f"{'=' * 60}")

    return 0 if success_count > fail_count else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
