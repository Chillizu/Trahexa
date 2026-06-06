#!/usr/bin/env python3
"""Phase 1.2 — Generate CoT training data using gemma4 teacher.

Produces a JSONL file with {"input": ..., "target": ...} format
for SFT training of the student model.

Usage:
  python3 scripts/data_generator.py --count 100 --output data/cot_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.ollama_client import OllamaClient, extract_bash, extract_thought


# ── Task templates ──────────────────────────────────────────────────

TASKS = [
    # Difficulty 1: Basic file ops
    "List all files in the current directory",
    "List all .txt files in current directory",
    "Create an empty file named test.txt",
    "Create a file greeting.txt with content 'hello world'",
    "List files with details (permissions, size, date)",
    "List all files including hidden ones",
    "Create a file named data.txt containing '12345'",

    # Difficulty 2: File + system
    "Print the current working directory",
    "Count the number of lines in /etc/passwd",
    "Create a directory named myfolder",
    "Create nested directories a/b/c",
    "Check if Python3 is installed and save version to version.txt",
    "Print the HOME environment variable",
    "Create a file with today's date as content",
    "List files sorted by modification time",
    "Show first 5 lines of /etc/passwd",
    "Copy file.txt to file_backup.txt",
    "Rename old.txt to new.txt",
    "Count words in a file word_count.txt after creating it with 'hello world foo bar'",

    # Difficulty 3: Search + filter
    "Find all .py files in current directory",
    "Find files containing the word 'error' in current directory",
    "Search for 'root' in /etc/passwd",
    "Calculate the size of /bin directory in bytes",
    "List all directories only (no files)",
    "Find files larger than 1KB in current directory",
    "Count how many files are in /etc directory",
    "List files with human-readable sizes",
    "Create a script that prints 'Hello from script' and run it",
    "Find all files modified in the last 7 days",

    # Difficulty 4: Multi-step
    "Create directory structure project/src and project/tests, then create a main.py that prints 'hello'",
    "Write a Python script add.py that takes 2 args and prints their sum, then test with 3+5",
    "Create a file, write 'line1\nline2\nline3' into it, then count its lines",
    "Create 3 files (a.txt, b.txt, c.txt), then list only .txt files sorted by name",
    "Write a shell script that prints 'done', make it executable, and run it",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100,
                        help="number of samples to generate (default: 100)")
    parser.add_argument("--output", type=str, default="data/cot_train.jsonl",
                        help="output JSONL path")
    parser.add_argument("--tasks", type=str, default=None,
                        help="optional custom tasks file (one per line)")
    return parser.parse_args()


def state_descriptions() -> list[str]:
    """Generate realistic sandbox state descriptions."""
    dirs = ["/home/agent_user/workspace", "/home/agent_user", "/tmp", "/home/agent_user/workspace/project"]
    file_counts = [0, 1, 2, 3, 5, 10]
    states = []
    for d in dirs:
        for n in file_counts:
            states.append(f"[cwd:{d}] [files:{n}]")
    return states


def build_prompt(task: str, state: str, history: list[str] | None = None) -> str:
    """Build prompt for gemma4 to generate CoT + action."""
    lines = [f"Current state: {state}"]
    if history:
        for h in history[-4:]:
            lines.append(h)
    lines.append(f"\nTask: {task}")
    lines.append("\nThink step by step, then output exactly one bash command.")
    return "\n".join(lines)


def generate_sample(
    client: OllamaClient,
    task: str,
    state: str,
    max_attempts: int = 3,
) -> dict | None:
    """Generate one training sample (input + target)."""
    prompt = build_prompt(task, state)

    for attempt in range(max_attempts):
        response = client.generate(
            prompt,
            system="You are a helpful AI agent in a Linux terminal. "
                   "Output <thought>your reasoning</thought> then <bash>the command</bash>.",
            temperature=0.7,
            max_tokens=512,
            timeout=180,
        )

        if not response:
            time.sleep(1)
            continue

        thought = extract_thought(response)
        cmd = extract_bash(response)

        if not cmd:
            continue

        # Basic validation: command should start with a common Linux command
        first_word = cmd.split()[0].lower() if cmd.split() else ""
        valid_commands = {
            "ls", "cd", "cat", "echo", "mkdir", "touch", "rm", "cp", "mv",
            "grep", "find", "sort", "wc", "head", "tail", "pwd", "whoami",
            "chmod", "python3", "python", "bash", "sh", "date", "cal",
            "df", "du", "file", "stat", "tee", "tr", "cut", "uniq",
            "diff", "comm", "seq", "printf", "which", "test", "[",
        }
        if first_word not in valid_commands and not first_word.startswith("ls"):
            # Try again, this might be natural language
            continue

        # Build input (system + state + task)
        input_text = f"Terminal.\n{state}\n{task}\n> "

        # Build target (thought + command)
        if thought:
            target = f"<thought>{thought}</thought>\n<bash>{cmd}</bash>"
        else:
            target = f"<bash>{cmd}</bash>"

        return {
            "input": input_text,
            "target": target,
            "task": task,
            "command": cmd,
            "thought": thought or "",
        }

    return None


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Load tasks
    if args.tasks:
        with open(args.tasks) as f:
            tasks = [line.strip() for line in f if line.strip()]
    else:
        tasks = TASKS

    states = state_descriptions()
    client = OllamaClient()

    print(f"Generating {args.count} training samples...")
    print(f"Task pool: {len(tasks)} tasks")
    print(f"State pool: {len(states)} states")
    print(f"Output: {args.output}\n")

    samples = []
    attempts = 0
    t0 = time.time()

    while len(samples) < args.count and attempts < args.count * 5:
        task = random.choice(tasks)
        state = random.choice(states)
        attempts += 1

        sample = generate_sample(client, task, state)
        if sample:
            samples.append(sample)
            elapsed = time.time() - t0
            rate = len(samples) / (elapsed / 60) if elapsed > 0 else 0
            print(f"  [{len(samples):3d}/{args.count}] "
                  f"{sample['command'][:40]:40s} "
                  f"({elapsed / 60:.1f}min, {rate:.0f}/min)")

    # Save
    with open(args.output, "w") as f:
        for s in samples:
            f.write(json.dumps({"input": s["input"], "target": s["target"]}, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    print(f"\nDone! Generated {len(samples)} samples in {elapsed / 60:.1f} min")
    print(f"  Success rate: {len(samples) / max(attempts, 1):.0%}")
    print(f"  Saved to: {args.output}")

    # Print sample
    if samples:
        print(f"\nSample:\n  input:  {samples[0]['input'][:80]}...")
        print(f"  target: {samples[0]['target'][:120]}...")


if __name__ == "__main__":
    main()
