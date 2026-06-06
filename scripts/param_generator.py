#!/usr/bin/env python3
"""Phase 1.3 — Random command parameter generator.

Generates diverse command+parameter combinations for training data.
Ensures the student model learns GENERALIZATION, not memorization.

Usage:
  python3 scripts/param_generator.py --count 100 --output data/param_data.jsonl
  python3 scripts/param_generator.py --validate   # check param validity
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
from typing import Any


# ── Command templates with parameter options ────────────────────────

# Each entry: (command, [list of param variations], task_description_template)
COMMANDS = [
    ("ls", ["-l", "-la", "-lt", "-lh", "-lS", "-ltr", "-R", "-1", "-d */"], 
     "List {} with {params}"),
    ("ls", ["*.txt", "*.py", "*.md", "-d */"], 
     "List {target} files"),
    ("echo", ['"hello"', '"done"', '"ok"', '"test"', '"$(date)"'],
     "Print {params}"),
    ("mkdir", ["testdir", "mydir", "data", "temp", "output", "-p a/b/c"],
     "Create a directory named {target}"),
    ("touch", ["test.txt", "file.txt", "data.csv", "notes.md", "script.sh"],
     "Create an empty file {target}"),
    ("cat", ["/etc/passwd", "/etc/hostname", "/etc/os-release"],
     "View contents of {target}"),
    ("wc", ["-l /etc/passwd", "-w /etc/passwd", "-c /etc/passwd", "-l /etc/hostname"],
     "Count {params} in {target}"),
    ("head", ["-5 /etc/passwd", "-10 /etc/passwd", "-3 /etc/hostname"],
     "Show first {n} lines of {target}"),
    ("tail", ["-5 /etc/passwd", "-3 /etc/hostname"],
     "Show last {n} lines of {target}"),
    ("find", [". -name '*.txt'", ". -name '*.py'", ". -size +1k", ". -mtime -7", "/etc -name '*.conf'"],
     "Find {target}"),
    ("grep", ["root /etc/passwd", "system /etc/hostname", "bash /etc/shells"],
     "Search for '{pattern}' in {target}"),
    ("du", ["-sh /bin", "-sh /etc", "-sh /home", "-sb /bin"],
     "Calculate size of {target} in {params}"),
    ("df", ["-h", "-h /", "-h /tmp"],
     "Show disk usage {params}"),
    ("date", ["", "+%Y-%m-%d", "+%H:%M:%S"],
     "Print the current {params}"),
    ("pwd", [""],
     "Print the current working directory"),
    ("whoami", [""],
     "Print the current user name"),
    ("sort", ["/etc/passwd", "-r /etc/passwd"],
     "Sort {target}"),
    ("uniq", ["/etc/shells"],
     "Show unique lines in {target}"),
]

# Task descriptions for commands with no natural "params" substitution
TASK_TEMPLATES: dict[str, list[str]] = {
    "ls": [
        "List files{}",
        "List files with details{}",
        "Show directory contents{}",
        "List files sorted by {}",
    ],
    "echo": [
        "Print a message",
        "Create output saying '{}'",
    ],
    "mkdir": [
        "Create a directory",
        "Make a new folder called '{}'",
    ],
    "touch": [
        "Create an empty file",
        "Create a file called '{}'",
    ],
    "cat": [
        "View a file",
        "Display contents of {}",
    ],
    "wc": [
        "Count lines in {}",
        "Count {} in {}",
        "Analyze file {}",
    ],
    "head": [
        "View the beginning of {}",
        "Show first lines of {}",
    ],
    "tail": [
        "View the end of {}",
        "Show last lines of {}",
    ],
    "find": [
        "Find files",
        "Search for files matching a pattern",
        "Locate {}",
    ],
    "grep": [
        "Search for text in files",
        "Find lines containing '{}'",
    ],
    "du": [
        "Check disk usage",
        "Calculate directory size",
    ],
    "df": [
        "Check disk space",
        "Show filesystem usage",
    ],
    "date": [
        "Show the current date",
        "Print today's date",
        "Display the current time",
    ],
    "sort": [
        "Sort file contents",
        "Display sorted file",
    ],
}


def generate_random_param() -> tuple[str, str, str]:
    """Generate (command, params, task_description)."""
    cmd, params_list, _ = random.choice(COMMANDS)

    if cmd == "ls" and random.random() < 0.3:
        # Generate random ls dir target
        targets = [".", "/tmp", "/home", "/etc", "/var/log"]
        target = random.choice(targets)
        param = f"-la {target}" if random.random() < 0.5 else f"-l {target}"
        task = f"List files in {target} with details"
        return (cmd, param, task)

    if params_list:
        param = random.choice(params_list)
    else:
        param = ""

    # Generate task description
    templates = TASK_TEMPLATES.get(cmd, ["Execute {} with {}"])
    template = random.choice(templates)

    # Fill template — handle variable number of {} placeholders
    if "{}" in template and param:
        n_placeholders = template.count("{}")
        if n_placeholders == 1:
            task = template.format(param)
        elif n_placeholders >= 2:
            parts = param.split()
            # Pad with enough parts for the template
            while len(parts) < n_placeholders:
                parts.append(parts[-1] if parts else param)
            task = template.format(*parts[:n_placeholders])
        else:
            task = template
    else:
        task = template

    # Clean up
    task = re.sub(r'\s+', ' ', task).strip()

    return (cmd, param, task)


def validate_command(cmd: str, params: str) -> bool:
    """Quick validation that a command is at least syntactically valid."""
    full = f"{cmd} {params}".strip()
    # Check for dangerous commands
    dangerous = ["rm -rf", "mkfs", "dd if=", "> /dev/sd", ":(){ :|:& };:"]
    if any(d in full for d in dangerous):
        return False
    # Basic length sanity
    if len(full) > 200:
        return False
    return True


def generate_samples(count: int) -> list[dict[str, str]]:
    """Generate N random command samples."""
    samples = []
    seen = set()

    for _ in range(count * 3):  # Allow 3x attempts
        if len(samples) >= count:
            break

        cmd, params, task = generate_random_param()
        full_cmd = f"{cmd} {params}".strip()

        # Dedup
        key = full_cmd
        if key in seen:
            continue
        seen.add(key)

        if not validate_command(cmd, params):
            continue

        # Build input with random state
        cwds = ["/home/agent_user/workspace", "/home/agent_user", "/tmp"]
        file_counts = [0, 1, 2, 3, 5]
        cwd = random.choice(cwds)
        n_files = random.choice(file_counts)
        state = f"[cwd:{cwd}] [files:{n_files}]"

        # Pick a random thought template
        thoughts = [
            f"I need to {task.lower().strip('.')}. I can use the `{cmd}` command.",
            f"The task is to {task.lower().strip('.')}. Let me use `{cmd}` for this.",
            f"To accomplish this, I'll run `{full_cmd}`.",
            f"Let me think about this. {task}. The `{cmd}` command is the right tool.",
        ]
        thought = random.choice(thoughts)

        # Build CoT target
        target = f"<thought>{thought}</thought>\n<bash>{full_cmd}</bash>"

        samples.append({
            "input": f"Terminal.\n{state}\n{task}\n> ",
            "target": target,
            "command": full_cmd,
            "task": task,
        })

    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=str, default="data/param_data.jsonl")
    parser.add_argument("--validate", action="store_true",
                        help="validate generated commands against real bash")
    args = parser.parse_args()

    if args.validate:
        # Quick syntax check using bash -n
        samples = generate_samples(20)
        for s in samples:
            cmd = s["command"]
            r = subprocess.run(
                ["bash", "-n", "-c", cmd],
                capture_output=True, text=True, timeout=5
            )
            ok = "✅" if r.returncode == 0 else "❌"
            print(f"  {ok} {cmd}")
            if r.returncode != 0:
                print(f"     {r.stderr.strip()}")
        return

    samples = generate_samples(args.count)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(args.output, "w") as f:
        for s in samples:
            f.write(json.dumps({"input": s["input"], "target": s["target"]}, ensure_ascii=False) + "\n")

    print(f"Generated {len(samples)} parameter-randomized samples")
    print(f"Saved to: {args.output}")
    print(f"\nSample:")
    print(f"  input:  {samples[0]['input'][:80]}...")
    print(f"  target: {samples[0]['target'][:150]}...")


if __name__ == "__main__":
    main()
