#!/usr/bin/env python3
"""Quick evaluation script — load any checkpoint and evaluate holdout SR.

Usage:
  python3 scripts/eval_model.py --checkpoint checkpoints/sft-grpo-v7-best
  python3 scripts/eval_model.py --checkpoint checkpoints/sft-grpo-v7 --model-size 1.5B
"""

import argparse
import asyncio
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
from eval.task_evaluator import TaskEvaluator
from eval.task_types import load_tasks


def parse_action(resp: str) -> str:
    import re
    m = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"<action>bash\s+(.*?)</action>", resp, re.DOTALL)
    if m:
        return m.group(1).strip()
    for line in resp.split("\n"):
        line = line.strip()
        if line and not line.startswith("<"):
            return line
    return resp.strip()


async def evaluate_checkpoint(checkpoint_path: str, model_id: str, n_samples: int = 3):
    """Evaluate a checkpoint on holdout tasks."""
    print(f"\n{'='*60}")
    print(f"  Evaluating: {checkpoint_path}")
    print(f"  Base model: {model_id}")
    print(f"  Samples per task: {n_samples}")
    print(f"{'='*60}\n")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model on {device}...")

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        device_map="auto" if device == "cuda" else "cpu",
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    # Load adapter if checkpoint is an adapter
    if os.path.exists(os.path.join(checkpoint_path, "adapter_config.json")):
        print("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base, checkpoint_path)
    else:
        # Full model or merged checkpoint
        model = base

    model.eval()

    # Load tasks
    train_tasks, holdout_tasks = load_tasks("config/phase1_tasks.yaml")
    print(f"Tasks: {len(train_tasks)} train, {len(holdout_tasks)} holdout\n")

    # Evaluate
    successes = 0
    total = 0

    for task in holdout_tasks:
        task_ok = 0
        for trial in range(n_samples):
            sandbox = DockerSandbox(DockerSandboxConfig(
                network="none", memory_limit="256m", cpu_limit=2,
            ))
            sandbox.start()

            evaluator = TaskEvaluator(sandbox)
            state = sandbox.get_state()
            obs = f"[cwd:{state.cwd}] [files:{len(state.files)}]\n{task.description}\n> "
            history = [obs]
            passed = False

            for si in range(task.max_steps):
                text = "Terminal.\n" + "\n".join(history[-4:])
                enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
                if device != "cpu":
                    enc = {k: v.to(device) for k, v in enc.items()}

                with torch.no_grad():
                    out = model.generate(
                        **enc, max_new_tokens=40, do_sample=True,
                        temperature=0.7, top_p=0.95,
                        pad_token_id=tok.eos_token_id,
                    )
                resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                cmd = parse_action(resp)
                if not cmd:
                    break

                try:
                    result = await sandbox.execute("bash", cmd, None)
                except Exception:
                    break

                fb = f"> {cmd}\n[exit={result.exit_code}] {result.stdout[:60]}"
                history.append(fb)

                if evaluator.verify(task).passed:
                    passed = True
                    break

            if passed:
                task_ok += 1
            total += 1
            sandbox.stop()

        ok_mark = "✓" if task_ok > 0 else "✗"
        print(f"  {ok_mark} {task.description[:50]}: {task_ok}/{n_samples}")
        successes += task_ok

    sr = successes / total if total > 0 else 0.0
    print(f"\n{'='*60}")
    print(f"  Holdout SR: {sr:.1%} ({successes}/{total})")
    print(f"{'='*60}")
    return sr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model-id", type=str, default="models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    sr = asyncio.run(evaluate_checkpoint(args.checkpoint, args.model_id, args.samples))
    return 0 if sr > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
