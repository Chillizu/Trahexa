#!/usr/bin/env python3
"""Phase 1.5 — CPU-local training script.

Adapted from train_gpu.py — removes CUDA dependency, optimized for CPU.
Performs LoRA SFT on student model, then evaluates holdout.

Usage:
  python3 scripts/train_local.py \
    --model models/deepseek-local \
    --data data/merged_train.jsonl \
    --output checkpoints/student-v1 \
    --epochs 10 --lr 1e-4 --batch 2

Depends on: pip install transformers peft accelerate datasets pyyaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Dataset ────────────────────────────────────────────────────────

class SFTDataset(Dataset):
    """JSONL dataset: {"input": ..., "target": ...}"""

    def __init__(self, path: str, tokenizer, max_length: int = 256):
        self.examples = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                text = f"{d['input']}{d['target']}"
                self.examples.append(text)
        self.tokenizer = tokenizer
        self.max_length = max_length
        print(f"  Loaded {len(self.examples)} examples from {path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text = self.examples[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return {k: torch.tensor(v) for k, v in enc.items()}


# ── Holdout evaluation ─────────────────────────────────────────────

def parse_action(resp: str) -> str:
    """Extract bash command from model output."""
    import re
    m = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
    if m:
        return m.group(1).strip()
    for line in resp.split("\n"):
        line = line.strip()
        if line and not line.startswith("<"):
            return line
    return resp.strip()


async def evaluate_holdout(model, tokenizer, tasks: list[dict], device: str) -> float:
    """Evaluate on holdout tasks. Returns success rate."""
    from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
    from eval.task_evaluator import TaskEvaluator

    successes = 0
    for task in tasks[:5]:  # First 5 for quick eval
        try:
            sandbox = DockerSandbox(DockerSandboxConfig(
                network="none", memory_limit="256m", cpu_limit=2,
            ))
            sandbox.start()
        except Exception:
            continue

        state = sandbox.get_state()
        obs = f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]\n{task['description']}\n> "
        history = [obs]
        passed = False

        for _ in range(task.get("max_steps", 10)):
            text = "\n".join(history[-4:])
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)

            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=64, do_sample=True,
                    temperature=0.7, top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id,
                )
            resp = tokenizer.decode(
                out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            cmd = parse_action(resp)
            if not cmd:
                break

            try:
                result = await sandbox.execute("bash", cmd, None)
            except Exception:
                break

            fb = f"> {cmd}\n[exit={result.exit_code}]"
            history.append(fb)
            if result.exit_code == 0:
                passed = True
                break

        if passed:
            successes += 1
        sandbox.stop()

    return successes / max(len(tasks[:5]), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/deepseek-local")
    parser.add_argument("--data", type=str, default="data/merged_train.jsonl")
    parser.add_argument("--output", type=str, default="checkpoints/student-v1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=2, help="per-device batch size")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=2, help="eval every N epochs")
    parser.add_argument("--holdout-tasks", type=str, default="config/phase1_tasks.yaml")
    args = parser.parse_args()

    device = "cpu"
    print(f"\n{'='*60}")
    print(f"  CPU Local Training — {args.model}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}, Batch: {args.batch}, LoRA r={args.lora_r}")
    print(f"  Device: {device.upper()}")
    print(f"{'='*60}\n")

    # Load model
    print("Loading model...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    print(f"  Loaded in {time.time()-t0:.1f}s")
    print(f"  Parameters: {model.num_parameters():,}")

    # Apply LoRA
    print(f"\nApplying LoRA (r={args.lora_r})...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load data
    print(f"\nLoading data: {args.data}")
    dataset = SFTDataset(args.data, tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # Load holdout tasks
    holdout_tasks = []
    try:
        import yaml
        with open(args.holdout_tasks) as f:
            cfg = yaml.safe_load(f)
        holdout_tasks = cfg.get("holdout_tasks", [])
        print(f"Holdout tasks: {len(holdout_tasks)}")
    except Exception as e:
        print(f"Warning: Could not load holdout tasks: {e}")

    # ── Training loop ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Training: {args.epochs} epochs")
    print(f"  Total steps: {total_steps}")
    print(f"{'='*60}\n")

    model.train()
    global_step = 0
    best_holdout = 0.0
    epoch_times = []

    for epoch in range(args.epochs):
        t0 = time.time()
        epoch_loss = 0.0
        n_batches = 0

        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_time = time.time() - t0
        epoch_times.append(epoch_time)
        remaining = sum(epoch_times) / len(epoch_times) * (args.epochs - epoch - 1)

        print(f"  Epoch {epoch+1:2d}/{args.epochs} | "
              f"loss: {avg_loss:.4f} | "
              f"{epoch_time:.0f}s | "
              f"~{remaining/60:.0f}min remaining")

        # Save checkpoint
        epoch_dir = os.path.join(args.output, f"epoch-{epoch+1}")
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)

        # Evaluate holdout
        if (epoch + 1) % args.eval_every == 0 and holdout_tasks:
            print(f"  Evaluating holdout...")
            try:
                model.eval()
                sr = asyncio.run(evaluate_holdout(
                    model, tokenizer, holdout_tasks, device
                ))
                model.train()
                print(f"  Holdout SR: {sr:.1%}")
                if sr > best_holdout:
                    best_holdout = sr
                    best_dir = os.path.join(args.output, "best")
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    print(f"  → New best! Saved to {best_dir}")
            except Exception as e:
                print(f"  ⚠️  Eval failed: {e}")

    # Final save
    final_dir = os.path.join(args.output, "final")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    total_time = sum(epoch_times)
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Total time: {total_time/60:.1f} min")
    print(f"  Best holdout SR: {best_holdout:.1%}")
    print(f"  Checkpoint: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
