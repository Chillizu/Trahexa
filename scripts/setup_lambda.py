#!/usr/bin/env python3
"""Setup script for Lambda Labs GPU training.

Usage (on Lambda Labs instance):
  git clone <repo>
  cd Folunar
  python3 scripts/setup_lambda.py
  python3 scripts/train_gpu.py --model Qwen/Qwen2.5-3B-Instruct \
    --sft-data data/terminal_sft_extended.jsonl \
    --output checkpoints/sft-grpo-3b-v1 \
    --fp16 --batch 16 --epochs 10 --grpo-steps 40
"""

import os
import subprocess
import sys


def run(cmd: str, check: bool = True):
    print(f"$ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if check and result.returncode != 0:
        sys.exit(result.returncode)
    return result


def main():
    print("=" * 60)
    print("  Lambda Labs GPU Setup")
    print("=" * 60)

    # Check GPU
    run("nvidia-smi")

    # Install dependencies
    print("\nInstalling dependencies...")
    run("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    run("pip install transformers accelerate peft datasets huggingface-hub pyyaml")
    run("pip install sentence-transformers chromadb")
    run("pip install docker pytest")

    # Download model (if not present)
    model_path = "models/Qwen2.5-3B-Instruct"
    if not os.path.exists(model_path):
        print(f"\nDownloading model to {model_path}...")
        run(f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct', local_dir='{model_path}', resume_download=True)\" ")

    print("\n" + "=" * 60)
    print("  Setup complete!")
    print("  Run: python3 scripts/train_gpu.py --help")
    print("=" * 60)


if __name__ == "__main__":
    main()
