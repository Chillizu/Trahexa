"""Test different prompt formats for Base SFT model"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "models/Qwen2.5-1.5B-Base/Qwen/Qwen2___5-1___5B",
    trust_remote_code=True, torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(base, "checkpoints/base-sft-300-v1/best")
tok = AutoTokenizer.from_pretrained(
    "models/Qwen2.5-1.5B-Base/Qwen/Qwen2___5-1___5B",
    trust_remote_code=True
)

prompts = [
    "Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\nlist files in current directory\n> ",
    "Terminal.\n[cwd:/home] [files:0]\nlist files\n> ",
    "Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\nexplore the sandbox\n> ",
    "Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\ncheck disk usage\n> ",
]

for p in prompts:
    enc = tok(p, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=30, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    has_bash = "<bash>" in resp
    print(f"{'OK' if has_bash else 'NO'} | {p[:50]}...")
    print(f"     {resp.strip()[:80]}")
