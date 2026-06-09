"""Test Base GRPO checkpoint"""
import json, torch, re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

with open("checkpoints/base-curious-v4/best/adapter_config.json") as f:
    base_path = json.load(f).get("base_model_name_or_path", "models/deepseek-local")

base = AutoModelForCausalLM.from_pretrained(base_path, trust_remote_code=True, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(base, "checkpoints/base-curious-v4/best")
tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

tests = ["list files", "check disk", "create directory mydata", "count lines in /etc/passwd", "show date"]
for task in tests:
    p = f"Terminal.\n[cwd:/home] [files:0]\n{task}\n> "
    enc = tok(p, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7)
    r = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    bash = re.search(r"<bash>(.*?)</bash>", r)
    cmd = bash.group(1).strip() if bash else "(none)"
    print(f"{'OK' if bash else 'NO'} {task}: {cmd}")
