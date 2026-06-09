"""Test epoch-11 base model"""
import torch, re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "models/Qwen2.5-1.5B-Base/Qwen/Qwen2___5-1___5B",
    trust_remote_code=True, torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(base, "checkpoints/base-ultimate-v1/epoch-11")
tok = AutoTokenizer.from_pretrained(
    "models/Qwen2.5-1.5B-Base/Qwen/Qwen2___5-1___5B",
    trust_remote_code=True
)

for task in ["list files", "check disk", "create dir", "count lines", "show date", "find txt files"]:
    p = f"Terminal.\n[cwd:/home] [files:0]\n{task}\n> "
    enc = tok(p, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7)
    r = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    bash = re.search(r"<bash>(.*?)</bash>", r)
    print(f"{'OK' if bash else 'NO'} {task}: {bash.group(1).strip() if bash else '(none)'}")
