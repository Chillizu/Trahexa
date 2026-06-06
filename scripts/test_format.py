"""Quick test: does the model output bash tags consistently?"""
import torch, re, sys
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(base, "checkpoints/deepseek-sft-v2/epoch-25")
tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)

tests = [
    "List all files",
    "Create hello.txt",
    "Count lines in /etc/passwd",
    "Check disk usage",
    "Show date",
    "Search root in /etc/passwd",
    "Create directory mydata",
]

bash_ok = 0
for task in tests:
    prompt = f"Terminal.\n[cwd:/home] [files:0]\n{task}\n> "
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    m = re.search(r"<bash>(.*?)</bash>", resp)
    cmd = m.group(1).strip() if m else "(none)"
    if m: bash_ok += 1
    print(f"  {'OK' if m else 'NO'} {cmd}")

print(f"\nFormat: {bash_ok}/{len(tests)} = {bash_ok/len(tests)*100:.0f}%")
