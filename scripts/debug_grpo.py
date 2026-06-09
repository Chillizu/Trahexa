"""Debug GRPO: test model output with GRPO-style settings"""
import torch, re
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
tok.pad_token = tok.eos_token

print(f"Tokenizer: pad={tok.pad_token_id}, eos={tok.eos_token_id}")

prompt = "Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\nlist files\n> "
enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    out = model.generate(
        **enc, max_new_tokens=48, do_sample=True,
        temperature=0.8, top_p=0.95,
        pad_token_id=tok.eos_token_id,
    )
resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print(f"\nPrompt: {prompt}")
print(f"Output: {repr(resp)}")
print(f"Has bash: {'<bash>' in resp}")

m = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
if m:
    print(f"Command: {m.group(1).strip()}")
else:
    print("NO BASH FOUND - this explains the GRPO issue")
