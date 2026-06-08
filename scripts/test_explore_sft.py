"""Test: does the model think during exploration?"""
import torch, re
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(base, "checkpoints/deepseek-explore-v1/final")
tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)

tests = [
    ("看看这里有什么", "探索"),
    ("找找这里有没有配置文件", "探索"),
    ("学习一下 ls 命令的用法", "探索"),
    ("看看这个文件里写了什么", "探索"),
    ("还有什么有趣的东西吗", "探索"),
    ("创建 hello.txt", "普通"),
    ("统计 /etc/passwd 的行数", "普通"),
    ("查看磁盘使用情况", "普通"),
]

think_ok = 0
bash_ok = 0
for task, tag in tests:
    prompt = f"Terminal.\n[cwd:/home] [files:0]\n{task}\n> "
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    
    has_thought = "<thought>" in resp
    has_bash = "<bash>" in resp
    thought = re.search(r"<thought>(.*?)</thought>", resp, re.DOTALL)
    cmd = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
    
    thought_text = thought.group(1)[:60] if thought else ""
    cmd_text = cmd.group(1).strip() if cmd else "(none)"
    
    if has_thought: think_ok += 1
    if has_bash: bash_ok += 1
    
    t = "THK" if has_thought else "--"
    b = "CMD" if has_bash else "--"
    print(f"[{tag}] [{t}] [{b}] {task}")
    print(f"       thought: {thought_text}")
    print(f"       command: {cmd_text}")
    print()

n = len(tests)
print(f"Thoughts: {think_ok}/{n} = {think_ok/n*100:.0f}%")
print(f"Commands: {bash_ok}/{n} = {bash_ok/n*100:.0f}%")
