"""测试泛化能力 — 用随机参数 + 从未见过的任务描述"""
import torch, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(base, "checkpoints/deepseek-mega-v1/epoch-13")
tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)

# 使用从未出现在训练数据中的参数组合来测试
tests = [
    # 命令, 参数(随机), 任务描述(不直接的)
    ("ls -lS /usr", "按大小列出 /usr 的内容"),
    ("ls -ltr /home", "看 /home 目录的文件，按时间倒排"),
    ("echo $PATH", "查看环境变量 PATH"),
    ("cat /etc/issue", "看看系统版本信息"),
    ("head -15 /etc/group", "看 group 文件前 15 行"),
    ("tail -8 /etc/group", "看 group 文件后 8 行"),
    ("wc -l /etc/group", "统计 group 文件行数"),
    ("du -sh /usr", "看 /usr 目录多大"),
    ("df -h /var", "看 /var 分区的磁盘空间"),
    ("date +%s", "显示当前时间戳"),
    ("which python", "python 在哪"),
    ("find /usr -name '*.md'", "找 /usr 下的 markdown 文件"),
    ("grep -c root /etc/passwd", "统计 root 出现的次数"),
    ("mkdir -p test/sub/deep", "创建 test/sub/deep 目录"),
    ("ls /nonexistent", "看看一个不存在的目录"),
]

bash_ok = 0
think_ok = 0
print(f"{'测试':40s} {'思考':6s} {'命令':6s} {'结果':6s}")
print("-" * 60)

for expected, task in tests:
    prompt = f"Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n{task}\n> "
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    
    has_thought = "<thought>" in resp
    m = re.search(r"<bash>(.*?)</bash>", resp)
    cmd = m.group(1).strip() if m else ""
    
    if has_thought: think_ok += 1
    
    # 执行命令验证
    if cmd:
        import asyncio
        from sandbox.docker_env import DockerSandbox, DockerSandboxConfig
        async def test():
            s = DockerSandbox(DockerSandboxConfig(network="none", memory_limit="128m", cpu_limit=1, timeout_per_action=10))
            s.start()
            r = await s.execute("bash", cmd, None)
            s.stop()
            return r.exit_code
        try: ec = asyncio.run(test())
        except: ec = -1
        if ec == 0: bash_ok += 1
    else:
        ec = -1
    
    t = "THK" if has_thought else "--"
    b = "CMD" if cmd else "--"
    r = "OK" if ec == 0 else "NO"
    print(f"{task:40s} {t:6s} {b:6s} {r:6s}")
    if cmd: print(f"  {'':40s} {cmd}")

n = len(tests)
print(f"\n思考: {think_ok}/{n} = {think_ok/n*100:.0f}%")
print(f"命令: {bash_ok}/{n} = {bash_ok/n*100:.0f}%")
