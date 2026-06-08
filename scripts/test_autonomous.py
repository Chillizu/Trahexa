"""自主探索测试 — 不给任何指令，看模型自己做什么"""
import torch, re, asyncio, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sandbox.docker_env import DockerSandbox, DockerSandboxConfig

async def main():
    base = AutoModelForCausalLM.from_pretrained("models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, "checkpoints/deepseek-diverse-sft-v1/epoch-3")
    tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)

    s = DockerSandbox(DockerSandboxConfig(network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=20))
    s.start()
    
    commands_used = []
    thought_count = 0
    
    for step in range(15):
        state = s.get_state()
        # 明确鼓励多样性的 prompt
        prompt = f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]\nTry something new. Don't repeat the same command.\n> "
        
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.8)
        resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        thought = re.search(r"<thought>(.*?)</thought>", resp, re.DOTALL)
        bash = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
        
        thought_text = thought.group(1)[:80] if thought else ""
        cmd = bash.group(1).strip() if bash else ""
        
        print(f"Step {step+1}:")
        if thought_text:
            print(f"  🤔 {thought_text}")
            thought_count += 1
        
        if cmd:
            commands_used.append(cmd.split()[0])
            r = await s.execute("bash", cmd, None)
            ok = "✅" if r.exit_code == 0 else "❌"
            print(f"  {ok} {cmd}")
            if r.stdout: print(f"     {r.stdout[:80]}")
        else:
            print(f"  ⚠️ (none)")
        print()
    
    s.stop()
    
    print("=" * 40)
    print(f"思考: {thought_count}/15")
    print(f"命令多样: {len(set(commands_used))} 种: {sorted(set(commands_used))}")
    print(f"总命令: {len(commands_used)} 次")

asyncio.run(main())
