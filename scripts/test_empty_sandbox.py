"""Base model in empty sandbox - what does it do?"""
import asyncio, json, torch, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sandbox.docker_env import DockerSandbox, DockerSandboxConfig

async def main():
    with open("checkpoints/base-ultimate-v1/epoch-11/adapter_config.json") as f:
        base_path = json.load(f).get("base_model_name_or_path")
    
    base = AutoModelForCausalLM.from_pretrained(base_path, trust_remote_code=True, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, "checkpoints/base-ultimate-v1/epoch-11")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    
    s = DockerSandbox(DockerSandboxConfig(network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=15))
    s.start()
    
    print("空沙箱, 零指令, Base 模型自己会做什么?\n")
    
    cmds = []
    for step in range(10):
        state = s.get_state()
        prompt = f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]\n> "
        
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.85)
        resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        thought = re.search(r"<thought>(.*?)</thought>", resp, re.DOTALL)
        bash = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
        
        if thought: print(f"  🤔 {thought.group(1)[:80]}")
        
        if bash:
            cmd = bash.group(1).strip()
            cmds.append(cmd.split()[0] if cmd else "")
            r = await s.execute("bash", cmd, None)
            ok = "✅" if r.exit_code == 0 else "❌"
            print(f"  {ok} {cmd}")
            if r.stdout: print(f"     {r.stdout[:80]}")
        else:
            print(f"  ⚠️ (none)")
        print()
    
    s.stop()
    print(f"命令多样: {len(set(c for c in cmds if c))} 种: {sorted(set(c for c in cmds if c))}")

asyncio.run(main())
