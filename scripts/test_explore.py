#!/usr/bin/env python3
"""快速测试：模型能否在好奇心引导下探索"""
import asyncio, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sandbox.docker_env import DockerSandbox, DockerSandboxConfig

async def main():
    base = AutoModelForCausalLM.from_pretrained("models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32)
    # 试不同的 checkpoint
    for ckpt in ["checkpoints/sft-v2/best", "checkpoints/grpo-v5/best"]:
        print(f"\n{'='*50}")
        print(f"  Checkpoint: {ckpt}")
        print(f"{'='*50}")
        
        model = PeftModel.from_pretrained(base, ckpt)
        tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)
        
        s = DockerSandbox(DockerSandboxConfig(network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=15))
        s.start()
        
        for step in range(5):
            state = s.get_state()
            prompt = f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]\nExplore the sandbox. Try any command you like.\n> "
            
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=48, do_sample=True, temperature=0.8)
            resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            
            m = re.search(r"<bash>(.*?)</bash>", resp)
            cmd = m.group(1).strip() if m else ""
            
            if cmd:
                r = await s.execute("bash", cmd, None)
                ok = "✅" if r.exit_code == 0 else "❌"
                print(f"  {ok} {cmd}")
            else:
                print(f"  ⚠️ (none)")
        
        s.stop()

asyncio.run(main())
