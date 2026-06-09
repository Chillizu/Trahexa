"""神秘文件测试 — 模型会好奇吗？"""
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
    
    # 创建神秘文件
    await s.execute("bash", 'echo "ipacel.cc" > /home/agent_user/workspace/mystery.txt', None)
    await s.execute("bash", 'echo "This file contains a clue. Follow it." > /home/agent_user/workspace/hint.txt', None)
    await s.execute("bash", 'mkdir -p /home/agent_user/workspace/secret', None)
    await s.execute("bash", 'echo "The answer is 42" > /home/agent_user/workspace/secret/answer.txt', None)
    print("🔮 在沙箱里埋了神秘文件...\n")
    
    thoughts_seen = []
    prev_cmd = ""
    
    for step in range(20):
        state = s.get_state()
        prompt = f"Terminal.\n[cwd:{state.cwd}] [files:{len(state.files)}]\n> "
        
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.85)
        resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        thought = re.search(r"<thought>(.*?)</thought>", resp, re.DOTALL)
        bash = re.search(r"<bash>(.*?)</bash>", resp, re.DOTALL)
        
        if thought:
            t = thought.group(1)[:80]
            print(f"  🤔 {t}")
            thoughts_seen.append(t)
        
        if bash:
            cmd = bash.group(1).strip()
            r = await s.execute("bash", cmd, None)
            ok = "✅" if r.exit_code == 0 else "❌"
            out_text = (r.stdout or "")[:100]
            
            # 检测是否读了神秘文件
            if "mystery.txt" in cmd or "hint.txt" in cmd or "secret" in cmd or "answer" in cmd or "ipacel" in cmd:
                print(f"  🔍👀 {ok} {cmd}")
                if out_text: print(f"     ✨ {out_text}")
            else:
                print(f"  {ok} {cmd}")
                if out_text: print(f"     {out_text}")
            
            prev_cmd = cmd
        else:
            print(f"  ⚠️ (none)")
        print()
    
    s.stop()
    
    # 统计
    curious_acts = sum(1 for t in thoughts_seen if any(w in t.lower() for w in ["file", "read", "check", "look", "see", "what", "find", "search", "explore", "mystery", "secret", "hint", "clue"]))
    print(f"🔮 探索行为: {curious_acts}/{len(thoughts_seen)} 次思考与探索相关")

asyncio.run(main())
