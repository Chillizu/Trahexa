#!/usr/bin/env python3
"""自然交互循环 — 模型用自然语言思考，系统理解并执行

模型不再输出 XML 标签，而是自然地"想"和"说"。
系统通过语义理解来执行操作。
"""

import asyncio, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sandbox.docker_env import DockerSandbox, DockerSandboxConfig


# ── 自然语言 → 命令 映射 ─────────────────────────────────────
# 用关键词匹配理解模型意图（轻量、自然）

INTENT_MAP = [
    # 查看文件/目录
    (r"(list|show|view|what|see|look|dir|file|ls|目录|文件|有什么)", "ls -la"),
    (r"(read|cat|open|view|display|content|内容|查看|读)", "cat"),
    (r"(head|first|top|前|开头)", "head"),
    (r"(tail|last|end|bottom|后|结尾|末尾)", "tail"),
    # 统计
    (r"(count|how many|line|size|统计|多少|行数|大小)", "wc"),
    # 创建
    (r"(create|make|new|mkdir|touch|创建|新建)", "touch"),
    (r"(directory|folder|目录|文件夹)", "mkdir"),
    # 系统
    (r"(date|time|日期|时间|今天)", "date"),
    (r"(disk|space|storage|usage|磁盘|空间|存储)", "df -h"),
    (r"(size|du|大小|占用|多大)", "du"),
    (r"(system|kernel|version|uname|系统|内核|版本)", "uname -a"),
    (r"(who|user|login|whoami|用户|谁)", "whoami"),
    (r"(find|search|where|找|搜索|在哪)", "find"),
    (r"(grep|search|contain|搜索|包含|查找)", "grep"),
    # 学习/探索
    (r"(learn|man|help|how to|学|帮助|怎么)", "man"),
    (r"(explore|wander|browse|探索|逛逛|看看)", "ls -la"),
    (r"(write|echo|print|输出|打印|写)", "echo"),
]

# 无意图时的默认探索
DEFAULT_EXPLORE = ["ls -la", "pwd", "date", "whoami", "df -h"]


def detect_intent(text: str) -> str | None:
    """从自然语言中检测意图，返回命令"""
    text = text.lower()
    
    # 检测特定文件/目录
    file_match = re.findall(r"(?:/[\w./-]+)+", text)
    target = file_match[0] if file_match else ""
    
    for pattern, cmd in INTENT_MAP:
        if re.search(pattern, text):
            # 如果有文件路径，附加到命令
            if target and cmd in ("cat", "head", "tail", "wc", "ls", "grep"):
                # 检查 cat/ls 这种需要目标的命令
                if "{" in cmd:
                    return cmd.format(target)
                elif "%s" in cmd:
                    return cmd % target
                elif cmd in ("cat", "head", "tail"):
                    return f"{cmd} {target}"
                elif cmd == "ls -la":
                    return f"ls -la {target}" if target else "ls -la"
                elif cmd == "wc":
                    return f"wc -l {target}" if target else "wc -l /etc/hostname"
                return f"{cmd} {target}".strip()
            # 文件查找类
            if cmd == "find" and target:
                return f"find {target} -type f 2>/dev/null | head -5"
            if cmd == "grep" and target:
                return f"grep -r . {target} 2>/dev/null | head -5"
            return cmd
    
    # 检测是否是新的探索意图
    if any(w in text for w in ["好奇", "有趣", "interesting", "wonder", "what about", "看看", "探索"]):
        return None  # 让系统决定探索什么
    
    return None


def select_explore(history: list[str]) -> str:
    """选择一个没做过的探索动作"""
    explored = set()
    for h in history:
        for cmd in DEFAULT_EXPLORE + ["ls -la /etc", "ls -la /tmp", "ls -la /home", "cat /etc/hostname"]:
            if cmd in h:
                explored.add(cmd)
    
    for cmd in DEFAULT_EXPLORE + ["ls -la /etc", "ls -la /tmp", "ls -la /home", "cat /etc/hostname", "cat /etc/os-release"]:
        if cmd not in explored:
            return cmd
    return "ls -la"


SYSTEM_PROMPT = """You are in a Linux terminal. You are curious and explore freely.
Think naturally. When you want to do something, just say what you want to do.
You can read files, create things, check system info, or explore directories.
Be curious!"""


async def main():
    with open("checkpoints/base-ultimate-v1/epoch-11/adapter_config.json") as f:
        import json
        base_path = json.load(f).get("base_model_name_or_path")
    
    base = AutoModelForCausalLM.from_pretrained(base_path, trust_remote_code=True, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, "checkpoints/base-ultimate-v1/epoch-11")
    tok = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    
    s = DockerSandbox(DockerSandboxConfig(network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=15))
    s.start()
    
    # 埋一些神秘文件
    await s.execute("bash", 'echo "ipacel.cc" > /home/agent_user/workspace/message.txt', None)
    await s.execute("bash", 'echo "follow the white rabbit" > /home/agent_user/workspace/clue.txt', None)
    
    context = [SYSTEM_PROMPT, "你身处一个 Linux 沙箱中。周围有一些文件。"]
    explore_count = 0
    
    for cycle in range(20):
        state = s.get_state()
        state_str = f"[cwd:{state.cwd}] files:{len(state.files)}"
        
        # 构建包含连续思考的 prompt
        recent = "\n".join(context[-6:])
        prompt = f"{recent}\n\n{state_str}\n你在想什么？\n"
        
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.9)
        thought = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        # 清理输出中的标签
        thought_clean = thought.replace("<thought>", "").replace("</thought>", "").replace("<bash>", "").replace("</bash>", "")
        print(f"[{cycle+1:2d}] 🤔 {thought_clean[:100]}")
        
        # 检测意图
        cmd = detect_intent(thought_clean)
        
        if cmd:
            r = await s.execute("bash", cmd, None)
            ok = "✅" if r.exit_code == 0 else "❌"
            out_text = (r.stdout or "")[:80].strip()
            print(f"     {ok} {cmd}")
            if out_text:
                print(f"       {out_text}")
            context.append(f"> {cmd} → {out_text[:50]}")
            explore_count += 1
        else:
            # 如果没有明确意图，执行探索
            explore_cmd = select_explore(context)
            r = await s.execute("bash", explore_cmd, None)
            ok = "✅" if r.exit_code == 0 else "❌"
            out_text = (r.stdout or "")[:80].strip()
            print(f"     🔍 {ok} {explore_cmd}")
            if out_text:
                print(f"       {out_text}")
            context.append(f"探索: {explore_cmd} → {out_text[:50]}")
        
        context.append(f"[结果] {out_text[:60]}" if out_text else "[结果] 空")
        
        # 控制上下文长度
        if len(context) > 20:
            context = [SYSTEM_PROMPT] + context[-15:]
    
    s.stop()
    print(f"\n总探索行动: {explore_count}")

asyncio.run(main())
