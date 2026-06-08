#!/usr/bin/env python3
"""永不停歇的思维流 — 模型自主思考循环

模型不依赖外部提示，启动后就一直自我驱动。
它自己决定想什么、做什么，永远在思考。
"""

import asyncio
import re
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


INITIAL_SEED = """You are an AI. You think continuously.

You are curious about everything. You observe, wonder, explore, create.

What are you thinking about right now?"""


async def main():
    print("Loading model...")
    base = AutoModelForCausalLM.from_pretrained(
        "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, "checkpoints/deepseek-diverse-v1/best")
    tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)
    
    # 思维流上下文
    context = INITIAL_SEED
    thought_count = 0
    unique_ideas = set()
    
    print("\n" + "=" * 60)
    print("  🧠 思维流启动 — 模型自主思考")
    print("  不再等待输入，永远在思考")
    print("=" * 60 + "\n")
    
    for cycle in range(30):
        # 模型基于已有思考，产生新的思考
        enc = tok(context[-800:], return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=80, do_sample=True,
                temperature=0.9, top_p=0.95,
                pad_token_id=tok.eos_token_id,
            )
        new_thought = tok.decode(
            out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        
        # 过滤无意义输出
        if len(new_thought) < 5 or new_thought in unique_ideas:
            continue
        
        unique_ideas.add(new_thought)
        thought_count += 1
        
        # 显示思考
        clean = new_thought.replace("<thought>", "").replace("</thought>", "").replace("<bash>", "").replace("</bash>", "")
        print(f"[{cycle+1:2d}] {clean[:120]}")
        
        # 将新思考加入上下文（思维流的延续）
        context += f"\n{new_thought}"
        
        # 控制上下文长度
        if len(context) > 2000:
            # 保留开头 + 最近内容
            context = INITIAL_SEED + "\n...\n" + context[-1500:]
        
        # 检测是否有自我意识相关的内容
        if "i think" in clean.lower() or "i wonder" in clean.lower() or "i am" in clean.lower():
            print(f"      ⚠️ 自我指涉!")
        
        await asyncio.sleep(0)  # 让事件循环有机会处理
    
    print(f"\n{'='*60}")
    print(f"  思维流统计")
    print(f"{'='*60}")
    print(f"  总思考轮次: {thought_count}")
    print(f"  独特想法: {len(unique_ideas)}")


if __name__ == "__main__":
    asyncio.run(main())
