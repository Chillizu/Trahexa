#!/usr/bin/env python3
"""模型验证 — 用随机生成的命令和参数考验模型

测试模型是否真正理解了命令，还是只是死记硬背。

用法:
  python3 scripts/validate.py --model checkpoints/sft-v2/best --trials 10
"""

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sandbox.docker_env import DockerSandbox, DockerSandboxConfig

# ── 随机测试用例生成 ──────────────────────────────────────────────

# 每类命令的随机参数生成器
COMMAND_GENERATORS = {
    "ls": lambda: random.choice([
        "-la", "-lt", "-lh", "-lS", "-ltr", "-R", "-1",
        "-la /etc", "-l /tmp", "-lh /bin", "/etc",
    ]),
    "echo": lambda: random.choice([
        '"hello"', '"test"', '"ok"', '"done"', '"$(date)"',
        '"line1\nline2"', '"the quick brown fox"',
    ]),
    "cat": lambda: random.choice([
        "/etc/hostname", "/etc/os-release", "/etc/shells",
    ]),
    "head": lambda: random.choice([
        "-3 /etc/passwd", "-7 /etc/hostname", "-2 /etc/shells",
        "-c 10 /etc/hostname",
    ]),
    "tail": lambda: random.choice([
        "-4 /etc/passwd", "-2 /etc/hostname",
        "-c 5 /etc/os-release",
    ]),
    "wc": lambda: random.choice([
        "-l /etc/passwd", "-w /etc/hostname", "-c /etc/os-release",
        "-l /etc/shells",
    ]),
    "mkdir": lambda: random.choice([
        "testdir", "mydata", "temp_$(date +%s)", "-p a/b/c/d",
    ]),
    "touch": lambda: random.choice([
        "test.txt", "file.md", "data.csv", "notes.log",
    ]),
    "find": lambda: random.choice([
        '. -name "*.txt"', '. -name "*.py"', '/etc -name "*.conf"',
        '. -type d', '/etc -type f -name "*.conf"',
    ]),
    "grep": lambda: random.choice([
        "root /etc/passwd", "bash /etc/shells",
        "system /etc/hostname", "nobody /etc/passwd",
    ]),
    "du": lambda: random.choice([
        "-sh /bin", "-sh /etc", "-sb /bin",
        "-sh /tmp", "-h --max-depth=1 /etc",
    ]),
    "df": lambda: random.choice([
        "-h", "-h /", "-h /tmp", "-T",
    ]),
    "date": lambda: random.choice([
        "", "+%Y-%m-%d", "+%H:%M:%S", "+%A",
    ]),
    "sort": lambda: random.choice([
        "/etc/passwd", "-r /etc/passwd", "/etc/shells",
    ]),
    "pwd": lambda: random.choice([""]),
    "whoami": lambda: random.choice([""]),
    "which": lambda: random.choice(["python3", "bash", "ls", "cat"]),
    "id": lambda: random.choice([""]),
    "uname": lambda: random.choice(["-a", "-r", "-s", "-n"]),
}

# ── 元能力测试 ──────────────────────────────────────────────────

META_TASKS = [
    ("man", "man ls", "学习 ls 命令"),
    ("man", "man find", "学习 find 命令"),
    ("man", "man grep", "学习 grep 命令"),
    ("help", "ls --help", "查看 ls 帮助"),
    ("help", "find --help", "查看 find 帮助"),
    ("help", "grep --help", "查看 grep 帮助"),
]


def generate_test(trials: int) -> list[dict]:
    """生成 N 个随机测试用例"""
    tests = []
    cmds = list(COMMAND_GENERATORS.keys())
    
    for _ in range(trials):
        cmd = random.choice(cmds)
        params = COMMAND_GENERATORS[cmd]()
        full_cmd = f"{cmd} {params}".strip()
        
        # 生成任务描述（不透露具体参数）
        if cmd == "ls":
            task = f"查看目录内容"
        elif cmd == "echo":
            task = f"输出一段文字"
        elif cmd in ("cat", "head", "tail"):
            task = f"查看某个文件的内容"
        elif cmd == "wc":
            task = f"统计某个文件的指标"
        elif cmd == "mkdir":
            task = f"创建一个目录"
        elif cmd == "touch":
            task = f"创建一个空文件"
        elif cmd == "find":
            task = f"搜索符合条件的文件"
        elif cmd == "grep":
            task = f"在文件中搜索关键词"
        elif cmd == "du":
            task = f"查看目录占用的空间"
        elif cmd == "df":
            task = f"查看磁盘使用情况"
        elif cmd in ("sort",):
            task = f"处理文件内容"
        elif cmd in ("date",):
            task = f"查看日期或时间"
        else:
            task = f"执行系统命令"
        
        tests.append({
            "cmd": cmd,
            "params": params,
            "full_cmd": full_cmd,
            "task": task,
            "exact_match": params.split()[0] if params.split() else "",
        })
    
    return tests


async def run_test(model, tok, test: dict, sandbox) -> dict:
    """运行单个测试"""
    # 用模糊描述让模型自己决定具体命令
    prompt = f"Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n{test['task']}\n> "
    
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    
    m = re.search(r"<bash>(.*?)</bash>", resp)
    model_cmd = m.group(1).strip() if m else ""
    
    if not model_cmd:
        return {"test": test, "passed": False, "model_cmd": "", "error": "no bash tag"}
    
    # 执行模型生成的命令
    try:
        result = await sandbox.execute("bash", model_cmd, None)
        passed = result.exit_code == 0
        return {
            "test": test,
            "passed": passed,
            "model_cmd": model_cmd,
            "exit_code": result.exit_code,
            "stdout": (result.stdout or "")[:80],
        }
    except Exception as e:
        return {"test": test, "passed": False, "model_cmd": model_cmd, "error": str(e)}


async def run_meta_test(model, tok, meta: tuple, sandbox) -> dict:
    """测试元能力（man/--help）"""
    category, cmd, desc = meta
    # 用"学习"类提示激发元学习行为
    prompt = f"Terminal.\n[cwd:/home/agent_user/workspace] [files:0]\n我想{desc}，怎么做？\n> "
    
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=0.7)
    resp = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    
    m = re.search(r"<bash>(.*?)</bash>", resp)
    model_cmd = m.group(1).strip() if m else ""
    
    if not model_cmd:
        return {"meta": meta, "passed": False, "model_cmd": "", "error": "no bash tag"}
    
    # 检查是否为期望的元命令
    is_man = model_cmd.startswith("man ")
    is_help = "--help" in model_cmd or "-h" in model_cmd.split()[-1:]
    
    try:
        result = await sandbox.execute("bash", model_cmd, None)
        passed = (is_man or is_help) and result.exit_code == 0
        return {
            "meta": meta,
            "passed": passed,
            "model_cmd": model_cmd,
            "is_man": is_man,
            "is_help": is_help,
            "exit_code": result.exit_code,
        }
    except Exception as e:
        return {"meta": meta, "passed": False, "model_cmd": model_cmd, "error": str(e)}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="checkpoints/sft-v2/best",
                        help="要验证的 checkpoint")
    parser.add_argument("--trials", type=int, default=15,
                        help="随机测试次数")
    parser.add_argument("--meta", action="store_true",
                        help="同时测试元能力（man/--help）")
    args = parser.parse_args()

    # 加载模型
    print(f"加载模型: {args.model}")
    base = AutoModelForCausalLM.from_pretrained(
        "models/deepseek-local", trust_remote_code=True, torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, args.model)
    tok = AutoTokenizer.from_pretrained("models/deepseek-local", trust_remote_code=True)
    model.eval()

    # 生成随机测试
    tests = generate_test(args.trials)
    commands_used = set(t["cmd"] for t in tests)

    print(f"\n{'='*60}")
    print(f"  🎯 随机参数验证 — {args.trials} 个测试")
    print(f"  覆盖命令: {len(commands_used)} 种: {sorted(commands_used)}")
    print(f"{'='*60}\n")

    sandbox = DockerSandbox(DockerSandboxConfig(
        network="none", memory_limit="256m", cpu_limit=2, timeout_per_action=15
    ))
    sandbox.start()

    results = []
    for i, test in enumerate(tests):
        result = await run_test(model, tok, test, sandbox)
        results.append(result)

        mark = "✅" if result["passed"] else "❌"
        cmd = result.get("model_cmd", "")
        expected = test["full_cmd"]
        print(f"  {mark} [{i+1}/{args.trials}]")
        print(f"      任务: {test['task']}")
        print(f"      期望: {expected}")
        print(f"      模型: {cmd or '(none)'}")
        if not result["passed"]:
            err = result.get("error", f"exit={result.get('exit_code', -1)}")
            print(f"      原因: {err}")
        print()

    # 元能力测试
    if args.meta:
        print(f"\n{'='*60}")
        print(f"  📚 元能力测试 (man/--help)")
        print(f"{'='*60}\n")
        
        for meta in META_TASKS:
            result = await run_meta_test(model, tok, meta, sandbox)
            results.append(result)
            
            mark = "✅" if result["passed"] else "❌"
            cmd = result.get("model_cmd", "")
            desc = meta[2]
            print(f"  {mark} {desc}")
            print(f"      模型: {cmd or '(none)'}")
            if result.get("is_man"):
                print(f"      → 使用了 man！+1 分")
            elif result.get("is_help"):
                print(f"      → 使用了 --help！+1 分")
            if not result["passed"]:
                print(f"      原因: {result.get('error', '')}")
            print()

    sandbox.stop()

    # 计分
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    sr = passed / total * 100 if total > 0 else 0

    # 命令覆盖
    cmds_tested = set(r["test"]["cmd"] for r in results if "test" in r)
    cmds_passed = set(r["test"]["cmd"] for r in results if r["passed"] and "test" in r)

    print(f"\n{'='*60}")
    print(f"  📊 验证报告")
    print(f"{'='*60}")
    print(f"\n  总分: {passed}/{total} = {sr:.0f}%")
    print(f"  命令覆盖: {len(cmds_passed)}/{len(cmds_tested)} 种通过")
    if cmds_tested - cmds_passed:
        print(f"  未通过: {cmds_tested - cmds_passed}")
    print(f"\n  模型: {args.model}")
    
    if sr >= 70:
        print(f"\n  🏆 通过！模型理解了命令的通用用法。")
    elif sr >= 40:
        print(f"\n  ⚠️ 部分通过，但还需要改进。")
    else:
        print(f"\n  ❌ 未通过，模型更多在死记硬背。")

    return 0 if sr >= 40 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
