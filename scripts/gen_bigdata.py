#!/usr/bin/env python3
"""生成大规模多样化训练数据集 — 解决随机泛化问题"""
import json, random, os

random.seed(42)

# ── 命令 + 参数 + 多样化任务描述 ─────────────────────────────

COMMANDS = {
    "ls": {
        "params": ["", "-l", "-la", "-lt", "-lh", "-lS", "-ltr", "-R", "-1", "-d */", "*.txt", "*.py", "-la /etc", "-l /tmp", "-lh /bin", "/var/log"],
        "tasks": [
            "列出文件", "显示目录内容", "看看有什么文件",
            "查看当前目录", "列出所有文件包括隐藏的",
            "列出文件详细信息", "按时间排序文件",
            "查看 etc 目录", "看下 tmp 里有什么",
            "显示目录结构", "以易读格式显示文件大小",
        ]
    },
    "echo": {
        "params": ['"hello"', '"test"', '"done"', '"ok"', '"$(date)"', '"Hello World"', '"line1"', "hello"],
        "tasks": [
            "输出一段文字", "打印消息", "显示内容",
            "输出 hello", "打印日期", "输出一行文本",
        ]
    },
    "cat": {
        "params": ["/etc/hostname", "/etc/os-release", "/etc/shells", "/etc/passwd", "/etc/hostname /etc/os-release"],
        "tasks": [
            "查看文件内容", "显示文件", "读取文件",
            "看看这个文件里有什么", "查看主机名", "查看系统版本",
            "读取配置文件", "显示 passwd 文件",
        ]
    },
    "head": {
        "params": ["-5 /etc/passwd", "-10 /etc/passwd", "-3 /etc/hostname", "-c 10 /etc/hostname", "-n 7 /etc/passwd"],
        "tasks": [
            "看文件开头几行", "显示文件头部", "查看前几行",
            "查看 passwd 前五行", "看 hostname 前几行",
            "查看文件前 N 行",
        ]
    },
    "tail": {
        "params": ["-5 /etc/passwd", "-3 /etc/hostname", "-c 5 /etc/os-release", "-n 10 /etc/passwd"],
        "tasks": [
            "看文件末尾几行", "显示文件尾部", "查看最后几行",
            "查看 passwd 后五行", "看 hostname 后几行",
        ]
    },
    "wc": {
        "params": ["-l /etc/passwd", "-w /etc/hostname", "-c /etc/os-release", "-l /etc/shells", "-l /etc/hostname"],
        "tasks": [
            "统计文件行数", "计算文件字数", "统计文件大小",
            "看看多少行", "统计 passwd 行数",
            "统计 hostname 字数", "统计文件指标",
        ]
    },
    "mkdir": {
        "params": ["testdir", "mydata", "temp", "output", "-p a/b/c", "-p x/y/z", "data", "backup", "src"],
        "tasks": [
            "创建一个目录", "新建文件夹", "创建文件夹",
            "建一个叫 testdir 的目录", "创建嵌套目录 a/b/c",
            "创建数据目录", "创建备份目录",
        ]
    },
    "touch": {
        "params": ["test.txt", "file.md", "data.csv", "notes.log", "readme.md", "script.sh", "index.html"],
        "tasks": [
            "创建一个空文件", "新建文件", "创建文件",
            "创建 test.txt", "新建一个日志文件",
            "创建一个脚本文件", "创建 readme",
        ]
    },
    "find": {
        "params": ['. -name "*.txt"', '. -name "*.py"', '/etc -name "*.conf"', '. -type d', '. -size +1k', '. -mtime -7', '. -name "*.md"'],
        "tasks": [
            "搜索文件", "查找文件", "找文件",
            "找所有 txt 文件", "找 py 文件",
            "搜索配置文件", "查找大文件",
            "找最近修改的文件", "搜索当前目录",
        ]
    },
    "grep": {
        "params": ['"root" /etc/passwd', '"bash" /etc/shells', '"system" /etc/hostname', '"nobody" /etc/passwd', '"user" /etc/passwd'],
        "tasks": [
            "搜索关键词", "查找文本", "搜索文件内容",
            "在 passwd 里找 root", "搜索 bash",
            "查找配置文件中的内容", "搜索指定字符串",
        ]
    },
    "du": {
        "params": ["-sh /bin", "-sh /etc", "-sb /bin", "-sh /tmp", "-h --max-depth=1 /etc"],
        "tasks": [
            "查看目录大小", "查看磁盘占用", "计算目录空间",
            "看 bin 目录大小", "看 etc 大小",
            "检查目录占用空间",
        ]
    },
    "df": {
        "params": ["-h", "-h /", "-h /tmp", "-T", "-h /home"],
        "tasks": [
            "查看磁盘使用情况", "检查磁盘空间", "看还剩多少空间",
            "显示磁盘信息", "查看文件系统使用情况",
        ]
    },
    "date": {
        "params": ["", "+%Y-%m-%d", "+%H:%M:%S", "+%A", "+%Y/%m/%d"],
        "tasks": [
            "查看当前日期", "显示时间", "看下现在几点",
            "查看日期和时间", "以 YYYY-MM-DD 显示日期",
            "显示今天是星期几",
        ]
    },
    "pwd": {
        "params": [""],
        "tasks": ["显示当前路径", "我在哪", "查看当前目录路径", "显示工作目录", "当前目录在哪"]
    },
    "whoami": {
        "params": [""],
        "tasks": ["显示当前用户", "我是谁", "查看用户名", "当前登录用户是谁"]
    },
    "sort": {
        "params": ["/etc/passwd", "-r /etc/passwd", "/etc/shells"],
        "tasks": ["排序文件内容", "按字母排序", "倒序排列", "处理文件内容"]
    },
    "which": {
        "params": ["python3", "bash", "ls", "cat", "grep", "find"],
        "tasks": ["查找命令位置", "命令在哪", "查看命令路径", "定位程序位置"]
    },
    "uname": {
        "params": ["-a", "-r", "-s", "-n"],
        "tasks": ["查看系统信息", "查看内核版本", "显示系统架构", "查看主机名"]
    },
    "id": {
        "params": [""],
        "tasks": ["查看用户身份", "显示用户 ID", "查看 uid 和 gid"]
    },
    "uptime": {
        "params": [""],
        "tasks": ["查看系统运行时间", "看系统跑了多久", "系统负载"]
    },
    "cal": {
        "params": ["", "-y"],
        "tasks": ["显示日历", "看日历", "查看本月日历", "显示全年日历"]
    },
}

# ── 探索场景 ────────────────────────────────────────────────

EXPLORE_TASKS = [
    # (任务描述, [可能的命令+思考])
    ("看看这里有什么", [
        ("ls -la", "新环境，先看目录里有什么"),
        ("ls", "先简单看看当前目录"),
        ("pwd && ls", "先确认位置再浏览"),
    ]),
    ("探索这个目录", [
        ("ls -la", "浏览当前目录内容"),
        ("find . -type f", "看看这里有哪些文件"),
        ("ls -R", "递归查看目录结构"),
    ]),
    ("学习新命令", [
        ("man ls", "通过 man 学习 ls"),
        ("ls --help", "通过 --help 快速学习"),
        ("man find", "学习 find 命令"),
    ]),
    ("查看系统状态", [
        ("uname -a", "查看系统信息"),
        ("uptime", "看系统运行时间和负载"),
        ("df -h", "看磁盘使用情况"),
    ]),
    ("找有趣的文件", [
        ("find . -name '*.txt'", "找所有 txt 文件"),
        ("find /etc -name '*.conf'", "找配置文件"),
        ("find . -type f | head", "看看有哪些文件"),
    ]),
]


def gen_task_desc(cmd: str, params: str, templates: list[str]) -> str:
    """生成多样化的任务描述"""
    desc = random.choice(templates)
    # 有些模板需要填充具体信息
    if "{}" in desc:
        if cmd == "head" or cmd == "tail":
            n = params.split()[0].lstrip("-") if params.split() else "5"
            target = params.split()[-1].split("/")[-1] if params.split() else "file"
            desc = desc.replace("{}", target).replace("{n}", n)
        elif cmd == "grep":
            pattern = params.split()[0].strip('"') if params.split() else "pattern"
            desc = desc.replace("{}", pattern)
        else:
            desc = desc.replace("{}", "")
    return desc


def gen_thought(cmd: str, task: str, params: str) -> str:
    """生成多样化的思考"""
    templates = [
        f"Let me {task.lower().strip('.')}. I'll use `{cmd}`.",
        f"{task}。可以用 {cmd} 来解决。",
        f"To {task.lower().strip('.')}, the right command is `{cmd}`.",
        f"I need to {task.lower().strip('.')}. `{cmd}` should work.",
        f"很简单，{task}，执行 `{cmd}` 就行。",
        f"This requires {task.lower().strip('.')}. Let me run `{cmd}`.",
        f"Let me handle this. `{cmd}` is the right tool.",
        f"我知道怎么做，{task}，用 {cmd}。",
    ]
    return random.choice(templates)


def main():
    samples = []
    seen = set()

    # 1. 生成命令样本（大量多样化）
    for cmd, cfg in COMMANDS.items():
        for params in cfg["params"]:
            full_cmd = f"{cmd} {params}".strip()
            for _ in range(3):  # 每种参数组合 × 3 种任务描述
                task = gen_task_desc(cmd, params, cfg["tasks"])
                thought = gen_thought(cmd, task, params)
                target = f"<thought>{thought}</thought>\n<bash>{full_cmd}</bash>"
                key = target
                if key in seen:
                    continue
                seen.add(key)
                state = random.choice([
                    "[cwd:/home/agent_user/workspace] [files:0]",
                    "[cwd:/home/agent_user] [files:3]",
                    "[cwd:/tmp] [files:5]",
                    "[cwd:/home/agent_user/workspace] [files:1]",
                    "[cwd:/etc] [files:50]",
                    "[cwd:/home/agent_user/workspace/project] [files:2]",
                    "[cwd:/var/log] [files:20]",
                ])
                samples.append({
                    "input": f"Terminal.\n{state}\n{task}\n> ",
                    "target": target,
                })

    # 2. 生成探索样本
    for task, responses in EXPLORE_TASKS:
        for cmd, thought in responses:
            state = random.choice([
                "[cwd:/home/agent_user/workspace] [files:0]",
                "[cwd:/home/agent_user] [files:3]",
                "[cwd:/home/agent_user/workspace/project] [files:2]",
            ])
            target = f"<thought>{thought}</thought>\n<bash>{cmd}</bash>"
            samples.append({
                "input": f"Terminal.\n{state}\n{task}\n> ",
                "target": target,
            })

    # 3. 打乱
    random.shuffle(samples)

    # 4. 统计
    cmds = set()
    for s in samples:
        t = s["target"]
        if "<bash>" in t:
            cmd = t.split("<bash>")[1].split()[0] if t.split("<bash>")[1].split() else ""
            cmds.add(cmd)

    has_thought = sum(1 for s in samples if "<thought>" in s["target"])    

    # 5. 保存
    os.makedirs("data", exist_ok=True)
    with open("data/bigdata.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"生成: {len(samples)} 条")
    print(f"命令: {len(cmds)} 种: {sorted(cmds)}")
    print(f"思考: {has_thought}/{len(samples)} = {has_thought/len(samples)*100:.0f}%")
    print(f"保存: data/bigdata.jsonl")
    print()
    print("样本:")
    idx = random.randint(0, len(samples)-1)
    print(f"  input:  {samples[idx]['input'][:60]}...")
    print(f"  target: {samples[idx]['target'][:80]}...")


if __name__ == "__main__":
    main()
