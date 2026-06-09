#!/usr/bin/env python3
"""终极数据生成器 — 最大多样性。全都要。"""
import json, random, os

random.seed(42)

# ── 50+ 命令，每个带丰富参数和多样化任务描述 ─────────────────

# 结构: {命令: [(参数, [任务描述1, 任务描述2, ...]), ...]}
COMMANDS = {}

# ls — 文件列表
COMMANDS["ls"] = [
    ("", ["list files", "show directory content", "what's here"]),
    ("-l", ["list files with details", "show detailed file info", "long listing"]),
    ("-la", ["list all files including hidden", "show all files", "detailed listing with hidden"]),
    ("-lh", ["list files with human readable sizes", "show file sizes in KB/MB"]),
    ("-lt", ["list files sorted by time", "show recent files first"]),
    ("-lS", ["list files sorted by size", "show largest files first"]),
    ("-R", ["list files recursively", "show all files in subdirectories"]),
    ("/etc", ["list files in /etc", "what's in etc directory"]),
    ("/tmp", ["list files in /tmp", "show temp directory"]),
    ("*.py", ["find python files", "list py files only"]),
]

# echo — 输出
COMMANDS["echo"] = [
    ('"hello"', ["print hello", "display a message"]),
    ('"test"', ["print test", "output test text"]),
    ('"done"', ["print done", "show completion message"]),
    ('"$(date)"', ["print current date", "display date with echo"]),
    ('"Hello World"', ["print hello world", "display greeting"]),
    ('"ok"', ["print ok", "output confirmation"]),
]

# cat — 查看文件
COMMANDS["cat"] = [
    ("/etc/hostname", ["view hostname file", "show system hostname"]),
    ("/etc/os-release", ["view os release info", "check system version"]),
    ("/etc/shells", ["view available shells", "list shell types"]),
    ("/etc/passwd", ["view passwd file", "show user accounts"]),
]

# head — 文件头部
COMMANDS["head"] = [
    ("-5 /etc/passwd", ["view first 5 lines of passwd", "show passwd header"]),
    ("-10 /etc/passwd", ["show first 10 lines", "view passwd beginning"]),
    ("-3 /etc/hostname", ["view first 3 lines of hostname", "check hostname start"]),
    ("-c 10 /etc/hostname", ["view first 10 bytes", "show file beginning in bytes"]),
    ("-n 7 /etc/passwd", ["show first 7 lines", "view passwd top 7"]),
]

# tail — 文件尾部
COMMANDS["tail"] = [
    ("-5 /etc/passwd", ["view last 5 lines of passwd", "show passwd end"]),
    ("-3 /etc/hostname", ["view last 3 lines of hostname", "check hostname end"]),
    ("-c 5 /etc/os-release", ["view last 5 bytes", "show file end in bytes"]),
    ("-n 10 /etc/passwd", ["show last 10 lines", "view passwd bottom 10"]),
]

# wc — 统计
COMMANDS["wc"] = [
    ("-l /etc/passwd", ["count lines in passwd", "how many lines in passwd"]),
    ("-w /etc/hostname", ["count words in hostname", "word count for hostname"]),
    ("-c /etc/os-release", ["count bytes in os-release", "file size in bytes"]),
    ("-l /etc/shells", ["count lines in shells", "how many shells available"]),
    ("-l /etc/hostname", ["count lines in hostname", "line count hostname"]),
]

# mkdir — 创建目录
COMMANDS["mkdir"] = [
    ("testdir", ["create testdir directory", "make testdir folder"]),
    ("mydata", ["create mydata directory", "make a data folder"]),
    ("temp", ["create temp directory", "make a temp folder"]),
    ("output", ["create output directory", "make an output folder"]),
    ("-p a/b/c", ["create nested dirs a/b/c", "make parent directories"]),
    ("data", ["create data directory", "make data folder"]),
]

# touch — 创建空文件
COMMANDS["touch"] = [
    ("test.txt", ["create empty test.txt", "make test file"]),
    ("file.md", ["create empty file.md", "make markdown file"]),
    ("data.csv", ["create empty data.csv", "make csv file"]),
    ("notes.log", ["create empty notes.log", "make log file"]),
    ("readme.md", ["create readme.md", "make readme file"]),
]

# find — 搜索文件
COMMANDS["find"] = [
    ('. -name "*.txt"', ["find all txt files", "search for text files"]),
    ('. -name "*.py"', ["find all python files", "search for python files"]),
    ('/etc -name "*.conf"', ["find conf files in etc", "search config files"]),
    ('. -type d', ["find all directories", "search for folders"]),
    ('. -size +1k', ["find files larger than 1KB", "search for big files"]),
]

# grep — 文本搜索
COMMANDS["grep"] = [
    ('"root" /etc/passwd', ["search for root in passwd", "find root user"]),
    ('"bash" /etc/shells', ["search for bash in shells", "find bash shell"]),
    ('"system" /etc/hostname', ["search system in hostname", "find system string"]),
    ('"nobody" /etc/passwd', ["find nobody user", "search for nobody"]),
]

# du — 目录大小
COMMANDS["du"] = [
    ("-sh /bin", ["check bin directory size", "how big is bin"]),
    ("-sh /etc", ["check etc directory size", "how big is etc"]),
    ("-sh /tmp", ["check tmp directory size", "temp folder size"]),
    ("-h --max-depth=1 /etc", ["check etc subdirectory sizes", "disk usage in etc"]),
]

# df — 磁盘空间
COMMANDS["df"] = [
    ("-h", ["check disk space", "show disk usage"]),
    ("-h /", ["check root partition space", "disk space on root"]),
    ("-h /tmp", ["check tmp partition", "disk space on tmp"]),
    ("-T", ["show filesystem types", "disk info with types"]),
]

# date — 日期时间
COMMANDS["date"] = [
    ("", ["show current date", "display date"]),
    ('"+%Y-%m-%d"', ["show date in YYYY-MM-DD format", "display formatted date"]),
    ('"+%H:%M:%S"', ["show current time", "display time only"]),
    ('"+%A"', ["show day of week", "what day is it"]),
]

# uname — 系统信息
COMMANDS["uname"] = [
    ("-a", ["show all system info", "display full system information"]),
    ("-r", ["show kernel version", "display kernel release"]),
    ("-s", ["show kernel name", "display kernel name"]),
    ("-n", ["show network hostname", "display hostname"]),
]

# sort — 排序
COMMANDS["sort"] = [
    ("/etc/passwd", ["sort passwd file", "alphabetically sort passwd"]),
    ("-r /etc/passwd", ["reverse sort passwd", "sort passwd descending"]),
    ("/etc/shells", ["sort shells file", "sort available shells"]),
]

# which — 定位命令
COMMANDS["which"] = [
    ("python3", ["locate python3", "find python3 binary"]),
    ("bash", ["locate bash", "find bash binary"]),
    ("ls", ["locate ls", "find ls binary"]),
    ("cat", ["locate cat", "find cat binary"]),
    ("grep", ["locate grep", "find grep command"]),
]

# pwd, whoami, id, uptime — 基础系统命令
COMMANDS["pwd"] = [("", ["show current directory", "print working directory", "where am i"])]
COMMANDS["whoami"] = [("", ["show current user", "who is logged in", "display username"])]
COMMANDS["id"] = [("", ["show user id", "display uid and gid", "check user identity"])]
COMMANDS["uptime"] = [("", ["show system uptime", "how long has system been running", "check uptime"])]

# cal — 日历
COMMANDS["cal"] = [
    ("", ["show calendar", "display this month calendar"]),
    ("-y", ["show yearly calendar", "display full year calendar"]),
]

# cp — 复制
COMMANDS["cp"] = [
    ("/etc/hostname .", ["copy hostname to current dir", "copy hostname file here"]),
    ("/etc/hostname /tmp/", ["copy hostname to tmp", "backup hostname to tmp"]),
]

# mv — 移动/重命名
COMMANDS["mv"] = [
    ("old.txt new.txt", ["rename old.txt to new.txt", "move old.txt to new.txt"]),
    ("file.txt /tmp/", ["move file.txt to tmp", "move file to temp dir"]),
]

# chmod — 权限
COMMANDS["chmod"] = [
    ("+x script.sh", ["make script.sh executable", "add execute permission"]),
    ("644 file.txt", ["set file.txt to 644", "change file permissions"]),
]

# ps — 进程
COMMANDS["ps"] = [
    ("aux", ["show all processes", "display running processes"]),
]

# 探索场景
EXPLORE_SCENARIOS = [
    ("explore the environment", [("ls -la", "list everything"), ("pwd", "check location")]),
    ("try something new", [("man ls", "learn ls"), ("ls --help", "read ls help")]),
    ("check system status", [("uptime", "check uptime"), ("df -h", "check disk")]),
    ("discover interesting things", [("find /etc -name '*.conf'", "find configs"), ("ls /var", "check var")]),
    ("learn a new command", [("man find", "study find"), ("find --help", "find quick help")]),
]


def get_thought_for(cmd: str, task: str) -> str:
    """为命令+任务生成思考"""
    templates = [
        f"I need to {task.lower().strip('.')}. The `{cmd}` command will work.",
        f"To {task.lower().strip('.')}, I'll use `{cmd}`.",
        f"Let me {task.lower().strip('.')} with `{cmd}`.",
        f"This is simple. {task}. `{cmd}` is the right tool.",
        f"I know what to do: {task}. Running `{cmd}`.",
    ]
    return random.choice(templates)


def main():
    samples = []
    seen = set()
    
    for cmd, param_list in COMMANDS.items():
        for params, tasks in param_list:
            full_cmd = f"{cmd} {params}".strip()
            for task in tasks:
                thought = get_thought_for(cmd, task)
                target = f"<thought>{thought}</thought>\n<bash>{full_cmd}</bash>"
                if target in seen:
                    continue
                seen.add(target)
                
                cwds = ["/home/agent_user/workspace", "/home/agent_user", "/tmp"]
                state = f"[cwd:{random.choice(cwds)}] [files:{random.choice([0,1,2,3,5])}]"
                samples.append({
                    "input": f"Terminal.\n{state}\n{task}\n> ",
                    "target": target,
                })
    
    # 探索场景
    for task, responses in EXPLORE_SCENARIOS:
        for cmd, thought in responses:
            target = f"<thought>{thought}</thought>\n<bash>{cmd}</bash>"
            state = f"[cwd:/home/agent_user/workspace] [files:0]"
            samples.append({
                "input": f"Terminal.\n{state}\n{task}\n> ",
                "target": target,
            })
    
    random.shuffle(samples)
    
    cmds = set()
    for s in samples:
        t = s["target"]
        if "<bash>" in t:
            parts = t.split("<bash>")[1]
            if parts.strip():
                c = parts.split()[0] if parts.split() else ""
                cmds.add(c)
    
    os.makedirs("data", exist_ok=True)
    with open("data/ultimate.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    
    print(f"数据: {len(samples)} 条")
    print(f"命令: {len(cmds)} 种: {sorted(cmds)}")
    print(f"保存: data/ultimate.jsonl")
    print(f"\n样本:")
    r = random.choice(samples)
    print(f"  input:  {r['input'][:60]}...")
    print(f"  target: {r['target'][:80]}...")


if __name__ == "__main__":
    main()
