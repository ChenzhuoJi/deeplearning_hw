# -*- coding: utf-8 -*-
"""在服务器上录制作业1 的**真实终端会话**（伪终端 PTY + 真实执行 + 真实时间戳）。

做法：通过 SSH 把内嵌的 Python 录制脚本上传到服务器运行：在 130x36 伪终端里启动真实 bash，
逐字符输入 4 条命令（cd → 两次 translate.py --beam 4 → grep results/summary.json），
把终端输出字节流与真实时间戳原样写入 asciicast v2 文件（a1_terminal.cast）。
随后由 record_a1.py 用 asciinema-player 在无头 Chrome 中按真实时间回放并录屏 → 视频镜头 02。

输出：raw/a1_terminal.cast（真实终端会话录制，可用于 asciinema-player 回放）
      raw/a1_terminal.json（每条命令的真实开始/结束时间与耗时）
"""
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path(r"D:\Desktop\Research\deeplearning_hw\demo_video\raw")
RAW.mkdir(parents=True, exist_ok=True)
HOST = "10.40.13.232"
REMOTE = "/data/deeplearning_hw/tmp/a1_pty_rec.py"

RECORDER_PY = r'''# -*- coding: utf-8 -*-
"""真实 PTY 终端会话录制（服务器端运行）。

在伪终端（130x36）里启动真实的 bash，逐字符输入作业1 的 4 条命令，原样记录终端输出字节流
与真实时间戳（asciicast v2：可直接用 asciinema-player 回放）。不做任何等待压缩或重排。
输出：/data/deeplearning_hw/tmp/a1_terminal.cast  +  /data/deeplearning_hw/tmp/a1_terminal_rec.json
"""
import fcntl
import json
import os
import pty
import re
import select
import struct
import subprocess
import sys
import termios
import threading
import time

COLS, ROWS = 130, 36
PROJ = "/data/deeplearning_hw/projects/assignment1_transformer"
CMDS = [
    f"cd {PROJ}",
    'python translate.py --ckpt checkpoints/best.pt --text "A man is riding a horse on the beach." --beam 4',
    'python translate.py --ckpt checkpoints/best.pt --text "A little girl climbing into a wooden playhouse." --beam 4',
    """grep -E '"(gpu_name|num_params_M|best_epoch|best_val_bleu_greedy|test_bleu_greedy|test_bleu_beam4)"' results/summary.json""",
]
OUT_CAST = "/data/deeplearning_hw/tmp/a1_terminal.cast"
OUT_JSON = "/data/deeplearning_hw/tmp/a1_terminal_rec.json"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-_]")

env = {
    "TERM": "xterm-256color",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "HOME": "/data/deeplearning_hw/projects",
    "PATH": "/data/deeplearning_hw/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "CUDA_VISIBLE_DEVICES": "1",
    "PS1": r"\[\e[1;32m\]\u@\h\[\e[0m\]:\[\e[1;34m\]\w\[\e[0m\]\$ ",
    "PWD": PROJ,
}

master, slave = pty.openpty()
fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))


def _preexec():
    os.setsid()
    fcntl.ioctl(slave, termios.TIOCSCTTY, 0)


t0 = time.monotonic()
proc = subprocess.Popen(
    ["/bin/bash", "--norc", "--noprofile"],
    stdin=slave, stdout=slave, stderr=slave, cwd="/data/deeplearning_hw/projects", env=env, preexec_fn=_preexec, close_fds=True,
    pass_fds=(slave,),
)
os.close(slave)

events = []          # [(t, bytes)]
lock = threading.Lock()
clean_tail = [""]


def reader():
    while True:
        try:
            r, _, _ = select.select([master], [], [], 0.1)
        except (OSError, ValueError):
            break
        if master in r:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            with lock:
                events.append((time.monotonic() - t0, data))
                txt = ANSI_RE.sub("", data.decode("utf-8", "replace")).replace("\r", "")
                clean_tail[0] = (clean_tail[0] + txt)[-600:]
        elif proc.poll() is not None:
            try:
                r2, _, _ = select.select([master], [], [], 0.1)
                if master in r2:
                    continue
            except (OSError, ValueError):
                pass
            break


th = threading.Thread(target=reader, daemon=True)
th.start()


def tail():
    with lock:
        return clean_tail[0]


def wait_prompt(min_t=0.4, timeout=120.0):
    """等待提示符重新出现（即命令真实执行结束）。"""
    ts = time.monotonic()
    while time.monotonic() - ts < timeout:
        if time.monotonic() - ts >= min_t and tail().rstrip(" ").endswith("$"):
            return True
        time.sleep(0.03)
    return False


def send(s):
    try:
        os.write(master, s.encode("utf-8"))
    except OSError:
        pass


time.sleep(0.6)
wait_prompt(min_t=0.2, timeout=10)   # 初始提示符
time.sleep(0.6)

rec = []
for i, cmd in enumerate(CMDS):
    for j, ch in enumerate(cmd):
        send(ch)
        # 真人快速打字节奏（约 12~30 ms/字符，带轻微抖动；仅影响输入节奏，不影响命令输出）
        time.sleep(0.012 + 0.004 * ((ord(ch) + j) % 5) + (0.014 if ch == " " else 0.0))
    time.sleep(0.45)
    t_enter = time.monotonic() - t0
    send("\r")
    ok = wait_prompt(min_t=0.5, timeout=180)
    t_done = time.monotonic() - t0
    rec.append({"cmd": cmd, "enter_t": round(t_enter, 3), "done_t": round(t_done, 3),
                "elapsed": round(t_done - t_enter, 3), "prompt_returned": ok})
    print(f"[rec] {i+1}/{len(CMDS)} {t_done - t_enter:6.2f}s  ok={ok}  {cmd[:70]}", flush=True)
    time.sleep(0.5)

time.sleep(1.0)
try:
    proc.terminate()
    proc.wait(timeout=3)
except Exception:
    proc.kill()
th.join(timeout=2)

# ---- 写 asciicast v2 ----
header = {
    "version": 2, "width": COLS, "height": ROWS, "timestamp": int(time.time()),
    "title": "assignment1_transformer · real CLI session",
    "env": {"TERM": "xterm-256color", "SHELL": "/bin/bash"},
}
lines = [json.dumps(header, ensure_ascii=False)]
for t, data in events:
    s = data.decode("utf-8", "replace")
    lines.append(json.dumps([round(t, 6), "o", s], ensure_ascii=False))
with open(OUT_CAST, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
dur = events[-1][0] if events else 0.0
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"cols": COLS, "rows": ROWS, "duration": round(dur, 2), "commands": rec}, f, ensure_ascii=False, indent=2)
print(json.dumps({"cast_bytes": os.path.getsize(OUT_CAST), "events": len(events), "duration": round(dur, 2),
                  "commands": rec}, ensure_ascii=False))
'''


def main() -> None:
    local = RAW / "_a1_pty_rec.py"
    local.write_text(RECORDER_PY, encoding="utf-8", newline="\n")
    subprocess.run(["scp", "-o", "BatchMode=yes", str(local), f"{HOST}:{REMOTE}"], check=True)
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", HOST,
                        "python3 " + REMOTE], capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=300)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip()[:500])
        raise SystemExit(f"远程录制失败 exit={r.returncode}")
    for remote, name in [("/data/deeplearning_hw/tmp/a1_terminal.cast", "a1_terminal.cast"),
                         ("/data/deeplearning_hw/tmp/a1_terminal_rec.json", "a1_terminal.json")]:
        subprocess.run(["scp", "-o", "BatchMode=yes", f"{HOST}:{remote}", str(RAW / name)], check=True)
    local.unlink(missing_ok=True)
    print("saved raw/a1_terminal.cast, raw/a1_terminal.json")


if __name__ == "__main__":
    main()
