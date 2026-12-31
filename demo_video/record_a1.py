# -*- coding: utf-8 -*-
"""回放服务器上的真实终端会话录制（raw/a1_terminal.cast，asciicast v2），
用 asciinema-player 在无头 Chrome（系统 Chrome，不弹窗、无声音）里按真实时间戳回放并录屏，
输出 raw/videos/a1_terminal.webm（1600x900），供演示视频镜头 02 使用。

前置：先运行 capture_a1.py，在服务器伪终端里真实执行作业1 命令并生成 raw/a1_terminal.cast。
"""
from __future__ import annotations

import functools
import http.server
import json
import shutil
import socketserver
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
DEMO = Path(__file__).resolve().parent
RAW = DEMO / "raw"
VID = RAW / "videos"
PLAYER = DEMO / "player"
SERVE = RAW / "_a1_serve"
OUT = VID / "a1_terminal.webm"
VP = {"width": 1600, "height": 900}

INDEX_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>a1 terminal replay</title>
<link rel="stylesheet" href="asciinema-player.css">
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #111111; }
  #player { width: 100vw; height: 100vh; }
  .asciinema-player-theme-swiss {
    --term-color-foreground: #F1EEE7;
    --term-color-background: #111111;
    --term-color-0: #2A2A2A; --term-color-1: #FF4A3D; --term-color-2: #A7C4A0; --term-color-3: #D8C08A;
    --term-color-4: #9DB4C8; --term-color-5: #C9A3B5; --term-color-6: #9EC4C4; --term-color-7: #F1EEE7;
    --term-color-8: #6F6A62; --term-color-9: #FF6A5E; --term-color-10: #BBD6B3; --term-color-11: #E6D0A3;
    --term-color-12: #B4C8DA; --term-color-13: #D9B7C6; --term-color-14: #B4D6D6; --term-color-15: #FFFFFF;
  }
</style></head>
<body><div id="player"></div>
<script src="asciinema-player.min.js"></script>
<script>
  AsciinemaPlayer.create('a1_terminal.cast', document.getElementById('player'), {
    cols: 130, rows: 36, preload: true, autoPlay: true, fit: 'both',
    theme: 'swiss', controls: false, cursorMode: 'blinking',
    terminalFontFamily: "Consolas, 'Cascadia Mono', 'DejaVu Sans Mono', monospace",
    terminalLineHeight: 1.25
  });
</script>
</body></html>
"""


def stream_duration(cast: Path) -> float:
    last = 0.0
    for ln in cast.read_text(encoding="utf-8").splitlines()[1:]:
        try:
            last = float(json.loads(ln)[0])
        except Exception:  # noqa: BLE001
            pass
    return last


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # noqa: D401
        pass


def main() -> None:
    cast = RAW / "a1_terminal.cast"
    if not cast.exists():
        raise SystemExit("缺少 raw/a1_terminal.cast，请先运行 capture_a1.py")
    for name in ("asciinema-player.min.js", "asciinema-player.css"):
        if not (PLAYER / name).exists():
            raise SystemExit(f"缺少 player/{name}")
    dur = stream_duration(cast)

    if SERVE.exists():
        shutil.rmtree(SERVE)
    SERVE.mkdir(parents=True)
    shutil.copyfile(cast, SERVE / "a1_terminal.cast")
    for name in ("asciinema-player.min.js", "asciinema-player.css"):
        shutil.copyfile(PLAYER / name, SERVE / name)
    (SERVE / "index.html").write_text(INDEX_HTML, encoding="utf-8")

    handler = functools.partial(_Quiet, directory=str(SERVE))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    VID.mkdir(parents=True, exist_ok=True)
    vdir = VID / "a1_terminal"
    if vdir.exists():
        shutil.rmtree(vdir, ignore_errors=True)
    vdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu", "--autoplay-policy=no-user-gesture-required"])
        ctx = b.new_context(viewport=VP, locale="zh-CN", record_video_dir=str(vdir), record_video_size=VP)
        page = ctx.new_page()
        page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="load", timeout=30000)
        page.wait_for_timeout(int(dur * 1000) + 2600)
        page.screenshot(path=str(RAW / "_a1_last.png"))
        video = page.video
        page.close()
        vp = video.path()
        ctx.close()
        b.close()
    httpd.shutdown()

    if OUT.exists():
        OUT.unlink()
    shutil.move(str(vp), str(OUT))
    shutil.rmtree(SERVE, ignore_errors=True)
    print(f"[a1_terminal] cast={dur:.2f}s wall={time.time() - t0:.1f}s -> {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
