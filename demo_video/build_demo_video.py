# -*- coding: utf-8 -*-
"""四个作业「真实操作录屏 + 实测结果」演示视频合成脚本（1920x1080 / 30fps / 中文配音 + 字幕）。

素材：
  * raw/videos/*.webm   —— Playwright 无头 Chrome 真实操作三个 Gradio 应用的录屏（record_demo.py 生成）
  * raw/a1_terminal.json—— 服务器上真实执行作业1 CLI 命令的输出与耗时（capture_a1.py 生成）
  * assignment1_transformer/results/*.png —— 真实训练曲线与注意力可视化图
流程：配音（Windows Huihui TTS）→ 终端录屏模拟 → 1920x1080 模板合成 → ffmpeg 分段编码 → 拼接 mp4。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

DEMO = Path(__file__).resolve().parent
ROOT = DEMO.parent
RAW = DEMO / "raw"
TEMPL = DEMO / "templates"
AUDIO = DEMO / "audio"
SEGS = DEMO / "segs2"
OUT_MP4 = DEMO / "四个作业演示.mp4"

W, H = 1920, 1080
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"

BG = "#F1EEE7"
INK = "#111111"
BODY = "#111111"
MUTED = "#6F6A62"
LINE = "#111111"
WHITE = "#FFFFFF"
RED = "#E1251B"

_fc: Dict[Tuple[int, str], ImageFont.FreeTypeFont] = {}


def F(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    kind = "mono" if mono else ("bold" if bold else "reg")
    if (size, kind) not in _fc:
        path = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
        if not os.path.exists(path):
            path = FONT_REG
        _fc[(size, kind)] = ImageFont.truetype(path, size=size)
    return _fc[(size, kind)]


def has_cjk(s: str) -> bool:
    return any(ord(c) > 0x2E80 for c in s)


def vfont(s: str, size: int = 21, bold: bool = False):
    """含中文用雅黑，否则用 Consolas（等宽终端字体）。"""
    return F(size, bold=bold, mono=not has_cjk(s))


# --------------------------------------------------------------------------- #
#  片段定义（真实素材 + 配音旁白 = 字幕）
# --------------------------------------------------------------------------- #
SEGMENTS: List[Dict] = [
    dict(
        id="01_intro", kind="card_title", accent="#38bdf8",
        narration="深度学习上机四个作业演示。接下来用真实运行录屏和实测结果，依次展示复现 Transformer、本地大模型聊天窗、多模态大模型和本地文档问答智能体。",
    ),
    dict(
        id="02_a1_terminal", kind="broadcast", src="raw/videos/a1_terminal.webm", speed=1.0,
        title="作业 1 ／ 从零复现 Transformer · 真实终端录屏",
        narration="先看作业一，从零复现 Transformer。这是在服务器上真实执行翻译命令的过程：加载第五十六轮的最佳模型，用束搜索把英文翻译成德文，两句都翻译正确；最后读取实验结果汇总，测试集束搜索 BLEU 二十五点二七，模型参数五千八百一十五万。",
    ),
    dict(
        id="03_a1_curve", kind="image", accent="#0d9488",
        title="作业 1 ／ 训练曲线（真实输出）",
        image="assignment1_transformer/results/training_curve.png",
        narration="这是训练曲线：验证 BLEU 在前十二轮快速升到二十左右；第十五轮前后验证损失触底，之后训练损失继续下降而验证损失回升，出现过拟合；最佳验证 BLEU 二十五点零五，出现在第五十六轮。",
    ),
    dict(
        id="04_a1_attention", kind="image", accent="#0d9488",
        title="作业 1 ／ 注意力可视化与表示分析",
        image="assignment1_transformer/results/attention_heatmap.png",
        narration="注意力可视化带来两个发现：编码器 token 表示逐层趋同，余弦相似度升到接近一，交叉注意力几乎均匀；另外我们定位并修复了 LayerNorm 权重被误初始化为零的问题，修复后训练立刻恢复正常。",
    ),
    dict(
        id="05_a2_qwen", kind="broadcast", accent="#2563eb", src="raw/videos/a2_qwen.webm", speed=1.0,
        title="作业 2 ／ 本地大语言模型聊天窗 · Qwen3-8B 真实录屏",
        narration="作业二，服务器上用 Ollama 本地部署了 Qwen3-8B 和 DeepSeek-R1-14B。现在在聊天窗里用 Qwen3-8B 提问：什么是 Transformer。可以看到流式输出答案，下方实时显示耗时、首 token 延迟和生成速度。",
    ),
    dict(
        id="06_a2_r1", kind="broadcast", accent="#2563eb", src="raw/videos/a2_r1.webm", speed=1.5,
        title="作业 2 ／ DeepSeek-R1-14B · 鸡兔同笼（1.5 倍速）",
        narration="接着切换到 DeepSeek-R1 十四 B，提问经典的鸡兔同笼问题。推理模型会先生成思考过程，再给出完整解题步骤；展开思考过程面板可以看到它的推理。答案正确，但耗时明显更长。",
    ),
    dict(
        id="07_a3", kind="broadcast", accent="#0284c7", src="raw/videos/a3.webm", speed=1.6, hold=2.0,
        title="作业 3 ／ Qwen3-VL 多模态 · OCR 与图表解读（1.6 倍速）",
        narration="作业三，Qwen3-VL-8B 多模态大模型。先加载咖啡店收据样例，选择 OCR 文字提取，模型准确读出单号、商品明细和八十六元合计；再换成营收图表，选择图表解读，模型正确读出五年营收和增长率。",
    ),
    dict(
        id="08_a4", kind="broadcast", accent="#7c3aed", src="raw/videos/a4.webm", speed=1.25,
        title="作业 4 ／ 本地文档 RAG 问答 Agent（1.25 倍速）",
        narration="作业四，本地文档 RAG 问答智能体。点击单跳事实，模型自主检索文档并给出带引用的答案；再点需要计算，模型先检索规范，再调用计算器算出总机时和费用；最后问无关问题，模型如实回答未找到，没有编造。",
    ),
    dict(
        id="09_outro", kind="card_end", accent="#38bdf8",
        narration="以上四个作业的代码、说明文档、实验报告和实测证据都已整理在 deeplearning hw 目录中。运行隧道脚本即可在浏览器访问三个 Web 应用。谢谢观看。",
    ),
]


# --------------------------------------------------------------------------- #
#  TTS：MiniMax Speech（经 MiniMax Code 的 matrix 连接器合成；备用 edge-tts）
#    * 首选：MiniMax Speech，音色 Chinese (Mandarin)_Radio_Host（电台男主播）
#      需要 MiniMax Code 桌面端已打开并登录（连接器走本机的 auth broker + matrix 连接器）
#    * 备用：TTS_ENGINE = "edge" → Microsoft Edge 神经网络语音（edge-tts，zh-CN-YunyangNeural）
# --------------------------------------------------------------------------- #
import ctypes
import tempfile
import urllib.request

TTS_ENGINE = "minimax"              # "minimax" | "edge"
MINIMAX_VOICE = "Chinese (Mandarin)_Radio_Host"   # 电台男主播（更接近真人播客/纪录片旁白）
MINIMAX_SPEED = 1.0
MINIMAX_EMOTION = "neutral"
VOICE = "zh-CN-YunyangNeural"       # edge-tts 备用音色
VOICE_RATE = "+0%"


def wav_dur(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def _list_named_pipes(prefix: str):
    """枚举 Windows 命名管道（找 MiniMax Code 的 mcode-auth-lease-* 管道）。"""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    from ctypes import wintypes

    class _FD(ctypes.Structure):
        _fields_ = [("a", wintypes.DWORD), ("b", wintypes.FILETIME), ("c", wintypes.FILETIME), ("d", wintypes.FILETIME),
                    ("e", wintypes.DWORD), ("f", wintypes.DWORD), ("g", wintypes.DWORD), ("h", wintypes.DWORD),
                    ("name", wintypes.WCHAR * 260), ("alt", wintypes.WCHAR * 14)]

    k32.FindFirstFileW.restype = wintypes.HANDLE
    k32.FindFirstFileW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(_FD)]
    k32.FindNextFileW.restype = wintypes.BOOL
    k32.FindNextFileW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_FD)]
    k32.FindClose.argtypes = [wintypes.HANDLE]
    d = _FD()
    h = k32.FindFirstFileW(r"\\.\pipe\*", ctypes.byref(d))
    out = []
    if h != wintypes.HANDLE(-1).value:
        while True:
            if d.name.startswith(prefix):
                out.append("\\\\.\\pipe\\" + d.name)
            if not k32.FindNextFileW(h, ctypes.byref(d)):
                break
        k32.FindClose(h)
    return out


def _minimax_env():
    """构造调用 mcode-tools（MiniMax Code 随附的 connector CLI）所需的环境变量。"""
    cli = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiniMax Code" / "resources" / "resources" / "mcode-tools" / "cli.mjs"
    if not cli.exists():
        raise RuntimeError(f"未找到 MiniMax Code 的 mcode-tools：{cli}")
    caps = sorted((Path.home() / ".minimax" / "run").glob("mt-*/mcode-auth-lease-v1.cap"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    pipes = _list_named_pipes("mcode-auth-lease-")
    if not caps or not pipes:
        raise RuntimeError("MiniMax Code 桌面端未运行（找不到 auth broker 管道/能力文件）")
    env = os.environ.copy()
    env["MCODE_AUTH_PROVIDER"] = "shared-broker"
    env["MCODE_AUTH_BROKER_ENDPOINT"] = pipes[0]
    env["MCODE_AUTH_BROKER_CAPABILITY_FILE"] = str(caps[0])
    env["NODE_NO_WARNINGS"] = "1"
    return cli, env


def _minimax_call(cli: Path, env, args):
    r = subprocess.run(["node", str(cli)] + args, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"mcode-tools {' '.join(args[:3])} 失败：{(r.stdout or r.stderr)[:300]}")
    return json.loads(r.stdout)


def _minimax_connector_call(cli: Path, env, tool: str, payload: dict):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        ap = f.name
    try:
        return _minimax_call(cli, env, ["connector", "call", tool, "--args-file", ap])
    finally:
        os.unlink(ap)


def _voices_to_wav(ext: str):
    """把 AUDIO/voice_<id>.<ext> 转成 24k 单声道 wav 并返回各段时长。"""
    res = {}
    for seg in SEGMENTS:
        src = AUDIO / f"voice_{seg['id']}.{ext}"
        wav = AUDIO / f"voice_{seg['id']}.wav"
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
                        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
        res[seg["id"]] = wav_dur(wav)
    return res


def make_voices_minimax():
    """MiniMax Speech：batch_text_to_audio（一次最多 10 条）合成 9 段旁白，再用 get_asset_url 下载。"""
    cli, env = _minimax_env()
    reqs = [{"text": seg["narration"], "voice_id": MINIMAX_VOICE, "speed": MINIMAX_SPEED,
             "emotion": MINIMAX_EMOTION, "output_file": f"voice_{seg['id']}.mp3"} for seg in SEGMENTS]
    res = _minimax_connector_call(cli, env, "connector__matrix__batch_text_to_audio", {"requests": reqs})
    items = res.get("success_items") or []
    if len(items) != len(SEGMENTS):
        raise RuntimeError(f"MiniMax TTS 成功 {len(items)}/{len(SEGMENTS)}：{str(res)[:300]}")
    by_name = {it.get("file_name"): it for it in items}
    for seg in SEGMENTS:
        name = f"voice_{seg['id']}.mp3"
        it = by_name.get(name) or items[SEGMENTS.index(seg)]
        url = _minimax_call(cli, env, ["get_asset_url", str(it["node_id"])])["download_url"]
        dst = AUDIO / name
        urllib.request.urlretrieve(url, dst)
        print(f"[tts] {seg['id']}: {dst.stat().st_size / 1024:.0f} KB  <- MiniMax Speech · {MINIMAX_VOICE}")
    out = _voices_to_wav("mp3")
    for seg in SEGMENTS:
        print(f"[voice] {seg['id']}: {out[seg['id']]:.2f}s  ({len(seg['narration'])} 字)  {MINIMAX_VOICE}")
    return out


def make_voices_edge():
    """备用：Microsoft Edge 神经网络语音（edge-tts）。"""
    import asyncio
    import edge_tts

    async def _synth():
        for seg in SEGMENTS:
            await edge_tts.Communicate(seg["narration"], VOICE, rate=VOICE_RATE).save(str(AUDIO / f"voice_{seg['id']}.mp3"))

    asyncio.run(_synth())
    out = _voices_to_wav("mp3")
    for seg in SEGMENTS:
        print(f"[voice] {seg['id']}: {out[seg['id']]:.2f}s  ({len(seg['narration'])} 字)  {VOICE}")
    return out


def make_voices():
    """生成 9 段配音（mp3 → 24k 单声道 wav；只写文件、不播放）。"""
    AUDIO.mkdir(parents=True, exist_ok=True)
    if TTS_ENGINE == "minimax":
        try:
            return make_voices_minimax()
        except Exception as exc:  # noqa: BLE001
            print(f"[tts] MiniMax Speech 不可用（{str(exc)[:160]}），回退 edge-tts {VOICE}")
    return make_voices_edge()


# --------------------------------------------------------------------------- #
#  模板绘制
# --------------------------------------------------------------------------- #
def _wrap_cjk(d, text: str, font, max_w: float) -> List[str]:
    import re
    toks = re.findall(r"[A-Za-z0-9_\-\.\+\%\/=#|:]+|\s+|.", text)
    no_line_start = set("，。、；：！？）》」』】”’,.;:!?)")
    lines, cur, cw = [], "", 0.0
    for tok in toks:
        w = d.textlength(tok, font=font)
        if cw + w > max_w and cur and not tok.isspace() and tok not in no_line_start:
            lines.append(cur.rstrip())
            cur, cw = "", 0.0
            if tok.isspace():
                continue
        cur += tok
        cw += w
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


CONTENT = (240, 116, 1680, 926)  # 内容框（1440×810，16:9，四角直角）


def draw_subtitle(simg: Image.Image, text: str):
    """底部通栏黑带字幕：白字大字、左对齐、顶部 4px 红线，无圆角。"""
    d = ImageDraw.Draw(simg)
    chosen = None
    for size in (40, 38, 36, 34, 32, 30, 28, 26):
        f = F(size, bold=True)
        lines = _wrap_cjk(d, text, f, 1840)
        if len(lines) <= 2:
            chosen = (size, f, lines)
            break
    if chosen is None:
        f = F(26, bold=True)
        chosen = (26, f, _wrap_cjk(d, text, f, 1840))
    size, f, lines = chosen
    lh = int(size * 1.42)
    band_h = len(lines) * lh + 34
    y0 = H - band_h
    d.rectangle([0, y0, W, H], fill=(17, 17, 17, 255))
    d.rectangle([0, y0, W, y0 + 4], fill=(225, 37, 27, 255))
    ty = y0 + 17
    for ln in lines:
        d.text((40, ty), ln, font=f, fill="#FFFFFF")
        ty += lh


def _rule(d, x1, y, x2, w=2, col=None):
    d.rectangle([x1, y, x2, y + w - 1], fill=col or INK)


def make_frame_templates():
    """为每个片段生成 bg（帧模板）与 sub（字幕带，RGBA）PNG。"""
    TEMPL.mkdir(parents=True, exist_ok=True)
    for idx, seg in enumerate(SEGMENTS, 1):
        if seg["kind"] in ("card_title", "card_end"):
            img = make_card(seg)
            img.save(TEMPL / f"bg_{seg['id']}.png")
        else:
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)
            d.rectangle([0, 0, W, 8], fill=INK)
            # 顶栏：红色序号 + 大标题
            d.text((64, 22), f"{idx:02d}", font=F(64, bold=True), fill=RED)
            title = seg["title"]
            size = 38
            while size > 26 and d.textlength(title, font=F(size, bold=True)) > W - 176 - 64:
                size -= 1
            d.text((176, 34), title, font=F(size, bold=True), fill=INK)
            d.rectangle([0, 104, W, 105], fill=INK)
            # 内容框（直角细黑线，画在内容区外侧，避免被录屏覆盖）
            x1, y1, x2, y2 = CONTENT
            d.rectangle([x1 - 3, y1 - 3, x2 + 3, y2 + 3], outline=INK, width=3)
            img.save(TEMPL / f"bg_{seg['id']}.png")
        sub = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_subtitle(sub, seg["narration"])
        sub.save(TEMPL / f"sub_{seg['id']}.png")


def make_card(seg: Dict) -> Image.Image:
    """片头 / 片尾：纸色底、大字、黑 + 红、发丝线网格。"""
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=INK)
    if seg["kind"] == "card_title":
        d.text((96, 122), "深度学习上机", font=F(56, bold=True), fill=INK)
        d.text((92, 200), "四个作业演示", font=F(150, bold=True), fill=INK)
        d.rectangle([96, 436, 780, 448], fill=RED)
        d.text((96, 488), "真实运行录屏 · 实测结果 · 服务器 A100 本地部署", font=F(38), fill=INK)
        items = [
            ("01", "从零复现 Transformer"),
            ("02", "本地大语言模型聊天窗"),
            ("03", "多模态大模型交互"),
            ("04", "本地文档问答 Agent"),
        ]
        x0, x1 = 1100, 1856
        y = 140
        for num, label in items:
            _rule(d, x0, y, x1)
            d.text((x0, y + 18), num, font=F(40, bold=True), fill=RED)
            d.text((x0 + 100, y + 14), label, font=F(40, bold=True), fill=INK)
            y += 168
        _rule(d, x0, y, x1)
        d.rectangle([96, 880, 1856, 886], fill=INK)
    else:
        d.text((92, 158), "谢谢观看", font=F(176, bold=True), fill=INK)
        d.rectangle([96, 412, 780, 424], fill=RED)
        rows = [
            ("代码与报告", "assignment1_transformer ／ 2_llm_chat ／ 3_multimodal ／ 4_rag_agent"),
            ("访问入口", "scripts/connect.ps1 -Background  →  http://127.0.0.1:7860 ／ 7861 ／ 7862"),
            ("演示视频", "demo_video/四个作业演示.mp4 · 讲稿与分镜.md"),
        ]
        y = 478
        for k, v in rows:
            _rule(d, 96, y, 1824)
            d.text((96, y + 18), k, font=F(34, bold=True), fill=RED)
            d.text((372, y + 16), v, font=F(34), fill=INK)
            y += 108
        _rule(d, 96, y, 1824)
    return img


# --------------------------------------------------------------------------- #
#  ffmpeg 合成
# --------------------------------------------------------------------------- #
def ffprobe_dur(path: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except Exception:
        return 0.0


def encode_segment(seg: Dict, voice_dur: float) -> Tuple[Path, float]:
    sid = seg["id"]
    kind = seg["kind"]
    bg = TEMPL / f"bg_{sid}.png"
    sub = TEMPL / f"sub_{sid}.png"
    voice = AUDIO / f"voice_{sid}.wav"
    out = SEGS / f"{sid}.mp4"
    lead = 0.45
    seg_dur = max(round(voice_dur + lead + 0.65, 2), 3.0)
    clip_dur = 0.0
    def run_qsv(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(r.stderr.strip()[:400])

    try:
        if kind == "card_title" or kind == "card_end":
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-loop", "1", "-framerate", "30", "-t", f"{seg_dur}", "-i", str(bg),
                   "-loop", "1", "-framerate", "30", "-i", str(sub), "-i", str(voice),
                   "-filter_complex",
                   f"[0:v][1:v]overlay=0:0,fade=t=in:st=0:d=0.45,format=nv12[v];[2:a]adelay=450|450,aresample=48000,aformat=channel_layouts=stereo,apad[a]",
                   "-map", "[v]", "-map", "[a]", "-t", f"{seg_dur}",
                   "-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22",
                   "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-r", "30", str(out)]
            run_qsv(cmd)
        elif kind == "image":
            imgp = ROOT / seg["image"]
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-loop", "1", "-framerate", "30", "-t", f"{seg_dur}", "-i", str(imgp),
                   "-loop", "1", "-framerate", "30", "-i", str(bg),
                   "-loop", "1", "-framerate", "30", "-i", str(sub), "-i", str(voice),
                   "-filter_complex",
                   "[0:v]scale=1400:760:force_original_aspect_ratio=decrease:flags=lanczos,pad=1400:760:(ow-iw)/2:(oh-ih)/2:color=white[img];"
                   "[1:v][img]overlay=260:141[t0];[t0][2:v]overlay=0:0,fade=t=in:st=0:d=0.35,format=nv12[v];"
                   "[3:a]adelay=450|450,aresample=48000,aformat=channel_layouts=stereo,apad[a]",
                   "-map", "[v]", "-map", "[a]", "-t", f"{seg_dur}",
                   "-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22",
                   "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-r", "30", str(out)]
            run_qsv(cmd)
        else:  # broadcast：真实录屏（1600x900 → 1440x810）
            clip = DEMO / seg["src"]
            if not clip.exists():
                raise FileNotFoundError(f"缺少录屏素材: {clip}")
            clip_dur = ffprobe_dur(clip)
            speed = float(seg.get("speed", 1.0))
            hold = float(seg.get("hold", 0.0))   # 末尾定格（停留在最终结果画面）秒数
            scaled = clip_dur / speed
            seg_dur = max(round(voice_dur + lead + 0.65, 2), round(scaled + 0.25 + hold, 2), 3.0)
            vf = (f"[0:v]setpts=PTS/{speed},fps=30,scale=1440:810:flags=lanczos,"
                  f"tpad=stop_mode=clone:stop_duration=90[clip];"
                  f"[1:v][clip]overlay=240:116:shortest=0[t0];"
                  f"[t0][2:v]overlay=0:0,fade=t=in:st=0:d=0.35,format=nv12[v];"
                  f"[3:a]adelay=450|450,aresample=48000,aformat=channel_layouts=stereo,apad[a]")
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-i", str(clip),
                   "-loop", "1", "-framerate", "30", "-i", str(bg),
                   "-loop", "1", "-framerate", "30", "-i", str(sub), "-i", str(voice),
                   "-filter_complex", vf, "-map", "[v]", "-map", "[a]", "-t", f"{seg_dur}",
                   "-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "22",
                   "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-r", "30", str(out)]
            run_qsv(cmd)
    except Exception as e:  # noqa: BLE001
        print(f"[{sid}] qsv failed ({str(e)[:120]}), fallback libx264")
        # 回退：把 h264_qsv / -global_quality 22 换成 libx264 / -crf 20
        cmd2 = []
        skip = False
        for c in cmd:
            if skip:
                skip = False
                continue
            if c == "h264_qsv":
                cmd2.append("libx264")
            elif c == "-global_quality":
                skip = True
            elif c == "-preset":
                cmd2 += ["-preset", "veryfast", "-crf", "20", "-threads", "6"]
                skip = True  # 跳过原 preset 的值
            else:
                cmd2.append(c)
        subprocess.run(cmd2, check=True)
    d = ffprobe_dur(out)
    print(f"[seg] {sid}: target={seg_dur:.2f}s actual={d:.2f}s (voice={voice_dur:.2f}s, clip={clip_dur:.2f}s)")
    return out, d


def main():
    which = sys.argv[1:]  # 可只跑部分片段
    AUDIO.mkdir(exist_ok=True)
    TEMPL.mkdir(exist_ok=True)
    SEGS.mkdir(exist_ok=True)
    if not all((AUDIO / f"voice_{s['id']}.wav").exists() for s in SEGMENTS):
        durs = make_voices()
    else:
        durs = {s["id"]: wav_dur(AUDIO / f"voice_{s['id']}.wav") for s in SEGMENTS}
        if "tts" in which:
            durs = make_voices()
    make_frame_templates()
    outs = []
    for seg in SEGMENTS:
        if which and seg["id"] not in which and "all" not in which:
            continue
        out, d = encode_segment(seg, durs[seg["id"]])
        outs.append(out)
    # 拼接
    all_outs = [SEGS / f"{s['id']}.mp4" for s in SEGMENTS]
    if all(p.exists() for p in all_outs):
        lst = SEGS / "list.txt"
        lst.write_text("\n".join(f"file '{p.name}'" for p in all_outs) + "\n", encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(OUT_MP4)], check=True)
        print(f"[done] {OUT_MP4} | {OUT_MP4.stat().st_size / 1e6:.1f} MB | {ffprobe_dur(OUT_MP4) / 60:.2f} min")
    # 讲稿
    md = ["# 四个作业演示视频 · 讲稿与分镜", "", "> 由 `build_demo_video.py` 生成；字幕与配音逐字一致。素材为真实操作录屏（Playwright 无头 Chrome）、服务器真实 CLI 输出与真实实验图表。", ""]
    for i, seg in enumerate(SEGMENTS, 1):
        md.append(f"## 镜头 {i:02d} `{seg['id']}`（配音 {durs[seg['id']]:.1f} s）")
        md.append("")
        md.append(f"- 类型：{seg['kind']}" + (f" ｜ 标题：{seg.get('title', '')}" if seg.get("title") else ""))
        md.append(f"- 旁白 / 字幕：{seg['narration']}")
        md.append("")
    (DEMO / "讲稿与分镜.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
