#!/usr/bin/env python
"""命令行聊天客户端（作业 2）：直接调用 Ollama /api/chat 流式接口。

用法：
    python cli_chat.py                          # 交互式聊天（默认 qwen3:8b）
    python cli_chat.py --model deepseek-r1:14b  # 指定模型
    python cli_chat.py --think                  # 开启思考模式（Qwen3）
    python cli_chat.py -p "你好" --no-think     # 单次提问（脚本 / 测试用）
    python cli_chat.py -p "..." --json          # 单次提问并输出 JSON（含统计）

交互模式内置命令：
    /model <name>     切换模型（如 /model deepseek-r1:14b）
    /models           列出已安装模型
    /think on|off     开关思考模式（Qwen3 生效；DeepSeek-R1 始终思考）
    /temp <float>     设置 temperature（0~1.5）
    /system <text>    设置系统提示词
    /stats            查看上一轮统计
    /clear            清空多轮上下文
    /help             显示帮助
    /exit 或 /quit    退出（也可 Ctrl+D / Ctrl+C）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from ollama_client import (
    ChatStats,
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
)

DEFAULT_SYSTEM_PROMPT = "你是一个乐于助人的中文 AI 助手。请用清晰、准确、简洁的中文回答用户的问题。"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2048
DEFAULT_NUM_CTX = 8192

# ANSI 颜色（Windows 10+ 终端与 Linux 均支持；不可用时可用 --no-color 关闭）
class _C:
    enabled = True

    @classmethod
    def wrap(cls, code: str, text: str) -> str:
        if not cls.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    @classmethod
    def dim(cls, t: str) -> str:
        return cls.wrap("2", t)

    @classmethod
    def cyan(cls, t: str) -> str:
        return cls.wrap("36", t)

    @classmethod
    def green(cls, t: str) -> str:
        return cls.wrap("32", t)

    @classmethod
    def yellow(cls, t: str) -> str:
        return cls.wrap("33", t)

    @classmethod
    def bold(cls, t: str) -> str:
        return cls.wrap("1", t)

    @classmethod
    def red(cls, t: str) -> str:
        return cls.wrap("31", t)


def format_stats_line(stats: ChatStats) -> str:
    """一行式统计信息。"""
    ttft = f"{stats.first_token_s:.2f}s" if stats.first_token_s is not None else "—"
    return (
        f"总耗时 {stats.wall_time_s:.2f}s ｜ 首 token {ttft} ｜ "
        f"生成速度 {stats.tokens_per_second:.1f} tokens/s ｜ "
        f"prompt {stats.prompt_eval_count} tokens ｜ completion {stats.eval_count} tokens ｜ "
        f"模型加载 {stats.load_duration_s:.2f}s ｜ 结束原因 {stats.done_reason or '—'}"
    )


def stream_once(
    client: OllamaClient,
    model: str,
    messages: list[dict[str, str]],
    *,
    think: bool | None,
    temperature: float,
    max_tokens: int,
    num_ctx: int = DEFAULT_NUM_CTX,
    show_thinking: bool = True,
) -> tuple[str, str, ChatStats]:
    """流式打印一次回答，返回 (content, thinking, stats)。"""
    options: dict[str, Any] = {
        "temperature": float(temperature),
        "num_predict": int(max_tokens),
        "num_ctx": int(num_ctx),
    }
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    stats = ChatStats()
    printed_thinking_header = False
    printed_answer_header = False
    printed_any_content = False

    for chunk in client.chat_stream(model, messages, think=think, options=options):
        if chunk.thinking:
            if show_thinking:
                if not printed_thinking_header:
                    print(_C.dim("─" * 8 + " 思考过程 " + "─" * 8))
                    printed_thinking_header = True
                sys.stdout.write(_C.dim(chunk.thinking))
                sys.stdout.flush()
            thinking_parts.append(chunk.thinking)
        if chunk.content:
            if show_thinking and printed_thinking_header and not printed_answer_header:
                print("\n" + _C.dim("─" * 8 + " 最终回答 " + "─" * 8))
            printed_answer_header = True
            printed_any_content = True
            content_parts.append(chunk.content)
            sys.stdout.write(chunk.content)
            sys.stdout.flush()
        if chunk.stats is not None:
            stats = chunk.stats
        if chunk.done:
            break
    if printed_thinking_header and not printed_any_content:
        print()
    print()
    return "".join(content_parts).strip(), "".join(thinking_parts).strip(), stats


def one_shot(args: argparse.Namespace) -> int:
    """单次提问模式：-p/--prompt。"""
    client = OllamaClient(host=args.host)
    messages: list[dict[str, str]] = []
    if args.system.strip():
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    think: bool | None = None
    try:
        caps = client.model_capabilities(args.model)
    except OllamaError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1
    if "thinking" in caps:
        think = True if args.model.startswith("deepseek-r1") else bool(args.think)

    t0 = time.perf_counter()
    try:
        if args.json:
            content, thinking, stats = client.chat(
                args.model,
                messages,
                think=think,
                options={
                    "temperature": args.temperature,
                    "num_predict": args.max_tokens,
                    "num_ctx": args.num_ctx,
                },
            )
        else:
            content, thinking, stats = stream_once(
                client,
                args.model,
                messages,
                think=think,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                num_ctx=args.num_ctx,
                show_thinking=not args.hide_thinking,
            )
    except OllamaError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2
    wall = time.perf_counter() - t0
    if args.json:
        out = {
            "model": args.model,
            "prompt": args.prompt,
            "think_param": think,
            "thinking": thinking,
            "content": content,
            "stats": stats.to_dict(),
            "client_wall_time_s": round(wall, 4),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(_C.cyan("📊 " + format_stats_line(stats)))
    return 0


HELP_TEXT = """可用命令：
  /model <name>     切换模型（如 /model deepseek-r1:14b）
  /models           列出已安装模型
  /think on|off     开关思考模式（Qwen3 生效；DeepSeek-R1 始终思考）
  /temp <float>     设置 temperature（0~1.5，默认 0.7）
  /system <text>    设置系统提示词（/system 查看当前值）
  /stats            查看上一轮统计
  /clear            清空多轮上下文
  /help             显示本帮助
  /exit 或 /quit    退出（也可 Ctrl+D / Ctrl+C）"""


def interactive(args: argparse.Namespace) -> int:
    """交互式多轮聊天。"""
    client = OllamaClient(host=args.host)
    model = args.model
    think_enabled = bool(args.think)
    temperature = float(args.temperature)
    max_tokens = int(args.max_tokens)
    num_ctx = int(args.num_ctx)
    system_prompt = args.system
    history: list[dict[str, str]] = []
    last_stats: ChatStats | None = None
    caps_cache: dict[str, list[str]] = {}

    def caps_of(name: str) -> list[str]:
        if name not in caps_cache:
            try:
                caps_cache[name] = client.model_capabilities(name)
            except OllamaError:
                caps_cache[name] = []
        return caps_cache[name]

    def think_param() -> bool | None:
        if "thinking" not in caps_of(model):
            return None
        if model.startswith("deepseek-r1"):
            return True
        return think_enabled

    print(_C.bold("🦙 本地大语言模型命令行聊天（Ollama REST 流式接口）"))
    try:
        print(f"   服务：{client.host}  版本：{client.version()}")
        models = [m["name"] for m in client.list_models()]
        print(f"   已安装模型：{', '.join(models) if models else '（无）'}")
    except OllamaError as exc:
        print(_C.red(f"⚠️  {exc}"))
        print(_C.dim("   你仍然可以进入聊天界面，服务恢复后即可对话。"))
    print(
        f"   当前模型：{_C.cyan(model)} ｜ 思考模式：{_C.cyan('on' if think_enabled else 'off')}"
        f" ｜ temperature={temperature} ｜ max_tokens={max_tokens} ｜ num_ctx={num_ctx}"
    )
    print(_C.dim("   输入 /help 查看命令，/exit 退出。"))
    print()

    while True:
        try:
            line = input(_C.green("你 > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            return 0
        if not line:
            continue
        if line.startswith("/"):
            parts = line.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/exit", "/quit"):
                print("再见！")
                return 0
            if cmd == "/help":
                print(HELP_TEXT)
            elif cmd == "/models":
                try:
                    for m in client.list_models():
                        d = m.get("details") or {}
                        mark = " ← 当前" if m["name"] == model else ""
                        print(
                            f"  - {m['name']:<24} {m['size'] / 1e9:6.2f} GB  "
                            f"{d.get('parameter_size', '?')} {d.get('quantization_level', '?')} "
                            f"caps={m.get('capabilities')}{mark}"
                        )
                except OllamaError as exc:
                    print(_C.red(f"⚠️  {exc}"))
            elif cmd == "/model":
                if not arg:
                    print(f"当前模型：{model}（用法：/model <name>）")
                else:
                    try:
                        installed = [m["name"] for m in client.list_models()]
                        if arg in installed:
                            model = arg
                            print(_C.cyan(f"已切换模型：{model}（上下文保留 {len(history) // 2} 轮）"))
                        else:
                            print(_C.red(f"⚠️  模型 {arg} 未安装。已安装：{', '.join(installed) or '（无）'}"))
                    except OllamaError as exc:
                        print(_C.red(f"⚠️  {exc}"))
            elif cmd == "/think":
                if arg.lower() in ("on", "off"):
                    think_enabled = arg.lower() == "on"
                    note = ""
                    if model.startswith("deepseek-r1"):
                        note = "（DeepSeek-R1 为推理模型，始终开启思考过程）"
                    elif "thinking" not in caps_of(model):
                        note = "（当前模型不支持思考模式，开关不影响请求）"
                    print(_C.cyan(f"思考模式：{'on' if think_enabled else 'off'} {note}"))
                else:
                    print(f"思考模式：{'on' if think_enabled else 'off'}（用法：/think on|off）")
            elif cmd == "/temp":
                try:
                    v = float(arg)
                    if 0.0 <= v <= 1.5:
                        temperature = v
                        print(_C.cyan(f"temperature = {temperature}"))
                    else:
                        print("temperature 取值范围 0~1.5")
                except ValueError:
                    print(f"当前 temperature = {temperature}（用法：/temp 0.7）")
            elif cmd == "/system":
                if arg:
                    system_prompt = arg
                    print(_C.cyan("系统提示词已更新。"))
                else:
                    print(f"当前系统提示词：{system_prompt}")
            elif cmd == "/stats":
                if last_stats is None:
                    print("还没有统计信息，先提一个问题吧。")
                else:
                    print(_C.cyan("📊 " + format_stats_line(last_stats)))
            elif cmd == "/clear":
                history.clear()
                print(_C.cyan("已清空多轮上下文。"))
            else:
                print(f"未知命令：{cmd}。输入 /help 查看可用命令。")
            continue

        # ---- 普通消息：组装 messages 并流式请求 ----
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": line})

        print(_C.dim(f"🤖 {model} > "), end="", flush=True)
        try:
            content, thinking, stats = stream_once(
                client,
                model,
                messages,
                think=think_param(),
                temperature=temperature,
                max_tokens=max_tokens,
                num_ctx=num_ctx,
                show_thinking=True,
            )
        except OllamaError as exc:
            print(_C.red(f"\n⚠️  {exc}"))
            continue
        except KeyboardInterrupt:
            print(_C.yellow("\n（已中断本次生成）"))
            continue
        last_stats = stats
        print(_C.cyan("📊 " + format_stats_line(stats)))
        print()
        history.append({"role": "user", "content": line})
        history.append({"role": "assistant", "content": content})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="本地大语言模型命令行聊天客户端（Ollama）")
    p.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), help="Ollama 服务地址")
    p.add_argument("--model", "-m", default="qwen3:8b", help="模型名（默认 qwen3:8b）")
    p.add_argument("--think", action="store_true", help="开启思考模式（Qwen3 生效）")
    p.add_argument("--no-think", dest="think", action="store_false", help="关闭思考模式（默认）")
    p.add_argument("--temperature", "-t", type=float, default=DEFAULT_TEMPERATURE, help="温度（默认 0.7）")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="最大生成长度（默认 2048）")
    p.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="上下文窗口（默认 8192）")
    p.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="系统提示词")
    p.add_argument("--prompt", "-p", default=None, help="单次提问后退出（不进入交互模式）")
    p.add_argument("--json", action="store_true", help="配合 -p 使用：输出 JSON（含 thinking/content/stats）")
    p.add_argument("--hide-thinking", action="store_true", help="流式输出时不打印思考过程（仍会记入 stats）")
    p.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色")
    p.set_defaults(think=False)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # 仅在交互式终端且非 JSON 输出时启用颜色，方便把输出重定向到文件做记录
    _C.enabled = (not args.no_color) and (not args.json) and sys.stdout.isatty()
    if args.prompt is not None:
        return one_shot(args)
    return interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
