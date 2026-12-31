#!/usr/bin/env python
"""无需真实模型的单元测试：用本地假 Ollama 服务验证客户端解析与 app.respond 全链路。

运行：
    python tests/test_fake_server.py
（服务器或本机均可，只需要 requests；在服务器上运行时还会额外验证 app.respond 生成器。）

覆盖：
  * NDJSON 流式解析：message.thinking 与 message.content 分通道
  * 正文中的 <think>...</think> 被 ThinkTagSplitter 拆分（含标签跨 chunk）
  * 统计字段：eval_count / eval_duration → tokens/s，prompt_eval_count，load_duration，TTFT
  * 流中途返回 {"error": ...} → 抛 OllamaResponseError
  * app.respond 对接假服务：多轮 state、思考开关（think 参数是否正确发送）、统计 HTML、错误提示
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ollama_client import (  # noqa: E402
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    ThinkTagSplitter,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# --------------------------------------------------------------------------- #
# 假 Ollama 服务
# --------------------------------------------------------------------------- #
class FakeState:
    mode = "thinking_field"  # thinking_field | think_tags | error
    requests: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 静音
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            self._send_json({"version": "0.0.0-fake"})
        elif self.path == "/api/tags":
            self._send_json(
                {
                    "models": [
                        {
                            "name": "fake-think:1b",
                            "size": 123456789,
                            "details": {"parameter_size": "1B", "quantization_level": "Q4_0"},
                            "capabilities": ["completion", "thinking"],
                        },
                        {
                            "name": "fake-plain:1b",
                            "size": 12345678,
                            "details": {"parameter_size": "1B", "quantization_level": "Q4_0"},
                            "capabilities": ["completion"],
                        },
                    ]
                }
            )
        elif self.path == "/api/ps":
            self._send_json({"models": []})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        if self.path == "/api/show":
            name = payload.get("model", "")
            caps = ["completion", "thinking"] if name.startswith("fake-think") else ["completion"]
            self._send_json({"model": name, "capabilities": caps, "details": {"parameter_size": "1B"}})
            return
        if self.path != "/api/chat":
            self._send_json({"error": "not found"}, 404)
            return

        FakeState.requests.append(payload)
        mode = FakeState.mode
        if mode == "error":
            self._send_json({"error": "model 'x' not found, try pulling it first"}, 404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send_chunk(obj):
            data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()

        if mode == "stream_error":
            send_chunk({"error": "internal boom"})
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        # 通过 content 里的标记让假回答能体现收到的上下文
        last_user = ""
        for m in reversed(payload.get("messages", [])):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        reply = f"收到:{last_user}"
        n_turns = sum(1 for m in payload.get("messages", []) if m.get("role") == "user")

        if mode == "thinking_field":
            for t in ["先分析", "一下问题。"]:
                send_chunk({"model": payload["model"], "message": {"role": "assistant", "content": "", "thinking": t}, "done": False})
                time.sleep(0.01)
            for c in ["这是", "最终", "回答。"]:
                send_chunk({"model": payload["model"], "message": {"role": "assistant", "content": c}, "done": False})
                time.sleep(0.01)
        elif mode == "think_tags":
            parts = ["<thi", "nk>\n推理中", "</thi", "nk>\n\n", "标签外正文"]
            for p in parts:
                send_chunk({"model": payload["model"], "message": {"role": "assistant", "content": p}, "done": False})
                time.sleep(0.01)
        send_chunk(
            {
                "model": payload["model"],
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "total_duration": 2_000_000_000,
                "load_duration": 100_000_000,
                "prompt_eval_count": 10 * n_turns,
                "prompt_eval_duration": 200_000_000,
                "eval_count": 20,
                "eval_duration": 1_000_000_000,
            }
        )
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError)):
            return  # 客户端关闭 keep-alive 连接属正常现象
        super().handle_error(request, client_address)


def start_server() -> tuple[ThreadingHTTPServer, str]:
    srv = QuietServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}"


def main() -> int:
    srv, url = start_server()
    client = OllamaClient(host=url)

    # 1) 元信息
    check("fake: version", client.version() == "0.0.0-fake")
    models = client.list_models()
    check("fake: list_models", [m["name"] for m in models] == ["fake-plain:1b", "fake-think:1b"])
    check("fake: supports_thinking", client.supports_thinking("fake-think:1b") and not client.supports_thinking("fake-plain:1b"))

    # 2) thinking 字段分通道 + 统计
    FakeState.mode = "thinking_field"
    FakeState.requests.clear()
    content, thinking, stats = client.chat(
        "fake-think:1b",
        [{"role": "user", "content": "你好"}],
        think=True,
        options={"temperature": 0.7, "num_predict": 256, "num_ctx": 8192},
    )
    req = FakeState.requests[-1]
    check("fake: 请求体包含 think=true 与 options", req.get("think") is True and req.get("stream") is True and req.get("options", {}).get("num_ctx") == 8192, f"think={req.get('think')}, options={req.get('options')}")
    check("fake: thinking 字段分离", thinking == "先分析一下问题。" and content == "这是最终回答。", f"thinking={thinking!r}, content={content!r}")
    ok_stats = (
        stats.eval_count == 20
        and stats.prompt_eval_count == 10
        and abs(stats.tokens_per_second - 20.0) < 1e-6
        and abs(stats.total_duration_s - 2.0) < 1e-6
        and abs(stats.load_duration_s - 0.1) < 1e-6
        and stats.first_token_s is not None
        and stats.first_token_s < stats.wall_time_s
        and stats.done_reason == "stop"
    )
    check("fake: 统计字段（tokens/s=20, TTFT, load）", ok_stats, f"tps={stats.tokens_per_second:.1f}, ttft={stats.first_token_s:.4f}s, wall={stats.wall_time_s:.4f}s")

    # 3) <think> 标签拆分
    FakeState.mode = "think_tags"
    content, thinking, stats = client.chat("fake-plain:1b", [{"role": "user", "content": "hi"}])
    check("fake: <think> 标签跨 chunk 拆分", thinking == "推理中" and content == "标签外正文", f"thinking={thinking!r}, content={content!r}")

    # 4) 流式错误：HTTP 404（模型不存在）与 HTTP 200 流中 {"error": ...}
    FakeState.mode = "error"
    try:
        list(client.chat_stream("fake-plain:1b", [{"role": "user", "content": "hi"}]))
        check("fake: HTTP 404 模型不存在 → OllamaModelNotFoundError", False, "未抛异常")
    except OllamaModelNotFoundError as exc:
        check("fake: HTTP 404 模型不存在 → OllamaModelNotFoundError", "不存在" in str(exc), str(exc)[:80])
    except OllamaError as exc:
        check("fake: HTTP 404 模型不存在 → OllamaModelNotFoundError", False, f"抛出 {type(exc).__name__}: {exc}")

    FakeState.mode = "stream_error"
    try:
        list(client.chat_stream("fake-plain:1b", [{"role": "user", "content": "hi"}]))
        check("fake: 流中 error 字段 → OllamaResponseError", False, "未抛异常")
    except OllamaResponseError as exc:
        check("fake: 流中 error 字段 → OllamaResponseError", "internal boom" in str(exc), str(exc)[:80])

    # 5) ThinkTagSplitter 纯文本与多段
    sp = ThinkTagSplitter()
    th, ct = "", ""
    for part in ["普通文本，没有标签", "继续"]:
        a, b = sp.feed(part)
        th += a
        ct += b
    a, b = sp.flush()
    th += a
    ct += b
    check("unit: 无标签文本原样输出", th == "" and ct == "普通文本，没有标签继续" and not sp.saw_tag, f"content={ct!r}")

    # 6) app.respond 对接假服务
    try:
        os.environ["OLLAMA_HOST"] = url
        import app as app_mod

        app_mod._CLIENT = client
        app_mod._CAPS_CACHE.clear()
        FakeState.mode = "thinking_field"
        FakeState.requests.clear()

        # think=False for fake-think
        yields = list(app_mod.respond("第一问", [], "fake-think:1b", app_mod.DEFAULT_SYSTEM_PROMPT, 0.7, 256, False))
        last = yields[-1]
        chat, thinking_md, stats_html, state, msg_box = last
        check(
            "app.respond(fake): 流式 yield 多次且最终状态正确",
            len(yields) >= 3
            and len(chat) == 2
            and chat[-1]["content"] == "这是最终回答。"
            and thinking_md == "先分析一下问题。"
            and "tokens/s" in stats_html
            and "20" in stats_html
            and len(state) == 2
            and msg_box == "",
            f"yields={len(yields)}, state_len={len(state)}",
        )
        check("app.respond(fake): qwen3 风格模型 think=False → think:false", FakeState.requests[-1].get("think") is False, f"think={FakeState.requests[-1].get('think')}")

        # 第二轮：验证 system + 历史 + 新问题都发送了
        yields2 = list(app_mod.respond("第二问", state, "fake-think:1b", app_mod.DEFAULT_SYSTEM_PROMPT, 0.7, 256, True))
        req2 = FakeState.requests[-1]
        roles = [m["role"] for m in req2["messages"]]
        check(
            "app.respond(fake): 多轮发送 system + 历史 + 新问题，think=True",
            roles == ["system", "user", "assistant", "user"]
            and req2["messages"][-1]["content"] == "第二问"
            and req2.get("think") is True
            and len(yields2[-1][3]) == 4,
            f"roles={roles}, think={req2.get('think')}",
        )

        # 错误路径：服务端返回 error
        FakeState.mode = "error"
        y_err = list(app_mod.respond("第三问", state, "fake-think:1b", app_mod.DEFAULT_SYSTEM_PROMPT, 0.7, 256, False))
        err_msg = y_err[-1][0][-1]["content"]
        check("app.respond(fake): 服务端错误转为聊天区中文提示", "⚠️" in err_msg and "不存在" in err_msg, err_msg[:80])

        # 模型缺失路径（fake 的 tags 里没有该模型）
        y_missing = list(app_mod.respond("第四问", [], "no-such-model:1b", app_mod.DEFAULT_SYSTEM_PROMPT, 0.7, 256, False))
        miss_msg = y_missing[-1][0][-1]["content"]
        check("app.respond(fake): 模型缺失提示", "未安装" in miss_msg, miss_msg[:80])

        # fake-plain 无 thinking 能力：不发送 think 字段
        FakeState.mode = "thinking_field"
        list(app_mod.respond("普通模型", [], "fake-plain:1b", app_mod.DEFAULT_SYSTEM_PROMPT, 0.7, 256, True))
        check("app.respond(fake): 不支持思考的模型不发送 think 字段", "think" not in FakeState.requests[-1], f"keys={sorted(FakeState.requests[-1].keys())}")

        # refresh_models 返回更新对象
        upd, status, info = app_mod.refresh_models("fake-think:1b")
        check("app.refresh_models(fake): 返回模型选项与状态", "fake-think:1b" in str(upd) and "已连接" in status and "fake-think:1b" in info, f"upd={str(upd)[:80]}")
    except ImportError as exc:
        print(f"[SKIP] app.respond 测试（未安装 gradio：{exc}）")

    srv.shutdown()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"总计：{passed}/{len(RESULTS)} 通过，{failed} 失败")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
