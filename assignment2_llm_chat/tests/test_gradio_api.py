#!/usr/bin/env python
"""Gradio 端到端测试：通过 gradio_client 走完整 HTTP/SSE 链路调用正在运行的聊天窗。

在服务器上运行（app.py 已在 127.0.0.1:7860 运行）：
    cd /data/deeplearning_hw/projects/assignment2_llm_chat
    /data/deeplearning_hw/venv/bin/python tests/test_gradio_api.py --out results/gradio_api_test.json

验证内容：
  1. GET / 返回 HTTP 200
  2. 公开 API /chat：qwen3:8b 普通对话（think 关闭）
  3. 同一会话内第二轮：验证 Gradio State 保存的多轮上下文生效
  4. qwen3:8b think=True：思考过程通过 thinking Markdown 返回，统计区包含 tokens/s
  5. deepseek-r1:14b 对话（如已安装）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS: list[dict] = []


def record(name: str, ok: bool, detail: str = "", data: dict | None = None) -> None:
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail, "data": data or {}})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def msg_text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
    return str(c)


def last_assistant(chatbot_value) -> str:
    if isinstance(chatbot_value, dict):
        chatbot_value = chatbot_value.get("value", [])
    msgs = [m for m in (chatbot_value or []) if isinstance(m, dict) and m.get("role") == "assistant"]
    return msg_text(msgs[-1]) if msgs else ""


def strip_html(s: str) -> str:
    import re

    return re.sub(r"<[^>]+>", " ", s or "").replace("&nbsp;", " ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860/")
    ap.add_argument("--out", default=str(ROOT / "results" / "gradio_api_test.json"))
    args = ap.parse_args()

    # 1) HTTP 200
    t0 = time.perf_counter()
    with urllib.request.urlopen(args.url, timeout=10) as resp:
        code = resp.status
        body = resp.read(2000).decode("utf-8", errors="replace")
    record("HTTP GET / 返回 200", code == 200 and "<html" in body.lower(), f"status={code}, {time.perf_counter() - t0:.3f}s")

    from gradio_client import Client

    client = Client(args.url, verbose=False)
    api = client.view_api(return_format="dict", print_info=False)
    endpoints = list(api.get("named_endpoints", {}).keys())
    record("Gradio API /chat 已暴露", "/chat" in endpoints, f"endpoints={endpoints}")

    def chat(message, model, *, think=False, temperature=0.7, max_new_tokens=1024, system_prompt=None):
        kw = {}
        if system_prompt is not None:
            kw["system_prompt"] = system_prompt
        t = time.perf_counter()
        res = client.predict(
            message,
            model,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            think_enabled=think,
            api_name="/chat",
            **kw,
        )
        return res, time.perf_counter() - t

    out: dict = {}

    # 2) qwen3:8b 普通对话（第一轮）
    res, elapsed = chat("你好，我叫小明，我最喜欢的编程语言是 Python。请简短回应并记住这两个信息。", "qwen3:8b", max_new_tokens=512)
    chatbot_val, thinking_md, stats_html, textbox = res[0], res[1], res[2], res[3]
    a1 = last_assistant(chatbot_val)
    stats_text = " ".join(strip_html(stats_html).split())
    ok = len(a1) > 5 and "tokens/s" in stats_text and textbox == ""
    out["qwen3_turn1"] = {"answer": a1, "stats_html": stats_html, "stats_text": stats_text, "elapsed_s": round(elapsed, 3), "n_messages": len(chatbot_val) if isinstance(chatbot_val, list) else None}
    record("API /chat: qwen3:8b 第一轮流式对话", ok, f"{elapsed:.2f}s | answer={a1[:60]!r}… | {stats_text[:120]}")

    # 3) 同一 Client（同一会话）第二轮：验证多轮上下文
    res2, elapsed2 = chat("我叫什么名字？我最喜欢的编程语言是什么？请直接回答。", "qwen3:8b", max_new_tokens=512)
    a2 = last_assistant(res2[0])
    ok2 = "小明" in a2 and "python" in a2.lower()
    out["qwen3_turn2"] = {"answer": a2, "elapsed_s": round(elapsed2, 3)}
    record("API /chat: qwen3:8b 多轮对话（State 上下文生效）", ok2, f"{elapsed2:.2f}s | answer={a2[:80]!r}…")

    # 4) qwen3:8b think=True
    res3, elapsed3 = chat("一个班有 45 名学生，其中 60% 是女生，女生比男生多多少人？请一步步计算。", "qwen3:8b", think=True, max_new_tokens=2048)
    a3 = last_assistant(res3[0])
    th3 = res3[1] or ""
    stats3 = " ".join(strip_html(res3[2]).split())
    ok3 = len(a3) > 5 and len(th3) > 20 and "tokens/s" in stats3 and "<think>" not in a3
    out["qwen3_think"] = {"answer": a3, "thinking_head": th3[:400], "thinking_len": len(th3), "stats_text": stats3, "elapsed_s": round(elapsed3, 3)}
    record("API /chat: qwen3:8b think=True 思考过程单独返回", ok3, f"{elapsed3:.2f}s | thinking_len={len(th3)} | answer={a3[:60]!r}…")

    # 5) deepseek-r1:14b
    try:
        res4, elapsed4 = chat("鸡兔同笼：共有 35 个头、94 只脚，鸡和兔各有多少只？请写出推理过程。", "deepseek-r1:14b", max_new_tokens=3072)
        a4 = last_assistant(res4[0])
        th4 = res4[1] or ""
        stats4 = " ".join(strip_html(res4[2]).split())
        ok4 = len(a4) > 5 and "tokens/s" in stats4 and "<think>" not in a4
        out["r1_math"] = {"answer": a4, "thinking_head": th4[:400], "thinking_len": len(th4), "stats_text": stats4, "elapsed_s": round(elapsed4, 3)}
        record("API /chat: deepseek-r1:14b 流式对话", ok4, f"{elapsed4:.2f}s | thinking_len={len(th4)} | answer={a4[:60]!r}…")
    except Exception as exc:  # noqa: BLE001
        out["r1_math"] = {"error": str(exc)}
        record("API /chat: deepseek-r1:14b 流式对话", False, f"异常：{exc}")

    passed = sum(1 for r in RESULTS if r["ok"])
    failed = len(RESULTS) - passed
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "url": args.url,
        "summary": {"total": len(RESULTS), "passed": passed, "failed": failed, "checks": RESULTS},
        "details": out,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"总计：{passed}/{len(RESULTS)} 通过，{failed} 失败。结果已保存到 {out_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
