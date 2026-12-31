# -*- coding: utf-8 -*-
"""probe_qwen3_tools.py —— 实测 qwen3:8b 在 Ollama /api/chat 下的 tool calling 返回格式（带 think=false）。

用法：/data/deeplearning_hw/venv/bin/python scripts/probe_qwen3_tools.py
输出：标准输出（可重定向到 results/qwen3_probe.log）
"""
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import TOOL_SCHEMAS  # noqa: E402

BASE = "http://127.0.0.1:11434"
MODEL = "qwen3:8b"


def chat(messages, tools=None, think=False):
    payload = {
        "model": MODEL, "messages": messages, "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 8192},
    }
    if think is not None:
        payload["think"] = think
    if tools:
        payload["tools"] = tools
    t0 = time.time()
    r = requests.post(f"{BASE}/api/chat", json=payload, timeout=300)
    elapsed = time.time() - t0
    print(f"--- HTTP {r.status_code}, elapsed={elapsed:.2f}s, think={think}")
    data = r.json()
    return data, elapsed


def show(data):
    msg = data.get("message", {})
    print("message keys:", list(msg.keys()))
    print("role:", msg.get("role"))
    print("content[:300]:", repr((msg.get("content") or "")[:300]))
    if msg.get("thinking"):
        print("thinking[:200]:", repr(str(msg.get("thinking"))[:200]))
    print("tool_calls:", json.dumps(msg.get("tool_calls"), ensure_ascii=False)[:1200])
    print("eval_count:", data.get("eval_count"), "prompt_eval_count:", data.get("prompt_eval_count"),
          "eval_duration_ms:", round((data.get("eval_duration") or 0) / 1e6, 1),
          "total_duration_ms:", round((data.get("total_duration") or 0) / 1e6, 1))


def main():
    print("== tags ==")
    tags = requests.get(f"{BASE}/api/tags", timeout=10).json()
    for m in tags.get("models", []):
        print(" ", m["name"], round(m["size"] / 1e9, 3), "GB", m.get("details", {}).get("parameter_size"),
              m.get("details", {}).get("quantization_level"))

    print("\n== probe 1: simple question + tools + think=false ==")
    msgs = [
        {"role": "system", "content": "你是本地文档问答助手。回答文档问题前必须先调用 search_documents 检索，引用格式 [来源: 文件名#块号]。"},
        {"role": "user", "content": "作业4 占总评成绩的百分之多少？"},
    ]
    data1, _ = chat(msgs, tools=TOOL_SCHEMAS, think=False)
    show(data1)
    msg1 = data1.get("message", {})
    tcs = msg1.get("tool_calls") or []
    if tcs:
        tc = tcs[0]
        name = tc["function"]["name"]
        args = tc["function"]["arguments"]
        print("\n== probe 2: feed a fake tool result and ask for final answer ==")
        tool_content = json.dumps({
            "ok": True, "query": "作业4 占总评成绩的百分之多少", "mode": "hybrid", "count": 1,
            "hits": [{"chunk_id": "课程作业说明.md#1", "source": "课程作业说明.md",
                      "text": "本学期共布置 4 次上机作业……作业4 占 20%。"}],
            "note": "引用时请使用 chunk_id 字段，格式为 [来源: 文件名#块号]。",
        }, ensure_ascii=False)
        msgs2 = msgs + [
            {"role": "assistant", "content": msg1.get("content") or "", "tool_calls": tcs},
            {"role": "tool", "tool_name": name, "content": tool_content},
        ]
        data2, _ = chat(msgs2, tools=TOOL_SCHEMAS, think=False)
        show(data2)
    else:
        print("!! 模型没有返回 tool_calls，检查 think=false 或模型版本")


if __name__ == "__main__":
    main()
