#!/usr/bin/env python
"""作业 2 性能与效果基准测试：对 Qwen3-8B / DeepSeek-R1-14B 跑真实问题并记录统计。

在服务器上运行：
    cd /data/deeplearning_hw/projects/assignment2_llm_chat
    /data/deeplearning_hw/venv/bin/python tests/benchmark.py --out results/benchmark.json

测试参数（与 app.py 默认值一致，保证可比性）：
    temperature = 0.7, num_predict = 4096, num_ctx = 8192, 默认中文系统提示词。
注意：每个用例会先做一次“预热/加载”（由第一个请求承担模型加载耗时），
benchmark.json 中 load_duration_s 字段如实记录了每次请求的模型加载耗时。
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ollama_client import OllamaClient, OllamaError  # noqa: E402
import app as app_mod  # noqa: E402

TEMPERATURE = 0.7
NUM_PREDICT = 4096
NUM_CTX = 8192
SYSTEM_PROMPT = app_mod.DEFAULT_SYSTEM_PROMPT

CASES: list[dict[str, Any]] = [
    {
        "id": "qwen3_knowledge",
        "model": "qwen3:8b",
        "think": False,
        "category": "中文知识问答",
        "turns": ["请用通俗易懂的三句话解释什么是 Transformer 架构，以及它为什么适合处理文本。"],
    },
    {
        "id": "qwen3_math",
        "model": "qwen3:8b",
        "think": False,
        "category": "数学推理",
        "turns": ["鸡兔同笼问题：笼子里共有 35 个头、94 只脚，问鸡和兔各有多少只？请一步步写出推理过程。"],
    },
    {
        "id": "qwen3_multi_turn",
        "model": "qwen3:8b",
        "think": False,
        "category": "多轮对话",
        "turns": [
            "你好，我叫小明，我最喜欢的编程语言是 Python。请记住这两个信息，稍后我会考考你。",
            "我叫什么名字？我最喜欢的编程语言是什么？请直接回答。",
        ],
    },
    {
        "id": "qwen3_math_think",
        "model": "qwen3:8b",
        "think": True,
        "category": "数学推理（思考模式开启）",
        "turns": ["鸡兔同笼问题：笼子里共有 35 个头、94 只脚，问鸡和兔各有多少只？请一步步写出推理过程。"],
    },
    {
        "id": "r1_knowledge",
        "model": "deepseek-r1:14b",
        "think": "auto",
        "category": "中文知识问答",
        "turns": ["请简要说明 TCP 三次握手的过程，以及为什么需要三次而不是两次。"],
    },
    {
        "id": "r1_math",
        "model": "deepseek-r1:14b",
        "think": "auto",
        "category": "数学推理",
        "turns": ["鸡兔同笼问题：笼子里共有 35 个头、94 只脚，问鸡和兔各有多少只？请一步步写出推理过程。"],
    },
    {
        "id": "r1_multi_turn",
        "model": "deepseek-r1:14b",
        "think": "auto",
        "category": "多轮对话",
        "turns": [
            "你好，我叫小红，我正在学习深度学习。请简短回应。",
            "我叫什么名字？我在学习什么？请直接回答。",
        ],
    },
]


def run_case(client: OllamaClient, case: dict[str, Any], caps: dict[str, list[str]]) -> dict[str, Any]:
    model = case["model"]
    supports = "thinking" in caps.get(model, [])
    think_spec = case.get("think", "auto")
    if think_spec == "auto":
        think_param: bool | None = True if supports else None
    else:
        think_param = bool(think_spec) if supports else None

    state: list[dict[str, str]] = []
    turns_out: list[dict[str, Any]] = []
    for idx, user_msg in enumerate(case["turns"], start=1):
        messages = app_mod.build_messages(state, user_msg, SYSTEM_PROMPT)
        options = {"temperature": TEMPERATURE, "num_predict": NUM_PREDICT, "num_ctx": NUM_CTX}
        chunks = 0
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        stats = None
        t0 = time.perf_counter()
        for ch in client.chat_stream(model, messages, think=think_param, options=options):
            chunks += 1
            if ch.content:
                content_parts.append(ch.content)
            if ch.thinking:
                thinking_parts.append(ch.thinking)
            if ch.stats is not None:
                stats = ch.stats
        elapsed = time.perf_counter() - t0
        content = "".join(content_parts).strip()
        thinking = "".join(thinking_parts).strip()
        turn = {
            "turn": idx,
            "user": user_msg,
            "content": content,
            "thinking": thinking,
            "thinking_chars": len(thinking),
            "content_chars": len(content),
            "stream_chunks": chunks,
            "client_elapsed_s": round(elapsed, 3),
            "stats": stats.to_dict() if stats else {},
            "messages_sent": len(messages),
        }
        turns_out.append(turn)
        print(
            f"  [{case['id']} turn {idx}] elapsed={elapsed:.2f}s ttft="
            f"{turn['stats'].get('first_token_s')}s speed={turn['stats'].get('tokens_per_second')} tok/s "
            f"prompt={turn['stats'].get('prompt_eval_count')} completion={turn['stats'].get('eval_count')} "
            f"thinking_chars={len(thinking)} content_chars={len(content)}"
        )
        state.append({"role": "user", "content": user_msg})
        state.append({"role": "assistant", "content": content})

    return {
        "id": case["id"],
        "model": model,
        "category": case["category"],
        "think_param": think_param,
        "turns": turns_out,
    }


def gpu_info() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"(nvidia-smi 不可用: {exc})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark.json"))
    ap.add_argument("--only", default=None, help="只跑指定 id（逗号分隔）")
    args = ap.parse_args()

    client = OllamaClient()
    info: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": client.host,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    try:
        info["ollama_version"] = client.version()
        models = client.list_models()
        info["models"] = [
            {
                "name": m["name"],
                "size_gb": round(m.get("size", 0) / 1e9, 2),
                "details": m.get("details"),
                "capabilities": m.get("capabilities"),
            }
            for m in models
        ]
        caps = {m["name"]: (m.get("capabilities") or []) for m in models}
        installed = set(caps)
    except OllamaError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    info["gpu"] = gpu_info()
    info["settings"] = {
        "system_prompt": SYSTEM_PROMPT,
        "temperature": TEMPERATURE,
        "num_predict": NUM_PREDICT,
        "num_ctx": NUM_CTX,
    }
    print("Ollama:", info["ollama_version"], "| models:", sorted(installed))
    print(info["gpu"])

    only = set(args.only.split(",")) if args.only else None
    selected = [c for c in CASES if (not only or c["id"] in only) and c["model"] in installed]

    # 预热：先对每个模型发一个极小请求，把模型加载进 GPU 显存（冷加载耗时单独记录），
    # 这样后续各用例的耗时反映的是正常的推理速度，而不是磁盘加载时间。
    warmups: list[dict[str, Any]] = []
    for model in sorted({c["model"] for c in selected}):
        w_think: bool | None = True if "thinking" in caps.get(model, []) and model.startswith("deepseek-r1") else (
            False if "thinking" in caps.get(model, []) else None
        )
        print(f"== warmup {model} (think={w_think}) ...")
        t0 = time.perf_counter()
        content, thinking, stats = client.chat(
            model,
            [{"role": "user", "content": "你好，请只回复：好的"}],
            think=w_think,
            options={"temperature": 0.0, "num_predict": 8, "num_ctx": NUM_CTX},
        )
        elapsed = time.perf_counter() - t0
        w = {
            "model": model,
            "think_param": w_think,
            "wall_time_s": round(elapsed, 3),
            "load_duration_s": round(stats.load_duration_s, 3),
            "first_token_s": round(stats.first_token_s, 3) if stats.first_token_s is not None else None,
            "eval_count": stats.eval_count,
            "content": content[:100],
        }
        warmups.append(w)
        print(f"   warmup elapsed={elapsed:.2f}s load_duration={w['load_duration_s']}s content={content[:40]!r}")
    info["warmup"] = warmups

    results: list[dict[str, Any]] = []
    for case in CASES:
        if only and case["id"] not in only:
            continue
        if case["model"] not in installed:
            print(f"SKIP {case['id']}: 模型 {case['model']} 未安装")
            results.append({"id": case["id"], "model": case["model"], "skipped": True, "reason": "模型未安装"})
            continue
        print(f"== {case['id']} ({case['model']}, {case['category']})")
        try:
            results.append(run_case(client, case, caps))
        except OllamaError as exc:
            print(f"  ERROR: {exc}")
            results.append({"id": case["id"], "model": case["model"], "error": str(exc)})

    out = {"environment": info, "results": results}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存到 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
