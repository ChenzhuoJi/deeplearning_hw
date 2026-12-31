#!/usr/bin/env python
"""作业 2 后端验证脚本：直接调用 ollama_client 与 app.respond 生成器，验证真实模型链路。

在服务器上运行（需先启动 Ollama）：
    cd /data/deeplearning_hw/projects/assignment2_llm_chat
    /data/deeplearning_hw/venv/bin/python tests/verify_backend.py --out results/verify_output.json

覆盖的检查项：
  1. Ollama REST 元信息接口：/api/version、/api/tags、/api/show、/api/ps
  2. 错误处理：不存在的模型、无法连接的 Ollama 地址、app.respond 的模型缺失提示
  3. Qwen3-8B 流式对话：think 关闭 / 开启（思考内容进入 thinking 通道，正文不混入）
  4. DeepSeek-R1-14B 流式对话：思考内容与正文分离（无论服务端走 thinking 字段还是 <think> 标签）
  5. 多轮对话：通过 app.respond 连续两轮，验证第二轮能记住第一轮信息
  6. cli_chat.py 单次提问（--json）子进程调用
  7. clear_all() 清空逻辑
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ollama_client import (  # noqa: E402
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    ThinkTagSplitter,
)

RESULTS: list[dict] = []


def record(name: str, ok: bool, detail: str = "", data: dict | None = None) -> None:
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail, "data": data or {}})
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))


def check_meta(client: OllamaClient) -> dict:
    out: dict = {}
    ver = client.version()
    models = client.list_models()
    out["version"] = ver
    out["models"] = [
        {
            "name": m["name"],
            "size_bytes": m.get("size"),
            "size_gb": round(m.get("size", 0) / 1e9, 2),
            "details": m.get("details"),
            "capabilities": m.get("capabilities"),
        }
        for m in models
    ]
    record("meta: /api/version + /api/tags", bool(ver and models), f"version={ver}, models={[m['name'] for m in models]}", out)

    for m in out["models"]:
        name = m["name"]
        if "completion" not in (m.get("capabilities") or []):
            continue
        info = client.show_model(name)
        keep = {
            k: info.get(k)
            for k in ("family", "families", "parameter_size", "quantization_level", "format", "capabilities", "template")
            if k in info
        }
        keep["details"] = info.get("details")
        keep["model_info_keys"] = sorted((info.get("model_info") or {}).keys())[:40]
        keep["template_head"] = (info.get("template") or "")[:400]
        out[f"show:{name}"] = keep
        record(f"meta: /api/show {name}", True, f"capabilities={keep.get('capabilities')}, details={keep.get('details')}")

    out["ps"] = client.running_models()
    record("meta: /api/ps", True, f"loaded={[m.get('name') for m in out['ps']]}")
    return out


def check_errors(client: OllamaClient) -> dict:
    out: dict = {}
    # 1) 模型不存在
    try:
        list(client.chat_stream("definitely-not-a-model:1b", [{"role": "user", "content": "hi"}]))
        record("error: 不存在的模型应抛 OllamaModelNotFoundError", False, "未抛出异常")
    except OllamaModelNotFoundError as exc:
        out["model_not_found"] = str(exc)
        record("error: 不存在的模型应抛 OllamaModelNotFoundError", True, str(exc)[:80])
    except OllamaError as exc:
        record("error: 不存在的模型应抛 OllamaModelNotFoundError", False, f"抛出了其它 OllamaError: {exc}")

    # 2) 连接失败
    bad = OllamaClient(host="http://127.0.0.1:59999")
    try:
        bad.list_models()
        record("error: 无法连接应抛 OllamaConnectionError", False, "未抛出异常")
    except OllamaConnectionError as exc:
        out["connection_error"] = str(exc)
        record("error: 无法连接应抛 OllamaConnectionError", True, str(exc)[:80])
    except OllamaError as exc:
        record("error: 无法连接应抛 OllamaConnectionError", False, f"抛出了其它 OllamaError: {exc}")

    # 3) app.respond 在模型缺失时给出友好中文提示而不是崩溃
    import app as app_mod

    yields = list(
        app_mod.respond(
            "你好",
            [],
            "definitely-not-a-model:1b",
            app_mod.DEFAULT_SYSTEM_PROMPT,
            0.7,
            256,
            False,
        )
    )
    last = yields[-1]
    chat = last[0]
    ok = bool(chat) and "未安装" in chat[-1]["content"]
    out["app_missing_model_reply"] = chat[-1]["content"] if chat else ""
    record("error: app.respond 模型缺失时返回中文提示", ok, out["app_missing_model_reply"][:80])

    # 4) ThinkTagSplitter 单元测试（含跨 chunk 切分）
    sp = ThinkTagSplitter()
    pieces = ["<thi", "nk>\n先想", "一想</thi", "nk>\n\n答案是 42。"]
    th, ct = "", ""
    for p in pieces:
        a, b = sp.feed(p)
        th += a
        ct += b
    a, b = sp.flush()
    th += a
    ct += b
    ok_split = th.strip() == "先想一想" and ct.strip() == "答案是 42。" and sp.saw_tag
    out["splitter"] = {"thinking": th, "content": ct, "saw_tag": sp.saw_tag}
    record("unit: ThinkTagSplitter 跨 chunk 拆分 <think>", ok_split, f"thinking={th!r}, content={ct!r}")
    return out


def run_app_turn(message, state, model, *, think=False, temperature=0.7, max_new_tokens=1024, system_prompt=None):
    """直接驱动 app.respond 生成器，返回 (last_yield, n_yields, elapsed)."""
    import app as app_mod

    t0 = time.perf_counter()
    yields = []
    for y in app_mod.respond(
        message,
        state,
        model,
        system_prompt if system_prompt is not None else app_mod.DEFAULT_SYSTEM_PROMPT,
        temperature,
        max_new_tokens,
        think,
    ):
        yields.append(y)
    elapsed = time.perf_counter() - t0
    return yields[-1], len(yields), elapsed


def check_app_chat(models: list[str]) -> dict:
    import app as app_mod

    out: dict = {}
    if "qwen3:8b" in models:
        # ---- Qwen3 思考关闭 ----
        last, n, elapsed = run_app_turn("用一句话介绍你自己。", [], "qwen3:8b", think=False, max_new_tokens=512)
        chat, thinking, stats_html, state, textbox = last
        content = chat[-1]["content"]
        stats = app_mod.get_client()  # noqa: F841
        ok = (
            len(chat) == 2
            and chat[0]["role"] == "user"
            and chat[-1]["role"] == "assistant"
            and len(content) > 5
            and "正在生成" not in content
            and len(state) == 2
            and "tokens/s" in stats_html
            and textbox == ""
            and n >= 2
        )
        out["qwen3_think_off"] = {
            "content": content,
            "thinking": thinking,
            "stats_html_len": len(stats_html),
            "n_yields": n,
            "elapsed_s": round(elapsed, 3),
            "state_len": len(state),
        }
        record("app.respond: qwen3:8b think=False 流式产出", ok, f"content={content[:60]!r}… yields={n} elapsed={elapsed:.2f}s")

        # ---- Qwen3 思考开启 ----
        last, n, elapsed = run_app_turn(
            "一个班有 45 名学生，其中 60% 是女生，女生比男生多多少人？请一步步计算。",
            [],
            "qwen3:8b",
            think=True,
            max_new_tokens=1536,
        )
        chat, thinking, stats_html, state, textbox = last
        content = chat[-1]["content"]
        has_thinking = len(thinking) > 20 and "没有产生思考内容" not in thinking
        no_leak = "<think>" not in content and "</think>" not in content
        ok = has_thinking and len(content) > 5 and no_leak and "tokens/s" in stats_html
        out["qwen3_think_on"] = {
            "content": content,
            "thinking_head": thinking[:300],
            "thinking_len": len(thinking),
            "stats_html": stats_html,
            "n_yields": n,
            "elapsed_s": round(elapsed, 3),
        }
        record(
            "app.respond: qwen3:8b think=True 思考过程与正文分离",
            ok,
            f"thinking_len={len(thinking)}, content={content[:50]!r}…",
        )

        # ---- 多轮对话（qwen3）----
        last1, _, _ = run_app_turn(
            "你好，我叫小明，我最喜欢的编程语言是 Python。请记住这两个信息。",
            [],
            "qwen3:8b",
            think=False,
            max_new_tokens=256,
        )
        state1 = last1[3]
        last2, _, elapsed2 = run_app_turn(
            "我叫什么名字？我最喜欢的编程语言是什么？请直接回答。",
            state1,
            "qwen3:8b",
            think=False,
            max_new_tokens=256,
        )
        chat2, _, _, state2, _ = last2
        answer2 = chat2[-1]["content"]
        ok = "小明" in answer2 and "python" in answer2.lower() and len(state2) == 4 and len(chat2) == 4
        out["qwen3_multi_turn"] = {
            "turn1_answer": last1[0][-1]["content"],
            "turn2_question": chat2[2]["content"],
            "turn2_answer": answer2,
            "state_len": len(state2),
            "elapsed2_s": round(elapsed2, 3),
        }
        record("app.respond: qwen3:8b 多轮对话记忆", ok, f"turn2={answer2[:70]!r}…")

        # ---- 清空 ----
        cleared = app_mod.clear_all()
        ok_clear = cleared[0] == [] and cleared[1] == "" and cleared[3] == [] and cleared[4] == ""
        record("app.clear_all(): 清空对话", ok_clear)

    if "deepseek-r1:14b" in models:
        last, n, elapsed = run_app_turn(
            "鸡兔同笼：笼子里共有 35 个头、94 只脚，鸡和兔各有多少只？请写出推理过程。",
            [],
            "deepseek-r1:14b",
            think=False,
            max_new_tokens=3072,
        )
        chat, thinking, stats_html, state, textbox = last
        content = chat[-1]["content"]
        has_thinking = len(thinking) > 20 and "没有产生思考内容" not in thinking
        no_leak = "<think>" not in content and "</think>" not in content
        ok = len(content) > 5 and no_leak and "tokens/s" in stats_html and has_thinking
        out["deepseek_r1_math"] = {
            "content": content,
            "thinking_head": thinking[:400],
            "thinking_len": len(thinking),
            "stats_html": stats_html,
            "n_yields": n,
            "elapsed_s": round(elapsed, 3),
        }
        record(
            "app.respond: deepseek-r1:14b 流式产出（思考与正文分离）",
            ok,
            f"thinking_len={len(thinking)}, content={content[:50]!r}…",
        )

        # 多轮（deepseek-r1）
        last1, _, _ = run_app_turn(
            "你好，我叫小红，我正在学习深度学习。请简短回应。",
            [],
            "deepseek-r1:14b",
            think=False,
            max_new_tokens=1024,
        )
        last2, _, elapsed2 = run_app_turn(
            "我叫什么名字？我在学习什么？请直接回答。",
            last1[3],
            "deepseek-r1:14b",
            think=False,
            max_new_tokens=1024,
        )
        chat2, _, _, state2, _ = last2
        answer2 = chat2[-1]["content"]
        ok = "小红" in answer2 and "深度学习" in answer2 and len(state2) == 4
        out["deepseek_r1_multi_turn"] = {
            "turn1_answer": last1[0][-1]["content"],
            "turn2_answer": answer2,
            "state_len": len(state2),
            "elapsed2_s": round(elapsed2, 3),
        }
        record("app.respond: deepseek-r1:14b 多轮对话记忆", ok, f"turn2={answer2[:70]!r}…")
    return out


def check_cli(model: str) -> dict:
    out: dict = {}
    env = dict(os.environ)
    env.setdefault("OLLAMA_HOST", "http://127.0.0.1:11434")
    # qwen3 关闭思考时直接输出正文；若用 R1（始终思考）需要更大的 max_tokens
    cmd = [sys.executable, str(ROOT / "cli_chat.py"), "-m", model, "--no-think", "--max-tokens", "512", "--json", "-p", "用一句话解释什么是大语言模型。"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=600)
    elapsed = time.perf_counter() - t0
    ok = proc.returncode == 0
    payload = None
    if ok:
        try:
            payload = json.loads(proc.stdout)
            ok = bool(payload.get("content"))
        except Exception as exc:  # noqa: BLE001
            ok = False
            out["parse_error"] = str(exc)
    out.update(
        {
            "cmd": " ".join(cmd),
            "returncode": proc.returncode,
            "elapsed_s": round(elapsed, 3),
            "stderr_tail": proc.stderr[-500:],
            "result": payload,
        }
    )
    record(f"cli_chat.py -p (--json) {model}", ok, f"elapsed={elapsed:.2f}s, content={(payload or {}).get('content', '')[:60]!r}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "verify_output.json"))
    ap.add_argument("--skip-cli", action="store_true")
    args = ap.parse_args()

    client = OllamaClient()
    result: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "host": client.host}

    print("=" * 72)
    print("1) Ollama 元信息接口")
    result["meta"] = check_meta(client)

    chat_models = [m["name"] for m in result["meta"]["models"] if "completion" in (m.get("capabilities") or [])]
    print("=" * 72)
    print("2) 错误处理与单元测试")
    result["errors"] = check_errors(client)

    print("=" * 72)
    print(f"3) app.respond 真实模型测试（可用对话模型：{chat_models}）")
    result["app_chat"] = check_app_chat(chat_models)

    if not args.skip_cli and chat_models:
        print("=" * 72)
        print("4) cli_chat.py 单次提问")
        cli_model = "qwen3:8b" if "qwen3:8b" in chat_models else chat_models[0]
        result["cli"] = check_cli(cli_model)

    passed = sum(1 for r in RESULTS if r["ok"])
    failed = len(RESULTS) - passed
    result["summary"] = {"total": len(RESULTS), "passed": passed, "failed": failed, "checks": RESULTS}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"总计：{passed}/{len(RESULTS)} 通过，{failed} 失败。结果已保存到 {out_path}")
    for r in RESULTS:
        if not r["ok"]:
            print(f"  FAIL: {r['name']} — {r['detail']}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
