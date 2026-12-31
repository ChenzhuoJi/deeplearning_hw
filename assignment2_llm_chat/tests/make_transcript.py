#!/usr/bin/env python
"""把 results/ 下的 JSON 实测数据汇总成可读的 Markdown 记录 test_transcript.md。

用法：
    python tests/make_transcript.py --results results --out results/test_transcript.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_num(v: Any, nd: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}"
    return str(v)


def clip(text: str, n: int = 600) -> str:
    text = text or ""
    if len(text) <= n:
        return text
    return text[:n].rstrip() + f"\n…（共 {len(text)} 字，此处截取前 {n} 字）"


def fence(text: str) -> str:
    text = (text or "").strip()
    # 用足够长的反引号围栏，避免内容里出现 ``` 破坏 Markdown
    return "````text\n" + text + "\n````"


def section_benchmark(bench: dict[str, Any]) -> list[str]:
    env = bench.get("environment", {})
    lines: list[str] = []
    lines.append("## 2. 真实问答与性能记录（tests/benchmark.py）")
    lines.append("")
    lines.append(f"- 生成时间：{env.get('generated_at', '—')}")
    lines.append(f"- Ollama 服务：{env.get('host', '—')}，版本 {env.get('ollama_version', '—')}")
    lines.append(f"- 平台：{env.get('platform', '—')}，Python {env.get('python', '—')}")
    settings = env.get("settings", {})
    lines.append(
        f"- 统一参数：temperature={settings.get('temperature')}，num_predict={settings.get('num_predict')}，"
        f"num_ctx={settings.get('num_ctx')}，系统提示词：{settings.get('system_prompt')}"
    )
    lines.append("")
    lines.append("模型信息（/api/tags）：")
    lines.append("")
    lines.append("| 模型 | 大小 (GB) | 参数规模 | 量化 | capabilities |")
    lines.append("|---|---:|---|---|---|")
    for m in env.get("models", []):
        d = m.get("details") or {}
        lines.append(
            f"| `{m['name']}` | {m.get('size_gb')} | {d.get('parameter_size', '—')} | "
            f"{d.get('quantization_level', '—')} | {', '.join(m.get('capabilities') or [])} |"
        )
    lines.append("")
    if env.get("gpu"):
        lines.append("GPU 状态（nvidia-smi）：")
        lines.append("")
        lines.append(fence(env["gpu"]))
        lines.append("")

    warmups = env.get("warmup") or []
    if warmups:
        lines.append("冷加载 / 预热记录（基准测试开始前对每个模型发一个极小请求，把模型加载进显存，加载耗时单独记录）：")
        lines.append("")
        lines.append("| 模型 | think 参数 | 墙钟耗时 (s) | 模型加载 load_duration (s) | 首 token (s) | 生成 tokens | 回答 |")
        lines.append("|---|---|---:|---:|---:|---:|---|")
        for w in warmups:
            lines.append(
                f"| `{w.get('model')}` | {w.get('think_param')} | {fmt_num(w.get('wall_time_s'))} | "
                f"{fmt_num(w.get('load_duration_s'))} | {fmt_num(w.get('first_token_s'))} | {w.get('eval_count')} | {str(w.get('content', ''))[:40]!r} |"
            )
        lines.append("")
        if env.get("rerun_note"):
            lines.append(f"> 注：{env['rerun_note']}")
            lines.append("")

    # 汇总表
    lines.append("### 2.1 性能汇总表")
    lines.append("")
    lines.append("| 用例 | 模型 | think 参数 | 轮次 | 总耗时 (s) | 首 token (s) | 生成速度 (tokens/s) | prompt tokens | completion tokens | 模型加载 (s) | 结束原因 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in bench.get("results", []):
        if r.get("skipped") or r.get("error"):
            lines.append(f"| {r.get('id')} | {r.get('model')} | — | — | — | — | — | — | — | — | {r.get('reason') or r.get('error')} |")
            continue
        for t in r.get("turns", []):
            s = t.get("stats", {})
            lines.append(
                f"| {r['id']} | `{r['model']}` | {r.get('think_param')} | {t.get('turn')} | "
                f"{fmt_num(s.get('wall_time_s'))} | {fmt_num(s.get('first_token_s'))} | "
                f"{fmt_num(s.get('tokens_per_second'))} | {s.get('prompt_eval_count', '—')} | "
                f"{s.get('eval_count', '—')} | {fmt_num(s.get('load_duration_s'))} | {s.get('done_reason', '—')} |"
            )
    lines.append("")

    # 每个用例的问答原文
    lines.append("### 2.2 问答原文")
    lines.append("")
    for r in bench.get("results", []):
        if r.get("skipped") or r.get("error"):
            lines.append(f"### {r.get('id')}（跳过：{r.get('reason') or r.get('error')}）")
            lines.append("")
            continue
        lines.append(f"### {r['id']} · `{r['model']}` · {r['category']} · think={r.get('think_param')}")
        lines.append("")
        for t in r.get("turns", []):
            s = t.get("stats", {})
            lines.append(f"#### 第 {t['turn']} 轮")
            lines.append("")
            lines.append(f"**用户**：{t['user']}")
            lines.append("")
            if t.get("thinking"):
                lines.append(f"**思考过程**（{t.get('thinking_chars')} 字，流式 chunk 数 {t.get('stream_chunks')}）：")
                lines.append("")
                lines.append(fence(clip(t["thinking"], 500)))
                lines.append("")
            else:
                lines.append("**思考过程**：无（未产生 thinking 内容）")
                lines.append("")
            lines.append(f"**模型回答**（{t.get('content_chars')} 字）：")
            lines.append("")
            lines.append(fence(t.get("content", "")))
            lines.append("")
            lines.append(
                "**本轮统计**：总耗时 {wall} s ｜ 首 token 延迟 {ttft} s ｜ 生成速度 {speed} tokens/s ｜ "
                "prompt {pt} tokens ｜ completion {ct} tokens ｜ 模型加载 {load} s ｜ 服务端总耗时 {tot} s ｜ "
                "结束原因 `{reason}` ｜ 流式 chunk 数 {chunks} ｜ 发送消息数 {msgs}".format(
                    wall=fmt_num(s.get("wall_time_s")),
                    ttft=fmt_num(s.get("first_token_s")),
                    speed=fmt_num(s.get("tokens_per_second")),
                    pt=s.get("prompt_eval_count", "—"),
                    ct=s.get("eval_count", "—"),
                    load=fmt_num(s.get("load_duration_s")),
                    tot=fmt_num(s.get("total_duration_s")),
                    reason=s.get("done_reason", "—"),
                    chunks=t.get("stream_chunks"),
                    msgs=t.get("messages_sent"),
                )
            )
            lines.append("")
    return lines


def section_checks(title: str, data: dict[str, Any] | None) -> list[str]:
    lines = [f"## {title}", ""]
    if not data:
        lines += ["（未运行 / 无结果文件）", ""]
        return lines
    summary = data.get("summary", {})
    lines.append(f"- 生成时间：{data.get('generated_at', '—')}")
    lines.append(f"- 结果：{summary.get('passed')}/{summary.get('total')} 通过，{summary.get('failed')} 失败")
    lines.append("")
    lines.append("| 检查项 | 结果 | 说明 |")
    lines.append("|---|---|---|")
    for c in summary.get("checks", []):
        detail = str(c.get("detail", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {c.get('name', '').replace('|', '/')} | {'✅ PASS' if c.get('ok') else '❌ FAIL'} | {detail} |")
    lines.append("")
    return lines


def section_gradio(data: dict[str, Any] | None) -> list[str]:
    lines = ["## 5. Gradio 端到端实测详情（tests/test_gradio_api.py）", ""]
    if not data:
        lines += ["（未运行 / 无结果文件）", ""]
        return lines
    details = data.get("details", {})
    for key, label in [
        ("qwen3_turn1", "qwen3:8b 第一轮（普通模式）"),
        ("qwen3_turn2", "qwen3:8b 第二轮（同一会话，多轮上下文）"),
        ("qwen3_think", "qwen3:8b 思考模式（think=True）"),
        ("r1_math", "deepseek-r1:14b 数学推理"),
    ]:
        d = details.get(key)
        if not d:
            continue
        lines.append(f"### {label}")
        lines.append("")
        if d.get("error"):
            lines.append(f"- 错误：{d['error']}")
            lines.append("")
            continue
        lines.append(f"- 耗时：{d.get('elapsed_s')} s")
        if d.get("thinking_len") is not None:
            lines.append(f"- 思考过程长度：{d.get('thinking_len')} 字；开头：{clip(d.get('thinking_head', ''), 200)!r}")
        if d.get("stats_text"):
            lines.append(f"- 统计区文本：{d['stats_text'][:300]}")
        lines.append("- 回答：")
        lines.append("")
        lines.append(fence(d.get("answer", "")))
        lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/test_transcript.md")
    args = ap.parse_args()
    rdir = Path(args.results)
    bench = load(rdir / "benchmark.json")
    verify = load(rdir / "verify_output.json")
    gradio = load(rdir / "gradio_api_test.json")
    log_tail = (rdir / "a2.log").read_text(encoding="utf-8", errors="replace") if (rdir / "a2.log").exists() else None

    lines: list[str] = []
    lines.append("# 实测记录（test_transcript）")
    lines.append("")
    lines.append("> 本文件由 `tests/make_transcript.py` 根据 `benchmark.json`、`verify_output.json`、`gradio_api_test.json` 自动汇总生成；所有数字与回答均来自真实运行结果，未做人工修改。")
    lines.append("")
    lines.append("## 1. 模型信息")
    lines.append("")
    if verify and verify.get("meta", {}).get("models"):
        lines.append("| 模型 | 大小 (GB) | 参数规模 | 量化 | capabilities |")
        lines.append("|---|---:|---|---|---|")
        for m in verify["meta"]["models"]:
            d = m.get("details") or {}
            lines.append(
                f"| `{m['name']}` | {m.get('size_gb')} | {d.get('parameter_size', '—')} | "
                f"{d.get('quantization_level', '—')} | {', '.join(m.get('capabilities') or [])} |"
            )
        lines.append("")
        for k, v in verify["meta"].items():
            if k.startswith("show:") and isinstance(v, dict):
                d = v.get("details") or {}
                lines.append(
                    f"- `{k[5:]}` 的 `/api/show`：family={v.get('family') or d.get('family')}，"
                    f"parameter_size={d.get('parameter_size')}，quantization={d.get('quantization_level')}，"
                    f"capabilities={v.get('capabilities')}，template 开头：`{clip((v.get('template_head') or '').replace(chr(10), ' ⏎ '), 160)}`"
                )
        lines.append("")
    else:
        lines += ["（verify_output.json 缺失）", ""]

    if bench:
        lines += section_benchmark(bench)
    else:
        lines += ["## 2. 真实问答与性能记录", "", "（benchmark.json 缺失）", ""]

    lines += section_checks("3. 后端验证结果（tests/verify_backend.py）", verify)
    lines += section_checks("4. Gradio 端到端测试结果（tests/test_gradio_api.py）", gradio)
    lines += section_gradio(gradio)

    lines.append("## 6. 应用日志尾部（/data/deeplearning_hw/logs/a2.log）")
    lines.append("")
    if log_tail:
        lines.append(fence(log_tail[-3000:]))
    else:
        lines.append("（a2.log 缺失）")
    lines.append("")

    out = Path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"written {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
