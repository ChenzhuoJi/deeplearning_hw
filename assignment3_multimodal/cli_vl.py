# -*- coding: utf-8 -*-
"""命令行调用 Qwen3-VL 多模态模型（用于批量测试与复现实验数据）。

示例：
  python cli_vl.py --image samples/receipt_coffee.png \
      --prompt "请提取图片中的全部文字，保持原有结构。" --think off

  python cli_vl.py --image samples/receipt_coffee.png \
      --prompt "请提取图片中的全部文字。" --followup "其中金额最高的商品是什么？金额是多少？"

  python cli_vl.py --image samples/receipt_coffee.png --image samples/receipt_fruit.png \
      --prompt "请对比这两张小票的异同。" --json-out results/compare.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import ollama_vl


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen3-VL 多模态命令行调用")
    ap.add_argument("--image", action="append", default=[], help="图片路径，可重复指定多张")
    ap.add_argument("--prompt", required=True, help="用户问题 / 提示词")
    ap.add_argument("--followup", action="append", default=[], help="多轮追问，可重复指定（会携带历史图片）")
    ap.add_argument("--model", default=ollama_vl.DEFAULT_MODEL)
    ap.add_argument("--think", choices=["on", "off", "auto"], default="off",
                    help="思考模式：on=开启，off=关闭，auto=不传 think 参数（模型默认）")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--num-ctx", type=int, default=int(os.environ.get("VL_NUM_CTX", "8192")))
    ap.add_argument("--host", default=ollama_vl.DEFAULT_HOST)
    ap.add_argument("--json-out", default="", help="把结果写入 JSON 文件")
    ap.add_argument("--quiet-thinking", action="store_true", help="不打印思考过程，只打印正文字数与统计")
    args = ap.parse_args()

    think_param = {"on": True, "off": False, "auto": None}[args.think]
    images = [p for p in args.image if p]
    for p in images:
        if not Path(p).exists():
            print(f"[错误] 图片不存在：{p}", file=sys.stderr)
            return 2

    history: List[Dict[str, Any]] = [{"role": "user", "content": args.prompt, "images": images}]
    options = {
        "temperature": float(args.temperature),
        "num_predict": int(args.max_tokens),
        "num_ctx": int(args.num_ctx),
    }
    turns: List[Dict[str, Any]] = []
    questions = [args.prompt] + list(args.followup)

    for ti, q in enumerate(questions):
        if ti > 0:
            history.append({"role": "user", "content": q, "images": images})
        msgs, metas = ollama_vl.make_ollama_messages(history, system_prompt=ollama_vl.DEFAULT_SYSTEM_PROMPT)
        try:
            res = ollama_vl.chat(msgs, model=args.model, think=think_param, options=options, host=args.host)
        except ollama_vl.OllamaError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 1
        history.append({"role": "assistant", "content": res["content"]})
        turn = {
            "turn": ti + 1,
            "question": q,
            "thinking": res["thinking"],
            "content": res["content"],
            "stats": res["stats"].as_dict(),
            "image_metas": metas if ti == 0 else [],
        }
        turns.append(turn)

        print("=" * 78)
        print(f"[Turn {ti + 1}] Q: {q}")
        if len(images) > ti:
            print(f"[图片] {', '.join(images)}")
        if res["thinking"] and not args.quiet_thinking:
            th = res["thinking"]
            print(f"--- 思考过程（{len(th)} 字，前 400 字）---")
            print(th[:400] + ("…" if len(th) > 400 else ""))
        print("--- 回答 ---")
        print(res["content"])
        st = res["stats"].as_dict()
        print(
            f"--- 统计 --- 耗时 {st['total_s']}s ｜ 首token {st['ttft_s']}s ｜ "
            f"tokens/s {st['tokens_per_s']} ｜ prompt_tokens {st['prompt_eval_count']} ｜ "
            f"生成 tokens {st['eval_count']} ｜ 思考 {st['thinking_chars']} 字 ｜ 正文 {st['content_chars']} 字"
        )

    if args.json_out:
        out = {
            "model": args.model,
            "think": args.think,
            "images": images,
            "options": options,
            "turns": turns,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[saved] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
