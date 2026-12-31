# -*- coding: utf-8 -*-
"""cli_agent.py —— 命令行版本地文档问答 Agent（打印 Agent 轨迹、答案、引用与统计）

用法示例：
    python cli_agent.py "作业4 占总评的百分之多少？"
    python cli_agent.py "问题" --mode vector --top-k 4
    python cli_agent.py "问题" --no-rag --json --json-out results/q_no_rag.json
    python cli_agent.py "问题1" "问题2"          # 依次回答多个问题
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import DEFAULT_MODEL, RAGAgent  # noqa: E402
from rag import DEFAULT_MODE, DEFAULT_TOP_K, RAGIndex  # noqa: E402


def print_result(res: dict) -> None:
    st = res["stats"]
    print("\n" + "=" * 78)
    print("❓ 问题：", res["question"])
    print(f"🧠 模型：{res['model']} ｜ 检索模式：{res['mode']} ｜ RAG：{'开' if res['rag_enabled'] else '关'}")
    print("-" * 78)
    print("🧭 执行轨迹：")
    if not res["steps"]:
        print("    （无步骤）")
    for s in res["steps"]:
        label = s.get("label", s.get("type", ""))
        rnd = f"（第 {s['round']} 轮）" if s.get("round") else ""
        el = f"  ⏱ {s['elapsed']:.2f}s" if s.get("elapsed") else ""
        print(f"  [{s['index']}] {label}{rnd}{el}")
        if s.get("type") == "tool_call" and s.get("tool"):
            args = s.get("args", {})
            print(f"        → {s['tool']}({json.dumps(args, ensure_ascii=False)})")
        else:
            print(f"        → {s.get('summary', '')}")
    print("-" * 78)
    print("💬 最终答案：")
    ans = res.get("answer", "")
    for line in ans.splitlines() or [""]:
        print("    " + line)
    print("-" * 78)
    cits = res.get("citations", [])
    print(f"📎 引用来源（{len(cits)} 条）：")
    if not cits:
        print("    （无）")
    for i, c in enumerate(cits, 1):
        sc = c.get("score")
        vs = c.get("vector_score")
        bs = c.get("bm25_score")
        sc_s = f"{sc:.4f}" if isinstance(sc, (int, float)) else "-"
        extra = []
        if isinstance(vs, (int, float)):
            extra.append(f"余弦={vs:.4f}")
        if isinstance(bs, (int, float)):
            extra.append(f"BM25={bs:.4f}")
        extra_s = (" " + " ".join(extra)) if extra else ""
        snippet = " ".join((c.get("text") or "").split())[:90]
        print(f"  [{i}] {c['chunk_id']}  score={sc_s}{extra_s}  ({c.get('origin', '')})")
        print(f"      {snippet}…")
    print("-" * 78)
    cc = st.get("citation_check", {})
    print(
        f"📊 统计：总耗时 {st['elapsed']:.2f}s ｜ LLM 调用 {st['llm_calls']} 次 ｜ 工具调用 {st['tool_calls']} 次"
        f"（检索类 {st['retrieval_tool_calls']} 次）｜ 命中片段 {st['retrieval_hits']} ｜ 兜底 {'触发' if st['fallback_used'] else '未触发'}"
    )
    tok = f"｜ tokens prompt={st['prompt_tokens']} / completion={st['completion_tokens']}"
    if st.get("tokens_per_second"):
        tok += f" ｜ 生成速度 {st['tokens_per_second']} tok/s"
    print(f"        {tok.strip('｜ ')}")
    if cc.get("count"):
        print(f"        回答内引用 {cc['count']} 条，未匹配 {len(cc.get('unmatched', []))} 条：{cc.get('cited')}")
    print("=" * 78)


def main() -> int:
    ap = argparse.ArgumentParser(description="命令行版本地文档 RAG 问答 Agent")
    ap.add_argument("question", nargs="*", help="要提问的问题（可多个）")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama 对话模型（默认 {DEFAULT_MODEL}）")
    ap.add_argument("--mode", default=DEFAULT_MODE, choices=["hybrid", "vector", "bm25"], help="检索模式（默认 hybrid）")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="检索返回块数（默认 4）")
    ap.add_argument("--max-steps", type=int, default=6, help="最大 Agent 轮数（默认 6）")
    ap.add_argument("--no-rag", action="store_true", help="关闭 RAG 与工具，直接让模型回答（用于对比实验）")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果（日志走 stderr）")
    ap.add_argument("--json-out", default=None, help="把结果 JSON 写入指定文件")
    ap.add_argument("--verbose", action="store_true", help="输出详细日志")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", stream=sys.stderr)

    questions = args.question
    if not questions:
        ap.print_help()
        return 2
    question = " ".join(questions).strip()

    index = None
    if not args.no_rag:
        index = RAGIndex(auto_load=True)
        if not index.is_ready():
            if not args.json:
                print("未找到已有索引，正在自动构建……", file=sys.stderr)
            try:
                index.build_index(verbose=not args.json)
            except Exception as exc:  # noqa: BLE001
                print(f"索引构建失败：{exc}", file=sys.stderr)
                return 1
        if not args.json:
            s = index.summary()
            print(f"📚 已加载索引：{s['docs_count']} 份文档 / {s['chunks']} 个块 / {s['dim']} 维 / 向量模型 {s['embed_model']}")

    agent = RAGAgent(index=index, model=args.model, retrieval_mode=args.mode, top_k=args.top_k,
                     max_steps=args.max_steps, rag_enabled=not args.no_rag, verbose=args.verbose)
    try:
        result = agent.run(question)
    except Exception as exc:  # noqa: BLE001
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result(result)
        if args.json_out:
            print(f"（完整结果已保存到 {args.json_out}）")
    return 0 if result.get("status") != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
