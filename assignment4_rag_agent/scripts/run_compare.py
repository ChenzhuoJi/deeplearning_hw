# -*- coding: utf-8 -*-
"""run_compare.py —— 对比实验（真实结果）

实验 A：检索层对比 —— vector（纯余弦） vs bm25 vs hybrid（RRF）在 11 条查询上的 hit@4 / MRR / 关键词覆盖
实验 B：RAG 开 vs 关 —— 用 cli_agent.py --no-rag 实测与 RAG 开启时对比（答案正确性、工具调用、引用）

运行：
    /data/deeplearning_hw/venv/bin/python scripts/run_compare.py [--model qwen3:8b]
输出：
    results/retrieval_compare.json / results/retrieval_compare.md
    results/no_rag_results.json
    results/compare.md
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rag import RAGIndex  # noqa: E402
from run_tests import CASES, eval_checks  # noqa: E402

RESULTS = ROOT / "results"
PYTHON = sys.executable
MODES = ["vector", "bm25", "hybrid"]
TOP_K = 4

RETRIEVAL_QUERIES = [
    {"q": "作业4 占总评成绩的百分比", "expect_sources": ["课程作业说明.md"]},
    {"q": "提交截止时间 迟交 扣分", "expect_sources": ["课程作业说明.md"], "keywords": ["2026 年 1 月 15 日", "10%"]},
    {"q": "qwen3:8b 模型文件大小", "expect_sources": ["本地模型选型与显存估算.md", "Ollama本地部署手册.md"], "keywords": ["5.2"]},
    {"q": "KV Cache 估算 8192 上下文 qwen3:8b", "expect_sources": ["本地模型选型与显存估算.md"], "keywords": ["1.125", "8192"]},
    {"q": "夜间时段 机时 折算 超额 单价", "expect_sources": ["实验室服务器使用规范.docx"], "keywords": ["22:00", "50%"]},
    {"q": "RRF 融合公式 k 取多少", "expect_sources": ["RAG与向量检索笔记.md"], "keywords": ["1 / (k + rank", "60"]},
    {"q": "Ollama 版本号 服务端口 日志路径", "expect_sources": ["Ollama本地部署手册.md"], "keywords": ["0.40.25", "11434"]},
    {"q": "实验报告正文 字数 截图 对比实验要求", "expect_sources": ["课程补充通知.pdf"], "keywords": ["1500", "3000"]},
    {"q": "Transformer base 注意力头数 隐藏维度 d_ff", "expect_sources": ["Transformer原理笔记.md"], "keywords": ["512", "2048"]},
    {"q": "GPU0 不能占用 GPU1 40GB", "expect_sources": ["实验室服务器使用规范.docx", "Ollama本地部署手册.md"], "keywords": ["GPU0", "GPU1"]},
    {"q": "bge-m3 向量维度 与 nomic-embed-text 回退", "expect_sources": ["Ollama本地部署手册.md", "RAG与向量检索笔记.md"], "keywords": ["1024", "768"]},
]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").lower())


def run_retrieval_compare():
    idx = RAGIndex(auto_load=True)
    if not idx.is_ready():
        idx.load()
    summary = idx.summary()
    rows = []
    agg = {m: {"top1": 0, "hit4": 0, "mrr": 0.0, "kw_hit": 0, "kw_total": 0} for m in MODES}
    detail = []
    for qi, item in enumerate(RETRIEVAL_QUERIES, 1):
        entry = {"id": qi, "query": item["q"], "expect_sources": item["expect_sources"],
                 "keywords": item.get("keywords", []), "results": {}}
        for mode in MODES:
            hits = idx.search(item["q"], top_k=TOP_K, mode=mode)
            srcs = [h["source"] for h in hits]
            first_rank = None
            for r, s in enumerate(srcs, 1):
                if s in item["expect_sources"]:
                    first_rank = r
                    break
            top4 = first_rank is not None
            top1 = bool(srcs) and srcs[0] in item["expect_sources"]
            mrr = (1.0 / first_rank) if first_rank else 0.0
            kws = item.get("keywords", [])
            blob = norm(" ".join(h["text"] for h in hits))
            kw_hits = [k for k in kws if norm(k) in blob]
            kw_score = (len(kw_hits) / len(kws)) if kws else None
            agg[mode]["top1"] += int(top1)
            agg[mode]["hit4"] += int(top4)
            agg[mode]["mrr"] += mrr
            if kws:
                agg[mode]["kw_hit"] += 1 if len(kw_hits) == len(kws) else 0
                agg[mode]["kw_total"] += 1
            entry["results"][mode] = {
                "top1_source": srcs[0] if srcs else None,
                "top1_correct": top1,
                "first_expected_rank": first_rank,
                "hit@4": top4,
                "mrr": round(mrr, 4),
                "keywords_expected": kws,
                "keywords_matched": kw_hits,
                "keyword_coverage": round(kw_score, 3) if kw_score is not None else None,
                "hits": [{
                    "chunk_id": h["chunk_id"], "source": h["source"], "score": h["score"],
                    "vector_score": h["vector_score"], "bm25_score": h["bm25_score"],
                } for h in hits],
            }
        detail.append(entry)

    n = len(RETRIEVAL_QUERIES)
    table_rows = []
    for mode in MODES:
        a = agg[mode]
        kw_n = a["kw_total"] or 1
        table_rows.append({
            "mode": mode,
            "top1_acc": round(a["top1"] / n, 4),
            "hit@4": round(a["hit4"] / n, 4),
            "mrr": round(a["mrr"] / n, 4),
            "keyword_coverage@4": round(a["kw_hit"] / kw_n, 4),
            "kw_full_hits": f"{a['kw_hit']}/{a['kw_total']}",
        })
    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "index": summary, "top_k": TOP_K, "query_count": n,
        "summary": table_rows, "queries": detail,
    }
    (RESULTS / "retrieval_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# 对比实验 A：检索层 vector vs bm25 vs hybrid（真实结果）\n",
         f"- 生成时间：{out['generated_at']} ｜ 索引：{summary.get('docs_count')} 文档 / {summary.get('chunks')} 块 / {summary.get('dim')} 维 / 向量模型 `{summary.get('embed_model')}` ｜ top_k={TOP_K}",
         f"- 查询数：{n}；评价指标：Top-1 来源命中率、Hit@4（前 4 个片段中是否包含期望来源文档）、MRR（首个期望来源名次的倒数均值）、关键词完整覆盖率（top4 文本是否包含全部期望关键词）\n",
         "| 检索模式 | Top-1 命中率 | Hit@4 | MRR | 关键词完整覆盖率 | 关键词全命中数 |",
         "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in table_rows:
        L.append(f"| {r['mode']} | {r['top1_acc']*100:.1f}% | {r['hit@4']*100:.1f}% | {r['mrr']:.3f} | {r['keyword_coverage@4']*100:.1f}% | {r['kw_full_hits']} |")
    L.append("")
    L.append("## 逐条查询结果\n")
    L.append("| # | 查询 | 期望来源 | vector | bm25 | hybrid | 关键词 |")
    L.append("| ---: | --- | --- | --- | --- | --- | --- |")
    for e in detail:
        def fmt(m):
            r = e["results"][m]
            fr = r["first_expected_rank"]
            mark = "✅" if fr == 1 else ("⭕" if fr else "❌")
            return f"{mark} rank={fr}" if fr else "❌ 未命中"
        kws = e.get("keywords") or []
        kw_txt = "-"
        if kws:
            kw_txt = " / ".join(f"{m}:{len(e['results'][m]['keywords_matched'])}/{len(kws)}" for m in MODES)
        L.append(f"| {e['id']} | {e['query']} | {', '.join(e['expect_sources'])} | {fmt('vector')} | {fmt('bm25')} | {fmt('hybrid')} | {kw_txt} |")
    L.append("")
    L.append("> 说明：rank 为排名最靠前的期望来源文档在 top4 中的名次（rank=1 表示第一名即命中）；“/”未命中表示前 4 个片段均来自非期望文档。\n")
    (RESULTS / "retrieval_compare.md").write_text("\n".join(L), encoding="utf-8")
    return out, "\n".join(L)


def run_no_rag(model: str, case_ids):
    picked = [c for c in CASES if c["id"] in case_ids]
    out_cases = []
    no_rag_dir = RESULTS / "no_rag_cases"
    no_rag_dir.mkdir(parents=True, exist_ok=True)
    for case in picked:
        out_json = no_rag_dir / f"{case['id']}_norag.json"
        cmd = [PYTHON, str(ROOT / "cli_agent.py"), case["question"], "--model", model, "--no-rag",
               "--json", "--json-out", str(out_json)]
        print(f"[no-rag] {case['id']} ...", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        wall = time.time() - t0
        (no_rag_dir / f"{case['id']}_norag.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        res = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {
            "question": case["question"], "answer": "", "steps": [], "citations": [], "stats": {}, "status": "error"}
        res["_wall_seconds"] = round(wall, 2)
        checks = eval_checks(case, res)
        # 去掉依赖 RAG 的检查（工具、引用来源），只保留答案事实核对
        answer_checks = [c for c in checks if not c["label"].startswith(("自主调用", "调用了", "引用来源"))]
        out_cases.append({"case": case, "result": res, "checks": checks, "answer_checks": answer_checks})
        passed = sum(1 for c in answer_checks if c["ok"])
        print(f"          elapsed={res.get('stats', {}).get('elapsed')}s answer_checks={passed}/{len(answer_checks)}", flush=True)
    data = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "model": model, "cases": out_cases}
    (RESULTS / "no_rag_results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def render_compare(retrieval_md: str, no_rag_data: dict):
    # 读取 RAG 开启的测试结果（若存在）
    rag_map = {}
    tc_path = RESULTS / "test_cases.json"
    if tc_path.exists():
        try:
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            for c in tc.get("cases", []):
                rag_map[c["case"]["id"]] = c
        except Exception:
            pass
    L = ["# 对比实验记录（真实运行结果）\n", retrieval_md, ""]
    L.append("---\n")
    L.append("# 对比实验 B：RAG 开 vs 关（qwen3:8b 直接回答）\n")
    L.append(f"- 生成时间：{no_rag_data['generated_at']} ｜ 模型：`{no_rag_data['model']}` ｜ 关闭方式：`cli_agent.py --no-rag`（不提供工具与文档，直接调用 Ollama /api/chat）\n")
    L.append("| 用例 | 问题 | 模式 | 耗时(s) | LLM调用 | 工具调用 | 引用数 | 答案事实核对 | 答案摘要 |")
    L.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    for co in no_rag_data["cases"]:
        case, res = co["case"], co["result"]
        st = res.get("stats") or {}
        ans_chk = co["answer_checks"]
        passed = sum(1 for c in ans_chk if c["ok"])
        summary_txt = " ".join((res.get("answer") or "").split())[:120].replace("|", "\\|")
        L.append(f"| {case['id']} | {case['question'][:34]}… | RAG 关 | {st.get('elapsed', 0):.2f} | {st.get('llm_calls', 0)} | {st.get('tool_calls', 0)} | {len(res.get('citations') or [])} | {passed}/{len(ans_chk)} | {summary_txt}… |")
        rc = rag_map.get(case["id"])
        if rc:
            r2 = rc["result"]
            s2 = r2.get("stats") or {}
            p2 = sum(1 for c in rc["checks"] if c["ok"])
            L.append(f"| {case['id']} | 同上 | RAG 开 | {s2.get('elapsed', 0):.2f} | {s2.get('llm_calls', 0)} | {s2.get('tool_calls', 0)} | {len(r2.get('citations') or [])} | {p2}/{len(rc['checks'])}（含工具/引用项） | — |")
    L.append("")
    L.append("## RAG 关时各用例的真实回答摘录\n")
    for co in no_rag_data["cases"]:
        case, res = co["case"], co["result"]
        L.append(f"### {case['id']}：{case['category']}\n")
        L.append(f"**问题**：{case['question']}\n")
        L.append("**关闭 RAG 的回答**：\n")
        for line in (res.get("answer") or "").splitlines() or [""]:
            L.append(f"> {line}")
        L.append("")
        L.append("**核对**：")
        for c in co["answer_checks"]:
            L.append(f"- {'✅' if c['ok'] else '❌'} {c['label']}（证据：{str(c['evidence'])[:90]}）")
        L.append("")
    (RESULTS / "compare.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--skip-no-rag", action="store_true")
    ap.add_argument("--no-rag-ids", default="case1_single_hop,case2_multi_hop,case3_calculator,case5_unrelated")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    ret, ret_md = run_retrieval_compare()
    print("[retrieval] summary:")
    for r in ret["summary"]:
        print("   ", r)
    if args.skip_no_rag:
        (RESULTS / "compare.md").write_text("# 对比实验记录\n\n" + ret_md + "\n", encoding="utf-8")
        return
    ids = [x.strip() for x in args.no_rag_ids.split(",") if x.strip()]
    no_rag = run_no_rag(args.model, ids)
    render_compare(ret_md, no_rag)
    print("[done] wrote results/retrieval_compare.{json,md}, results/no_rag_results.json, results/compare.md")


if __name__ == "__main__":
    main()
