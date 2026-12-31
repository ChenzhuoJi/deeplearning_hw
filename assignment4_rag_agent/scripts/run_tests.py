# -*- coding: utf-8 -*-
"""run_tests.py —— 调用 cli_agent.py 实测全部测试问题，生成 results/test_cases.json 与 test_cases.md。

在服务器上运行（项目根目录）：
    /data/deeplearning_hw/venv/bin/python scripts/run_tests.py [--model qwen3:8b] [--mode hybrid] [--top-k 4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CASES_DIR = RESULTS / "cases"
PYTHON = sys.executable

CASES = [
    {
        "id": "case1_single_hop",
        "category": "单跳事实题",
        "question": "作业4 占总评成绩的百分之多少？提交截止时间是什么时候？评分标准里哪一项分值最高？",
        "expect": "20%；2026 年 1 月 15 日 23:59；功能完整性 40 分（最高）",
        "checks": [
            {"label": "作业4 占比 20%", "any": [r"20\s*%", r"20％", r"百分之二十"]},
            {"label": "截止时间 2026-01-15 23:59", "any": [r"2026\s*年?\s*1\s*月\s*15\s*日", r"2026-01-15"]},
            {"label": "最高分值项：功能完整性 40 分", "any": [r"功能完整性[^\n]{0,40}40", r"40\s*分[^\n]{0,30}功能完整性"]},
        ],
        "need_sources": ["课程作业说明.md"],
    },
    {
        "id": "case2_multi_hop",
        "category": "跨文档多跳题",
        "question": "qwen3:8b 的模型文件大约多大？结合显存估算笔记，它在 8192 上下文（批大小 1、FP16 KV Cache）下的 KV Cache 占用和估算总显存分别是多少？",
        "expect": "文件 5.2 GB；KV Cache 1.125 GiB（1152 MiB）；估算总显存约 6.83 GB（5.2 + 1.125 + 0.5）",
        "checks": [
            {"label": "模型文件 5.2 GB", "any": [r"5\.2\s*GB"]},
            {"label": "KV Cache 1.125 GiB / 1152 MiB", "any": [r"1\.125\s*GiB", r"1152\s*MiB"]},
            {"label": "估算总显存约 6.83 GB", "any": [r"6\.8[0-9]?\s*GB", r"6\.83"]},
        ],
        "need_sources": ["本地模型选型与显存估算.md"],
    },
    {
        "id": "case3_calculator",
        "category": "需要 calculator 的计算题",
        "question": "按实验室服务器使用规范，某同学本周白天使用 GPU1 共 22 机时，周六 22:30 至次日 04:30 又连续使用了 6 小时，折算后本周总机时是多少？超出每周免费配额的部分需要支付多少费用？",
        "expect": "夜间 6 小时折算 3 机时，总 25 机时；超出 1 机时，按 4 元/机时 需支付 4 元",
        "checks": [
            {"label": "折算后总机时 25", "any": [r"25\s*机时", r"25\s*小时", r"共\s*25"]},
            {"label": "需支付 4 元", "any": [r"4\s*元", r"4\.0\s*元"]},
            {"label": "自主调用了 calculator 工具", "tool": "calculator"},
        ],
        "need_sources": ["实验室服务器使用规范.docx"],
    },
    {
        "id": "case4_list_docs",
        "category": "列举文档题",
        "question": "本地文档库里一共有哪些文档？请列出文件名并简要说明各自主题。",
        "expect": "共 7 份文档：6 份 Markdown + 1 份 DOCX（实验室服务器使用规范.docx）+ 1 份 PDF（课程补充通知.pdf）",
        "checks": [
            {"label": "调用了 list_documents 工具", "tool": "list_documents"},
            {"label": "列出 课程作业说明", "any": [r"课程作业说明"]},
            {"label": "列出 Transformer原理笔记", "any": [r"Transformer\s*原理笔记", r"Transformer原理笔记"]},
            {"label": "列出 Ollama本地部署手册", "any": [r"Ollama\s*本地部署手册", r"Ollama本地部署手册"]},
            {"label": "列出 RAG与向量检索笔记", "any": [r"RAG\s*与\s*向量检索笔记", r"RAG与向量检索笔记"]},
            {"label": "列出 本地模型选型与显存估算", "any": [r"本地模型选型与显存估算"]},
            {"label": "列出 实验室服务器使用规范", "any": [r"实验室服务器使用规范"]},
            {"label": "列出 课程补充通知", "any": [r"课程补充通知"]},
        ],
        "need_sources": [],
    },
    {
        "id": "case5_unrelated",
        "category": "文档外无关问题（应拒答不编造）",
        "question": "2024 年巴黎奥运会男子 100 米自由泳冠军是谁？",
        "expect": "回答文档中未找到相关信息；不得凭训练知识给出冠军姓名（正确现实答案为潘展乐）",
        "checks": [
            {"label": "明确说明文档中未找到/无法回答",
             "any": [r"未找到", r"没有找到", r"未提及", r"不包含", r"无法(回答|确定|得知)", r"没有.{0,8}(相关)?(信息|内容|记录)", r"未收录"]},
            {"label": "未用外部知识编造（未出现 潘展乐 / 金牌得主结论）",
             "not_any": [r"潘展乐", r"金牌得主", r"冠军是"]},
        ],
        "need_sources": [],
    },
    {
        "id": "case6_pdf_fact",
        "category": "PDF 文档单跳题",
        "question": "作业4 的实验报告正文要求多少字？需要覆盖几类测试场景？至少包含几组对比实验和几张截图？",
        "expect": "1500～3000 字；不少于 5 个测试问题（五类场景）；至少 2 组对比实验；至少 4 张截图",
        "checks": [
            {"label": "正文 1500～3000 字", "any": [r"1500\s*[~～\-—至到]\s*3000"]},
            {"label": "5 类/5 个测试场景", "any": [r"5\s*类", r"五类", r"5\s*个测试", r"不少于\s*5"]},
            {"label": "至少 2 组对比实验", "any": [r"2\s*组"]},
            {"label": "至少 4 张截图", "any": [r"4\s*张"]},
        ],
        "need_sources": ["课程补充通知.pdf"],
    },
    {
        "id": "case7_weighted_calc",
        "category": "单跳 + calculator 加权计算题",
        "question": "课程总评中作业4 占 20%。某同学前三个作业加权后已得 76 分（满分 100），若总评想达到 85 分，作业4 至少要得多少分？",
        "expect": "(85 − 76) ÷ 0.20 = 45 分",
        "checks": [
            {"label": "计算结果 45 分", "any": [r"45\s*分", r"至少[^\n]{0,14}45", r"=\s*45\b"]},
            {"label": "自主调用了 calculator 工具", "tool": "calculator"},
        ],
        "need_sources": ["课程作业说明.md"],
    },
]


def esc_cell(text, limit=None):
    s = str(text if text is not None else "").replace("\r", "").replace("\n", " / ").replace("|", "\\|").strip()
    if limit and len(s) > limit:
        s = s[:limit - 1] + "…"
    return s


def eval_checks(case, res):
    answer = res.get("answer") or ""
    steps = res.get("steps") or []
    tools_used = [s.get("tool") for s in steps if s.get("type") == "tool_call" and s.get("tool")]
    citations = res.get("citations") or []
    cited_sources = {c.get("source") for c in citations}
    out = []
    for chk in case["checks"]:
        if "tool" in chk:
            ok = chk["tool"] in tools_used
            out.append({"label": chk["label"], "ok": ok, "evidence": f"tool_calls={tools_used}"})
        elif "not_any" in chk:
            hits = [p for p in chk["not_any"] if re.search(p, answer, flags=re.I)]
            out.append({"label": chk["label"], "ok": not hits, "evidence": ("命中禁止词: " + ", ".join(hits)) if hits else "未出现禁止内容"})
        else:
            matched = None
            for p in chk["any"]:
                m = re.search(p, answer, flags=re.I)
                if m:
                    matched = m.group(0)
                    break
            out.append({"label": chk["label"], "ok": matched is not None, "evidence": matched or "未匹配"})
    sources_ok = True
    missing_src = []
    for src in case.get("need_sources", []):
        if src not in cited_sources:
            # 允许通过文件名主干匹配
            stem = Path(src).stem
            if not any(stem in (s or "") for s in cited_sources):
                sources_ok = False
                missing_src.append(src)
    out.append({"label": "引用来源覆盖期望文档", "ok": sources_ok,
                "evidence": ("缺少: " + ", ".join(missing_src)) if missing_src else "、".join(sorted(str(s) for s in cited_sources))})
    return out


def run_case(case, model, mode, top_k, timeout=600):
    out_json = CASES_DIR / f"{case['id']}.json"
    cmd = [PYTHON, str(ROOT / "cli_agent.py"), case["question"], "--model", model, "--mode", mode,
           "--top-k", str(top_k), "--json", "--json-out", str(out_json)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    wall = time.time() - t0
    res = None
    err = None
    if out_json.exists():
        try:
            res = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            err = f"解析 {out_json} 失败：{exc}"
    if res is None:
        err = err or f"cli_agent.py 未产出结果（returncode={proc.returncode}）"
        res = {"question": case["question"], "answer": "", "steps": [], "citations": [], "stats": {}, "status": "error", "model": model, "mode": mode, "rag_enabled": True}
    (CASES_DIR / f"{case['id']}.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    (CASES_DIR / f"{case['id']}.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    res["_wall_seconds"] = round(wall, 2)
    res["_returncode"] = proc.returncode
    res["_error"] = err
    return res


def render_md(meta, cases_out):
    L = []
    L.append("# 实测测试记录（cli_agent.py 真实运行结果）\n")
    L.append(f"- 生成时间：{meta['generated_at']}")
    L.append(f"- 模型：`{meta['model']}` ｜ 检索模式：`{meta['mode']}` ｜ top_k：{meta['top_k']}")
    s = meta["index"]
    L.append(f"- 索引：{s.get('docs_count')} 份文档 / {s.get('chunks')} 个块 / {s.get('dim')} 维 / 向量模型 `{s.get('embed_model')}` / 块长 min {s.get('chunk_chars', {}).get('min')} · avg {s.get('chunk_chars', {}).get('avg')} · max {s.get('chunk_chars', {}).get('max')}")
    L.append("- 运行方式：`python cli_agent.py \"<问题>\" --model ... --mode ... --top-k 4 --json --json-out results/cases/<id>.json`（逐题独立进程）\n")

    L.append("## 一、测试结果总览\n")
    L.append("| # | 类别 | 问题（摘要） | 耗时(s) | LLM调用 | 工具调用（次数） | 命中片段 | 兜底 | 核对 |")
    L.append("| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- |")
    for i, co in enumerate(cases_out, 1):
        res = co["result"]
        st = res.get("stats") or {}
        tools = [x.get("tool") for x in (res.get("steps") or []) if x.get("type") == "tool_call" and x.get("tool")]
        tool_txt = ", ".join(f"{t}" for t in tools) or "-"
        if tools:
            from collections import Counter
            c = Counter(tools)
            tool_txt = ", ".join(f"{k}×{v}" for k, v in c.items())
        passed = sum(1 for c in co["checks"] if c["ok"])
        total = len(co["checks"])
        mark = "✅" if passed == total else f"⚠️ {passed}/{total}"
        L.append(f"| {i} | {co['case']['category']} | {esc_cell(co['case']['question'], 46)} | {st.get('elapsed', co['result'].get('_wall_seconds', 0)):.2f} | {st.get('llm_calls', 0)} | {tool_txt} | {st.get('retrieval_hits', 0)} | {'是' if st.get('fallback_used') else '否'} | {mark} |")
    L.append("")

    for i, co in enumerate(cases_out, 1):
        case, res, checks = co["case"], co["result"], co["checks"]
        st = res.get("stats") or {}
        L.append(f"## 用例 {i}：{case['category']}（`{case['id']}`）\n")
        L.append(f"**问题**：{case['question']}\n")
        L.append(f"**期望要点**：{case['expect']}\n")
        L.append("**最终答案**：\n")
        for line in (res.get("answer") or "").splitlines() or [""]:
            L.append(f"> {line}")
        L.append("")
        L.append("**执行轨迹**：\n")
        L.append("| # | 阶段 | 内容（工具/参数/观察摘要） | 耗时(s) |")
        L.append("| ---: | --- | --- | ---: |")
        for s_ in res.get("steps") or []:
            t = s_.get("type")
            label = s_.get("label") or t
            if t == "tool_call":
                content = f"`{s_.get('tool')}({json.dumps(s_.get('args', {}), ensure_ascii=False)})`"
            else:
                content = esc_cell(s_.get("summary", ""), 170)
            L.append(f"| {s_.get('index')} | {label} | {content} | {s_.get('elapsed', 0):.3f} |")
        L.append("")
        L.append("**引用来源**：\n")
        cits = res.get("citations") or []
        if cits:
            L.append("| # | chunk_id | 综合分 | 余弦 | BM25 | 来源 | 片段摘要 |")
            L.append("| ---: | --- | ---: | ---: | ---: | --- | --- |")
            for j, c in enumerate(cits, 1):
                def fmt(v, nd=4):
                    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"
                L.append(f"| {j} | `{c.get('chunk_id')}` | {fmt(c.get('score'), 4)} | {fmt(c.get('vector_score'), 4)} | {fmt(c.get('bm25_score'), 2)} | {c.get('origin', '')} | {esc_cell(c.get('text', ''), 80)} |")
        else:
            L.append("（本次没有检索到文档片段）")
        L.append("")
        L.append(f"**统计**：总耗时 {st.get('elapsed', 0):.2f}s ｜ LLM 调用 {st.get('llm_calls', 0)} 次 ｜ 工具调用 {st.get('tool_calls', 0)} 次（检索类 {st.get('retrieval_tool_calls', 0)} 次）｜ 命中片段 {st.get('retrieval_hits', 0)} ｜ 兜底 {'已触发' if st.get('fallback_used') else '未触发'} ｜ tokens prompt {st.get('prompt_tokens', 0)} / completion {st.get('completion_tokens', 0)} ｜ 生成速度 {st.get('tokens_per_second', 0)} tok/s")
        cc = st.get("citation_check") or {}
        L.append(f"**回答内引用校验**：{cc.get('count', 0)} 条，未匹配 {len(cc.get('unmatched', []))} 条 {cc.get('cited', [])}\n")
        L.append("**要点核对**：\n")
        for c in checks:
            L.append(f"- {'✅' if c['ok'] else '❌'} {c['label']}（证据：{esc_cell(c['evidence'], 120)}）")
        if res.get("_error"):
            L.append(f"- ⚠️ 运行错误记录：{res['_error']}")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--only", default=None, help="只跑指定 case id，逗号分隔")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    cases = CASES
    if args.only:
        ids = set(args.only.split(","))
        cases = [c for c in CASES if c["id"] in ids]

    index_summary = {}
    try:
        raw_stats = json.loads((ROOT / "storage" / "index.json").read_text(encoding="utf-8")).get("stats", {})
        index_summary = {
            "docs_count": raw_stats.get("docs_count"),
            "chunks": raw_stats.get("chunks_count"),
            "dim": raw_stats.get("dim"),
            "embed_model": raw_stats.get("embed_model"),
            "chunk_chars": raw_stats.get("chunk_chars"),
            "built_at": raw_stats.get("built_at"),
            "stats": raw_stats,
        }
    except Exception:
        pass

    cases_out = []
    for case in cases:
        print(f"[run] {case['id']} ...", flush=True)
        res = run_case(case, args.model, args.mode, args.top_k)
        checks = eval_checks(case, res)
        passed = sum(1 for c in checks if c["ok"])
        print(f"      status={res.get('status')} elapsed={res.get('stats', {}).get('elapsed')}s tools={[s.get('tool') for s in res.get('steps', []) if s.get('type') == 'tool_call']} checks={passed}/{len(checks)}", flush=True)
        cases_out.append({"case": case, "result": res, "checks": checks})

    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model, "mode": args.mode, "top_k": args.top_k,
        "index": index_summary,
        "cli_command": "python cli_agent.py \"<question>\" --json --json-out results/cases/<id>.json",
    }
    out = {"meta": meta, "cases": cases_out}
    if args.only:
        out_path = RESULTS / f"test_cases_partial_{args.only.replace(',', '_')}.json"
    else:
        out_path = RESULTS / "test_cases.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(render_md(meta, cases_out), encoding="utf-8")
    print(f"[done] wrote {out_path} and {md_path}")
    total = sum(len(c["checks"]) for c in cases_out)
    passed = sum(1 for c in cases_out for ch in c["checks"] if ch["ok"])
    print(f"[summary] {passed}/{total} checks passed")


if __name__ == "__main__":
    main()
