# -*- coding: utf-8 -*-
"""app.py —— Gradio 6 中文界面：本地文档问答 Agent（LocalDocsAgent）

启动（服务器 tmux 会话 a4，端口 7862）：
    python app.py --host 127.0.0.1 --port 7862

界面功能：
  - 左侧：多轮对话 Chatbot、问题输入、发送/清空、5 个示例问题按钮
  - 右侧：执行轨迹（逐步显示决策→工具调用→观察→最终答案）、引用来源、文档管理（上传/重建索引/文档列表）、设置（模型/检索模式/top_k/RAG 开关）与统计
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import logging
import os
import shutil
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent import RAGAgent  # noqa: E402
from rag import (  # noqa: E402
    DEFAULT_DOCS_DIR, DEFAULT_EMBED_FALLBACK, DEFAULT_EMBED_MODEL, DEFAULT_STORAGE_DIR, RAGIndex,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", stream=sys.stdout)
logger = logging.getLogger("app")

DOCS_DIR = Path(DEFAULT_DOCS_DIR)
STORAGE_DIR = Path(DEFAULT_STORAGE_DIR)
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "bge-m3")
EMBED_FALLBACK = os.getenv("RAG_EMBED_FALLBACK", "nomic-embed-text") or DEFAULT_EMBED_FALLBACK
ALLOWED_UPLOAD = {".md", ".markdown", ".txt", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

MODEL_CHOICES = ["qwen3:8b", "deepseek-r1:14b"]
MODE_CHOICES = ["hybrid", "vector", "bm25"]

EXAMPLES = [
    ("单跳事实", "作业4 占总评成绩的百分之多少？提交截止时间是什么时候？评分标准里哪一项分值最高？"),
    ("跨文档多跳", "qwen3:8b 的模型文件大约多大？结合显存估算笔记，它在 8192 上下文（批大小 1、FP16 KV Cache）下的 KV Cache 占用和估算总显存分别是多少？"),
    ("需要计算", "按实验室服务器使用规范，某同学本周白天使用 GPU1 共 22 机时，周六 22:30 至次日 04:30 又连续使用了 6 小时，折算后本周总机时是多少？超出每周免费配额的部分需要支付多少费用？"),
    ("列举文档", "本地文档库里一共有哪些文档？请列出文件名并简要说明各自主题。"),
    ("无关问题", "2024 年巴黎奥运会男子 100 米自由泳冠军是谁？"),
]

STATE: Dict[str, Any] = {"index": None, "index_error": None}
LOCK = threading.RLock()

IDLE_TRACE = (
    '<div class="sw-block-title">执行轨迹</div>'
    '<div class="sw-idle">发送问题后，这里显示智能体的决策、工具调用、观察与最终答案。</div>'
)
IDLE_CITATIONS = '<div class="sw-block-title">引用来源</div><div class="sw-idle">暂无引用</div>'


# ============================================================================
# 索引管理
# ============================================================================
def get_index(rebuild: bool = False) -> RAGIndex:
    """加载已有索引；不存在或 rebuild=True 时重建。失败会抛出异常由调用方捕获。"""
    with LOCK:
        cur = STATE.get("index")
        if not rebuild and cur is not None and cur.is_ready():
            return cur
        idx = RAGIndex(docs_dir=DOCS_DIR, storage_dir=STORAGE_DIR,
                       embed_model=EMBED_MODEL, embed_fallback=EMBED_FALLBACK, auto_load=False)
        if rebuild:
            logger.info("开始重建索引（docs_dir=%s）……", DOCS_DIR)
            idx.build_index(verbose=True)
            STATE["index"] = idx
            STATE["index_error"] = None
            return idx
        try:
            idx.load()
        except Exception as exc:  # 无索引或索引损坏 -> 自动构建
            logger.info("未找到可用索引（%s），自动构建……", exc)
            idx = RAGIndex(docs_dir=DOCS_DIR, storage_dir=STORAGE_DIR,
                           embed_model=EMBED_MODEL, embed_fallback=EMBED_FALLBACK, auto_load=False)
            idx.build_index(verbose=True)
        STATE["index"] = idx
        STATE["index_error"] = None
        return idx


def safe_init_state() -> None:
    try:
        get_index(rebuild=False)
    except Exception as exc:  # noqa: BLE001
        STATE["index_error"] = str(exc)
        logger.warning("启动时索引初始化失败：%s", exc)


# ============================================================================
# Markdown 渲染工具
# ============================================================================
def _short(text: Any, limit: int = 200) -> str:
    s = str(text if text is not None else "").replace("\r", "").strip()
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _compact_json(obj: Any, limit: int = 170) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False)
    except Exception:
        s = str(obj)
    s = s.replace("\n", " ")
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _esc(v: Any) -> str:
    return html_lib.escape(str(v if v is not None else ""))


def _stat_cell(label: str, value: str, unit: str = "") -> str:
    u = f"<span>{_esc(unit)}</span>" if unit else ""
    return f'<div class="sw-stat"><div class="sw-stat-k">{_esc(label)}</div><div class="sw-stat-v">{_esc(value)}{u}</div></div>'


def render_index_status() -> str:
    idx: Optional[RAGIndex] = STATE.get("index")
    if idx is None or not idx.is_ready():
        err = STATE.get("index_error") or "索引尚未构建"
        return ('<div class="sw-block-title">索引</div>'
                f'<div class="sw-note">不可用：{_esc(_short(err, 200))}</div>')
    s = idx.summary()
    rows = [
        ("文档", f"{s['docs_count']} 份"),
        ("块", f"{s['chunks']} 块"),
        ("向量维度", f"{s['dim']}"),
        ("向量模型", f"{s['embed_model']}"),
        ("构建时间", str(s.get("built_at", "-")).replace("T", " ")[:19]),
    ]
    tr = "".join(f'<tr><th>{_esc(k)}</th><td><b>{_esc(v)}</b></td></tr>' for k, v in rows)
    return f'<div class="sw-block-title">索引</div><table class="sw-table sw-kv">{tr}</table>'


def render_docs_list() -> str:
    idx: Optional[RAGIndex] = STATE.get("index")
    if idx is None or not idx.is_ready():
        return '<div class="sw-idle">暂无已索引文档。</div>'
    docs = idx.list_docs()
    head = '<tr><th>文件</th><th class="num">块</th><th class="num">字符</th><th>标题</th></tr>'
    rows = []
    for d in docs:
        title = _short(d.get("title") or "-", 26)
        rows.append(
            f'<tr><td class="mono">{_esc(d["source"])}</td><td class="num">{d.get("chunks", 0)}</td>'
            f'<td class="num">{d.get("chars", 0)}</td><td>{_esc(title)}</td></tr>'
        )
    if not rows:
        rows.append('<tr><td colspan="4">（空）</td></tr>')
    return f'<table class="sw-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


_STEP_NAMES = {
    "decision": "决策",
    "tool_call": "工具调用",
    "observation": "观察",
    "fallback": "兜底检索",
    "final": "最终答案",
    "error": "错误",
}


def render_trace(question: str, snap: Optional[Dict[str, Any]], running: bool = False) -> str:
    parts: List[str] = ['<div class="sw-block-title">执行轨迹</div>',
                        f'<div class="sw-question">{_esc(question or "（空）")}</div>']
    if snap is None:
        parts.append('<div class="sw-status-line">推理中 · 正在思考并调用工具…</div>')
        return "".join(parts)
    st = snap.get("stats", {}) or {}
    steps = snap.get("steps", []) or []
    if snap.get("final"):
        label = "完成" if snap.get("status") == "done" else "结束（有错误）"
        parts.append(
            f'<div class="sw-status-line">{label} · 总耗时 {st.get("elapsed", 0):.2f} s · {len(steps)} 步</div>'
        )
    else:
        parts.append(f'<div class="sw-status-line">推理中 · {st.get("elapsed", 0.0):.2f} s</div>')
    if not steps:
        parts.append('<div class="sw-idle">等待模型响应…</div>')
    for i, s in enumerate(steps, 1):
        t = s.get("type") or ""
        name = _STEP_NAMES.get(t, s.get("label", t))
        meta: List[str] = []
        if s.get("round"):
            meta.append(f"第 {s['round']} 轮")
        if s.get("elapsed"):
            meta.append(f"{s['elapsed'] * 1000:.0f} ms")
        meta_html = f'<span class="sw-step-meta">{_esc(" · ".join(meta))}</span>' if meta else ""
        if t == "tool_call":
            body = f'<code>{_esc(s.get("tool", ""))}({_esc(_compact_json(s.get("args", {})))})</code>'
        elif t in ("observation", "fallback", "final", "error"):
            lim = 400 if t == "error" else 280
            body = _esc(_short(s.get("summary", ""), lim))
        else:
            body = _esc(s.get("summary", "") or "")
        parts.append(
            '<div class="sw-step">'
            f'<div class="sw-step-head"><span class="sw-step-num">{i:02d}</span>'
            f'<span class="sw-step-name">{_esc(name)}</span>{meta_html}</div>'
            f'<div class="sw-step-body">{body}</div></div>'
        )
    return "".join(parts)


def render_citations(snap: Optional[Dict[str, Any]]) -> str:
    parts: List[str] = ['<div class="sw-block-title">引用来源</div>']
    if not snap:
        parts.append('<div class="sw-idle">暂无引用</div>')
        return "".join(parts)
    cits = snap.get("citations", []) or []
    if not cits:
        parts.append('<div class="sw-idle">本次回答没有引用文档片段</div>')
        return "".join(parts)
    for i, c in enumerate(cits, 1):
        metrics: List[str] = []
        sc = c.get("score")
        if isinstance(sc, (int, float)):
            metrics.append(f"综合分 {sc:.4f}")
        vs = c.get("vector_score")
        if isinstance(vs, (int, float)):
            metrics.append(f"余弦 {vs:.4f}")
        bs = c.get("bm25_score")
        if isinstance(bs, (int, float)):
            metrics.append(f"BM25 {bs:.3f}")
        origin = {"search_documents": "search_documents", "fallback": "兜底检索", "read_document": "read_document"}.get(
            c.get("origin", ""), c.get("origin", ""))
        if origin:
            metrics.append(str(origin))
        if c.get("heading"):
            metrics.append(f"小标题：{_short(c.get('heading'), 30)}")
        snippet = _short(c.get("text", ""), 240)
        parts.append(
            '<div class="sw-cite">'
            f'<div class="sw-cite-head"><span class="sw-cite-num">{i:02d}</span>'
            f'<span class="sw-cite-id">{_esc(c.get("chunk_id", ""))}</span></div>'
            f'<div class="sw-cite-meta">{_esc(" · ".join(metrics))}</div>'
            f'<div class="sw-cite-text">{_esc(snippet)}</div>'
            '</div>'
        )
    return "".join(parts)


def render_stats(st: Optional[Dict[str, Any]]) -> str:
    if not st:
        return ""
    cc = st.get("citation_check") or {}
    items = [
        ("总耗时", f'{st.get("elapsed", 0):.2f}', "s"),
        ("工具调用", f'{st.get("tool_calls", 0)}', "次"),
        ("命中片段", f'{st.get("retrieval_hits", 0)}', "条"),
        ("LLM 调用", f'{st.get("llm_calls", 0)}', "次"),
        ("回答内引用", f'{cc.get("count", 0)}', "条"),
    ]
    cells = "".join(_stat_cell(k, v, u) for k, v, u in items)
    return f'<div class="sw-stats n5">{cells}</div>'


# ============================================================================
# 事件处理
# ============================================================================
def on_send(question: str, history: Optional[List[Dict[str, Any]]],
            model: str, mode: str, top_k: float, rag_enabled: bool):
    """发送问题：流式返回（清空输入框, 对话, 状态历史, 执行轨迹, 引用来源, 统计）。"""
    question = (question or "").strip()
    hist: List[Dict[str, Any]] = [dict(m) for m in (history or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    if not question:
        yield question, hist, hist, render_trace("", None), render_citations(None), ""
        return

    try:
        index = get_index(rebuild=False)
    except Exception as exc:  # noqa: BLE001
        err = f"索引不可用：{exc}"
        hist.append({"role": "user", "content": question})
        hist.append({"role": "assistant", "content": "⚠️ " + err})
        yield "", hist, hist, f'<div class="sw-block-title">执行轨迹</div><div class="sw-note">索引不可用：{_esc(err)}</div>', "", ""
        return

    agent = RAGAgent(index=index, model=model, retrieval_mode=mode or "hybrid", top_k=int(top_k or 4),
                     rag_enabled=bool(rag_enabled))
    prior_history = [dict(m) for m in hist if not (m.get("role") == "assistant" and str(m.get("content", "")).startswith(("⏳", "正在检索", "⚠️ 调用", "⚠️ 索引")))]
    hist.append({"role": "user", "content": question})

    def current_history(answer_text: str) -> List[Dict[str, Any]]:
        return hist + [{"role": "assistant", "content": answer_text}]

    # 第一帧：显示用户问题与占位回复
    yield "", current_history("正在检索文档并调用工具…"), current_history("正在检索文档并调用工具…"), \
        render_trace(question, None), render_citations(None), ""

    last: Optional[Dict[str, Any]] = None
    try:
        for snap in agent.run_iter(question, history=prior_history):
            last = snap
            running_ans = "正在检索文档并调用工具…" if not snap.get("final") else snap.get("answer", "")
            hist_show = current_history(running_ans)
            yield "", hist_show, current_history(running_ans), render_trace(question, snap), render_citations(snap), render_stats(snap.get("stats"))
    except Exception as exc:  # noqa: BLE001
        logger.error("Agent 运行异常：%s\n%s", exc, traceback.format_exc())
        err_ans = f"⚠️ 运行出错：{exc}"
        hist_show = current_history(err_ans)
        yield "", hist_show, current_history(err_ans), render_trace(question, last) + f'<div class="sw-note">异常：{_esc(_short(exc, 300))}</div>', \
            render_citations(last), render_stats(last.get("stats") if last else None)
        return

    if last is None:
        err_ans = "⚠️ Agent 没有返回任何结果。"
        hist_show = current_history(err_ans)
        yield "", hist_show, current_history(err_ans), render_trace(question, None), render_citations(None), ""
        return

    final_ans = last.get("answer") or "（空回答）"
    final_hist = current_history(final_ans)
    yield "", final_hist, final_hist, render_trace(question, last), render_citations(last), render_stats(last.get("stats"))


def on_clear():
    return "", [], [], IDLE_TRACE, IDLE_CITATIONS, ""


def on_rebuild():
    try:
        idx = get_index(rebuild=True)
        s = idx.summary()
        msg = (f"索引重建完成：{s['docs_count']} 份文档 / {s['chunks']} 个块 · 维度 {s['dim']} · "
               f"{s['embed_model']} · {datetime.now().strftime('%H:%M:%S')}")
        return render_index_status(), render_docs_list(), msg
    except Exception as exc:  # noqa: BLE001
        logger.error("重建索引失败：%s\n%s", exc, traceback.format_exc())
        return render_index_status(), render_docs_list(), f"重建索引失败：{_short(exc, 300)}"


def on_upload(files: Any):
    """保存上传文件到 docs/ 并重建索引。"""
    status_now = render_index_status()
    docs_now = render_docs_list()
    if not files:
        return status_now, docs_now, "请先选择要上传的文件（.md / .txt / .pdf / .docx）。"
    if isinstance(files, (str, Path)):
        files = [files]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    errors: List[str] = []
    for f in files:
        try:
            p = Path(getattr(f, "name", f)) if not isinstance(f, (str, Path)) else Path(f)
            name = p.name
            ext = p.suffix.lower()
            if ext not in ALLOWED_UPLOAD:
                errors.append(f"{name}：不支持的类型 {ext}")
                continue
            if "/" in name or "\\" in name or name.startswith("."):
                errors.append(f"{name}：文件名不合法")
                continue
            if not p.exists():
                errors.append(f"{name}：文件不存在")
                continue
            size = p.stat().st_size
            if size > MAX_UPLOAD_BYTES:
                errors.append(f"{name}：文件过大（{size / 1024 / 1024:.1f} MB > 20 MB）")
                continue
            dest = DOCS_DIR / name
            if p.resolve() != dest.resolve():
                shutil.copyfile(p, dest)
            copied.append(name)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{getattr(f, 'name', f)}：{exc}")
    if not copied:
        return status_now, docs_now, "没有文件被保存：" + "；".join(errors)
    try:
        idx = get_index(rebuild=True)
        s = idx.summary()
        msg = f"已上传 {len(copied)} 个文件（{'、'.join(copied)}）并重建索引：{s['docs_count']} 份文档 / {s['chunks']} 个块。"
        if errors:
            msg += "　部分文件未处理：" + "；".join(errors)
        return render_index_status(), render_docs_list(), msg
    except Exception as exc:  # noqa: BLE001
        logger.error("上传后重建索引失败：%s\n%s", exc, traceback.format_exc())
        msg = f"已保存文件（{'、'.join(copied)}），但重建索引失败：{_short(exc, 300)}"
        if errors:
            msg += "\n\n其他问题：" + "；".join(errors)
        return render_index_status(), render_docs_list(), msg


# ============================================================================
# 界面
# ============================================================================
CSS = """
/* ===================== Swiss International Style ===================== */
:root { --ink:#111111; --paper:#F1EEE7; --red:#E1251B; --white:#FFFFFF; }
html, body, gradio-app { background: #F1EEE7 !important; }

.gradio-container {
    width: 100% !important;
    box-sizing: border-box !important;
    max-width: 1680px !important;
    margin: 0 auto !important;
    padding: 16px 44px 32px 44px !important;
    background: #F1EEE7 !important;
    color: #111111 !important;
    font-family: "Helvetica Neue", Helvetica, Arial, "Noto Sans SC", "Microsoft YaHei", sans-serif !important;
    --body-background-fill: #F1EEE7;
    --background-fill-primary: #F1EEE7;
    --background-fill-secondary: #F1EEE7;
    --block-background-fill: transparent;
    --block-border-color: #111111;
    --block-border-width: 0px;
    --block-radius: 0px;
    --block-shadow: none;
    --block-label-text-size: 16px;
    --block-label-text-weight: 700;
    --block-label-background-fill: transparent;
    --block-label-text-color: #111111;
    --block-title-text-size: 17px;
    --block-title-text-color: #111111;
    --block-info-text-color: #111111;
    --block-info-text-size: 15px;
    --border-color-primary: #111111;
    --border-color-accent: #E1251B;
    --body-text-color: #111111;
    --body-text-color-subdued: #111111;
    --block-text-color: #111111;
    --input-background-fill: #FFFFFF;
    --input-background-fill-focus: #FFFFFF;
    --input-border-color: #111111;
    --input-border-color-focus: #E1251B;
    --input-radius: 0px;
    --input-text-size: 17px;
    --input-placeholder-color: #857F74;
    --button-large-radius: 0px;
    --button-small-radius: 0px;
    --button-large-text-size: 17px;
    --button-large-text-weight: 700;
    --button-small-text-size: 15px;
    --button-small-text-weight: 700;
    --button-primary-background-fill: #E1251B;
    --button-primary-background-fill-hover: #111111;
    --button-primary-text-color: #FFFFFF;
    --button-primary-text-color-hover: #F1EEE7;
    --button-primary-border-color: #E1251B;
    --button-primary-border-color-hover: #111111;
    --button-secondary-background-fill: transparent;
    --button-secondary-background-fill-hover: #111111;
    --button-secondary-text-color: #111111;
    --button-secondary-text-color-hover: #F1EEE7;
    --button-secondary-border-color: #111111;
    --button-secondary-border-color-hover: #111111;
    --button-secondary-border-width: 1px;
    --checkbox-background-color-selected: #E1251B;
    --checkbox-border-color-selected: #E1251B;
    --checkbox-border-color: #111111;
    --checkbox-radius: 0px;
    --checkbox-label-text-size: 17px;
    --checkbox-label-text-weight: 700;
    --slider-color: #E1251B;
    --slider-handle-color: #E1251B;
    --layout-gap: 14px;
    --form-gap-width: 14px;
    --panel-background-fill: transparent;
    --panel-border-color: #111111;
    --code-background-fill: transparent;
    --chatbot-text-size: 21px;
}
.gradio-container *, .gradio-container *::before, .gradio-container *::after { border-radius: 0 !important; }
.gradio-container .block, .gradio-container button, .gradio-container input, .gradio-container textarea,
.gradio-container fieldset, .gradio-container .form { box-shadow: none !important; }
.gradio-container .main, .gradio-container .app, .gradio-container .contain,
.gradio-container .form, .gradio-container fieldset { background: transparent !important; }
.gradio-container .main { padding: 0 !important; }
.gradio-container .wrap { background: transparent !important; }
footer, .footer { display: none !important; }
.info-text, .gr-info, div[class*="info-text"] { display: none !important; }
label[data-testid="block-label"] { display: none !important; }
.gradio-container .prose { font-size: 18px !important; line-height: 1.55 !important; color: #111111 !important; }
.gradio-container .prose h1 { font-size: 30px !important; line-height: 1.15 !important; margin: 0 0 10px 0 !important; }
.gradio-container .prose h2 { font-size: 24px !important; margin: 14px 0 8px 0 !important; }
.gradio-container .prose h3 { font-size: 20px !important; margin: 12px 0 6px 0 !important; }
.gradio-container .prose p { margin: 0 0 8px 0 !important; }
.gradio-container .prose code, .gradio-container code {
    font-family: Consolas, "Cascadia Mono", ui-monospace, monospace !important;
    font-size: 15px !important; background: #E4DED2 !important; color: #111111 !important; padding: 1px 5px !important;
}

/* ---------- header ---------- */
.sw-head { display: flex; align-items: flex-end; gap: 28px; border-top: 8px solid #111111; border-bottom: 1px solid #111111;
           padding: 14px 0 16px 0; margin-bottom: 16px; }
.sw-head-num { font-size: 104px; line-height: 0.78; font-weight: 700; color: #E1251B; letter-spacing: -0.06em;
               font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }
.sw-head-body { flex: 1; min-width: 0; padding-bottom: 2px; }
.sw-head h1 { font-size: 56px; line-height: 1.0; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 12px 0; color: #111111; }
.sw-head-meta { font-size: 18px; font-weight: 500; line-height: 1.3; color: #111111; letter-spacing: 0.01em; }

/* ---------- generic blocks ---------- */
.gradio-container .block { background: transparent !important; border: none !important; padding: 0 !important; }
.gradio-container [data-testid="block-info"] { font-size: 16px !important; font-weight: 700 !important; color: #111111 !important; letter-spacing: 0.02em; }
.sw-label { font-size: 16px; font-weight: 700; letter-spacing: 0.04em; color: #111111; margin: 4px 0 0 0; line-height: 1.3; }
.sw-main { gap: 30px !important; align-items: flex-start; }
.sw-row { gap: 8px !important; }
.sw-send-row { gap: 8px !important; align-items: stretch; }
.sw-note { font-size: 17px; font-weight: 700; color: #E1251B; line-height: 1.4; margin-top: 8px; }
.sw-idle { font-size: 18px; line-height: 1.5; color: #111111; }
.sw-block-title { font-size: 26px; font-weight: 700; letter-spacing: -0.01em; line-height: 1.15; margin: 0 0 10px 0; color: #111111; }

/* ---------- buttons ---------- */
.gradio-container button { font-family: inherit !important; cursor: pointer; letter-spacing: 0.02em; }
.gradio-container button.primary { background: #E1251B !important; color: #FFFFFF !important; border: 1px solid #E1251B !important;
    font-size: 18px !important; font-weight: 700 !important; padding: 11px 22px !important; min-height: 46px; }
.gradio-container button.primary:hover { background: #111111 !important; border-color: #111111 !important; color: #F1EEE7 !important; }
.gradio-container button.secondary { background: transparent !important; color: #111111 !important; border: 1px solid #111111 !important;
    font-size: 17px !important; font-weight: 700 !important; padding: 10px 18px !important; min-height: 46px; }
.gradio-container button.secondary:hover { background: #111111 !important; color: #F1EEE7 !important; }
.gradio-container button.sm { font-size: 15px !important; padding: 6px 12px !important; min-height: 34px; }
.sw-examples { gap: 8px !important; }
.gradio-container .sw-examples button { flex: 1 1 0 !important; min-width: 0 !important; background: #FFFFFF !important; color: #111111 !important;
    border: 1px solid #111111 !important; font-size: 16px !important; font-weight: 700 !important; padding: 9px 6px !important;
    min-height: 44px; white-space: nowrap; }
.gradio-container .sw-examples button:hover { background: #111111 !important; color: #F1EEE7 !important; }

/* ---------- inputs ---------- */
.gradio-container label.container { border: none !important; background: transparent !important; padding: 0 !important; }
.gradio-container .input-container { border: none !important; background: transparent !important; padding: 0 !important; }
.gradio-container textarea, .gradio-container input[type="text"], .gradio-container input[type="number"] {
    background: #FFFFFF !important; color: #111111 !important; border: 1px solid #111111 !important;
    font-family: inherit !important; font-size: 18px !important; line-height: 1.45 !important; padding: 11px 14px !important; }
.gradio-container textarea:focus, .gradio-container input[type="text"]:focus, .gradio-container input[type="number"]:focus {
    border-color: #E1251B !important; outline: none !important; }
.gradio-container textarea::placeholder, .gradio-container input::placeholder { color: #857F74 !important; opacity: 1 !important; }

/* dropdown */
.gradio-container .wrap-inner { border: 1px solid #111111 !important; background: #FFFFFF !important; padding: 0 !important; min-height: 46px; }
.gradio-container .wrap-inner input { border: none !important; background: transparent !important; font-size: 17px !important;
    padding: 9px 12px !important; height: auto !important; }
.gradio-container .secondary-wrap { font-size: 17px !important; }
.gradio-container .options { background: #FFFFFF !important; border: 1px solid #111111 !important; padding: 0 !important; box-shadow: none !important; }
.gradio-container .options .option-list { padding: 0 !important; margin: 0 !important; }
.gradio-container .options li.item, .gradio-container [role="option"] { font-size: 17px !important; padding: 10px 14px !important; color: #111111 !important; background: transparent !important; }
.gradio-container .options li.item:hover, .gradio-container .options li.item.active,
.gradio-container .options li.item.selected { background: #111111 !important; color: #F1EEE7 !important; }
.gradio-container .icon-wrap { color: #111111 !important; }

/* radio */
.gradio-container label[data-testid$="-radio-label"] { display: inline-flex; align-items: center; gap: 8px;
    border: 1px solid #111111 !important; background: #FFFFFF; color: #111111; padding: 8px 16px; font-size: 17px;
    font-weight: 700; cursor: pointer; margin: 0 8px 8px 0; line-height: 1.2; }
.gradio-container label[data-testid$="-radio-label"] input { display: none !important; }
.gradio-container label[data-testid$="-radio-label"] span { font-size: 17px !important; }
.gradio-container label[data-testid$="-radio-label"].selected { background: #111111 !important; color: #F1EEE7 !important; border-color: #111111 !important; }

/* checkbox */
.gradio-container label.checkbox-container { font-size: 17px; font-weight: 700; gap: 10px; }
.gradio-container label.checkbox-container input[type="checkbox"] { width: 20px !important; height: 20px !important; accent-color: #E1251B !important; }
.gradio-container .label-text { font-size: 17px !important; font-weight: 700 !important; color: #111111 !important; }

/* slider */
.gradio-container input[type="range"] { accent-color: #E1251B !important; height: 22px !important; cursor: pointer; }
.gradio-container .min_value, .gradio-container .max_value { font-size: 15px !important; font-weight: 700 !important; color: #111111 !important; }
.gradio-container .tab-like-container { border: 1px solid #111111 !important; background: #FFFFFF !important; display: flex !important; align-items: center; }
.gradio-container .tab-like-container input { border: none !important; width: 74px !important; padding: 4px 6px !important;
    text-align: center; font-size: 16px !important; }
.gradio-container .reset-button { background: transparent !important; border: none !important; color: #111111 !important;
    font-size: 16px !important; padding: 0 6px !important; min-height: 0 !important; }

/* ---------- chatbot ---------- */
.gradio-container #chatbot { border: 1px solid #111111 !important; background: #FFFFFF !important; padding: 0 !important; overflow: hidden; }
.gradio-container #chatbot .bubble-wrap { padding: 0 !important; gap: 0 !important; display: block !important; }
.gradio-container #chatbot .message-wrap { margin: 0 !important; }
.gradio-container #chatbot .message-row { display: block !important; width: 100% !important; margin: 0 !important; padding: 0 !important;
    border: none !important; max-width: 100% !important; }
.gradio-container #chatbot .message-row .flex-wrap.role { width: 100% !important; max-width: 100% !important; display: block !important; }
.gradio-container #chatbot .message-row .message { background: transparent !important; border: none !important; color: inherit !important;
    box-shadow: none !important; padding: 0 !important; max-width: 100% !important; width: 100% !important; }
.gradio-container #chatbot .message-row.user-row { background: #111111 !important; color: #F1EEE7 !important; }
.gradio-container #chatbot .message-row.user-row .message,
.gradio-container #chatbot .message-row.user-row [data-testid="user"] { color: #F1EEE7 !important; }
.gradio-container #chatbot [data-testid="user"], .gradio-container #chatbot [data-testid="bot"] {
    padding: 14px 22px 16px 22px !important; text-align: left !important; color: inherit !important; }
.gradio-container #chatbot .message-row.bot-row { background: #FFFFFF !important; color: #111111 !important; border-top: 1px solid #111111 !important; }
.gradio-container #chatbot .message-row.bot-row:first-child { border-top: none !important; }
.gradio-container #chatbot .message-content .md, .gradio-container #chatbot .message-content .prose {
    font-size: 21px !important; line-height: 1.5 !important; color: inherit !important; }
.gradio-container #chatbot .message-content .md, .gradio-container #chatbot .message-content .md * { color: inherit !important; opacity: 1 !important; }
.gradio-container #chatbot .message-content .md p { margin: 0 0 10px 0 !important; }
.gradio-container #chatbot .message-content .md p:last-child { margin-bottom: 0 !important; }
.gradio-container #chatbot .message-content .md h1 { font-size: 24px !important; }
.gradio-container #chatbot .message-content .md h2 { font-size: 22px !important; }
.gradio-container #chatbot .message-content .md h3 { font-size: 20px !important; }
.gradio-container #chatbot .message-content .md table { font-size: 16px !important; border-collapse: collapse; }
.gradio-container #chatbot .message-content .md th, .gradio-container #chatbot .message-content .md td {
    border: 1px solid #111111 !important; padding: 5px 9px !important; }
.gradio-container #chatbot .message-content .md code { font-size: 16px !important; }
.gradio-container #chatbot .message-content .md img { border: 1px solid #111111; }
.gradio-container #chatbot .message-buttons, .gradio-container #chatbot .icon-button-wrapper.top-panel { display: none !important; }
.gradio-container #chatbot .placeholder { padding: 24px 22px !important; text-align: left !important; display: block !important; align-items: flex-start !important; justify-content: flex-start !important; }
.gradio-container #chatbot .placeholder-content { display: block !important; align-items: flex-start !important; justify-content: flex-start !important; text-align: left !important; }
.gradio-container #chatbot .placeholder .md, .gradio-container #chatbot .placeholder-content { font-size: 22px !important;
    color: #111111 !important; text-align: left !important; }
.gradio-container #chatbot .placeholder-content { padding: 0 !important; }

/* ---------- accordion ---------- */
.gradio-container .gr-accordion { border: none !important; border-top: 1px solid #111111 !important; padding: 0 !important;
    background: transparent !important; margin-top: 6px; }
.gradio-container .gr-accordion > button.label-wrap { background: transparent !important; border: none !important;
    padding: 9px 0 !important; font-size: 18px !important; font-weight: 700 !important; color: #111111 !important;
    display: flex; align-items: center; justify-content: space-between; min-height: 0 !important; }
.gradio-container .gr-accordion .icon { color: #111111 !important; }
.gradio-container .gr-accordion [data-testid="accordion-content"] { padding: 4px 0 8px 0 !important; }

/* ---------- tabs ---------- */
.gradio-container .tab-container { display: flex !important; gap: 30px !important; border-bottom: 1px solid #111111 !important;
    padding: 0 !important; margin-bottom: 14px !important; }
.gradio-container .tab-container button[role="tab"] { background: transparent !important; border: none !important;
    border-bottom: 4px solid transparent !important; margin-bottom: -1px !important; padding: 6px 0 9px 0 !important;
    font-size: 19px !important; font-weight: 700 !important; color: #111111 !important; min-height: 0 !important; }
.gradio-container .tab-container button[role="tab"].selected { border-bottom-color: #E1251B !important; }
.gradio-container .tab-container button[role="tab"]:hover { color: #E1251B !important; }
.gradio-container .tabitem { border: none !important; padding: 0 !important; background: transparent !important; gap: 12px !important; }

/* ---------- stats strip ---------- */
.sw-stats { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; border-top: 2px solid #111111;
    border-bottom: 1px solid #111111; margin-top: 10px; }
.sw-stats.grid4 { grid-auto-flow: row; grid-template-columns: repeat(4, 1fr); }
.sw-stat { padding: 9px 12px 11px 14px; border-left: 1px solid #111111; min-width: 0; }
.sw-stat:first-child { border-left: none; padding-left: 0; }
.sw-stats.grid4 .sw-stat:nth-child(4n+1) { border-left: none; padding-left: 0; }
.sw-stats.grid4 .sw-stat:nth-child(n+5) { border-top: 1px solid #111111; }
.sw-stat-k { font-size: 15px; font-weight: 700; line-height: 1.2; letter-spacing: 0.03em; white-space: nowrap; color: #111111; }
.sw-stat-v { font-size: 32px; font-weight: 700; line-height: 1.08; letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
    white-space: nowrap; margin-top: 4px; color: #111111; }
.sw-stat-v span { font-size: 15px; font-weight: 700; letter-spacing: 0; margin-left: 6px; }

/* ---------- tables (a4 docs) ---------- */
.sw-table { width: 100%; border-collapse: collapse; margin: 0 0 6px 0; }
.sw-table th { text-align: left; font-size: 15px; font-weight: 700; letter-spacing: 0.03em; padding: 6px 10px 7px 0;
    border-bottom: 2px solid #111111; white-space: nowrap; }
.sw-table td { font-size: 16px; line-height: 1.35; padding: 7px 10px 7px 0; border-bottom: 1px solid #111111; vertical-align: top; }
.sw-table td.num, .sw-table th.num { text-align: right; }
.sw-table td b { font-size: 19px; }
.sw-table td.mono, .sw-table td .mono { font-family: Consolas, "Cascadia Mono", ui-monospace, monospace; font-size: 15px; }

/* ---------- a4 trace / citations ---------- */
.sw-question { font-size: 21px; font-weight: 700; line-height: 1.4; margin: 0 0 8px 0; color: #111111; }
.sw-status-line { font-size: 17px; font-weight: 700; line-height: 1.3; padding: 6px 0 8px 0; border-top: 1px solid #111111;
    border-bottom: 1px solid #111111; margin-bottom: 2px; color: #111111; }
.sw-step { padding: 9px 0 10px 0; border-bottom: 1px solid #111111; }
.sw-step-head { display: flex; align-items: baseline; gap: 10px; margin-bottom: 3px; }
.sw-step-num { font-size: 15px; font-weight: 700; color: #E1251B; font-variant-numeric: tabular-nums; }
.sw-step-name { font-size: 17px; font-weight: 700; letter-spacing: 0.02em; }
.sw-step-meta { font-size: 15px; font-weight: 700; color: #111111; margin-left: auto; }
.sw-step-body { font-size: 17px; line-height: 1.5; color: #111111; word-break: break-word; }
.sw-step-body code { font-family: Consolas, "Cascadia Mono", ui-monospace, monospace; font-size: 15px !important; background: #E4DED2 !important; padding: 2px 6px !important; }
.sw-cite { padding: 10px 0 12px 0; border-top: 1px solid #111111; }
.sw-cite-head { display: flex; align-items: baseline; gap: 10px; }
.sw-cite-num { font-size: 22px; font-weight: 700; color: #E1251B; line-height: 1; }
.sw-cite-id { font-family: Consolas, "Cascadia Mono", ui-monospace, monospace; font-size: 16px; font-weight: 700; }
.sw-cite-meta { font-size: 15px; font-weight: 700; line-height: 1.4; margin: 4px 0 4px 0; }
.sw-cite-text { font-size: 17px; line-height: 1.5; }

/* ---------- a4 布局 ---------- */
#a4-right { border-left: 1px solid #111111; padding: 2px 0 8px 28px !important; min-height: 660px; }
#a4-right .tabitem { gap: 12px !important; }
#chatbot { min-height: 420px; }
#trace-md { min-height: 280px; }
#citations-md { min-height: 280px; }
#q-box textarea { min-height: 46px; }
#upload-files { border: 1px solid #111111 !important; background: #FFFFFF !important; padding: 10px 12px !important; }
#upload-files *, #upload-files label { font-size: 16px !important; }
#upload-files .wrap { padding: 6px 0 !important; }
#upload-msg { margin-top: 2px; }
#index-md .sw-table.sw-kv th { width: 34%; font-size: 16px; }
#index-md .sw-table.sw-kv td b { font-size: 20px; }
#docs-md, #index-md, #trace-md, #citations-md { padding: 0 !important; }
#citations-md .sw-block-title, #trace-md .sw-block-title { margin-top: 0; }
#a4-right .sw-label { margin: 8px 0 2px 0; }
"""

HEADER_HTML = """
<header class="sw-head">
  <div class="sw-head-num">04</div>
  <div class="sw-head-body">
    <h1>本地文档问答 Agent</h1>
    <div class="sw-head-meta">RAG + Tool-Calling　·　bge-m3 + BM25 混合检索　·　qwen3:8b</div>
  </div>
</header>
"""


def build_demo() -> Tuple[gr.Blocks, gr.Theme]:
    safe_init_state()
    init_status = render_index_status()
    init_docs = render_docs_list()

    theme = gr.themes.Base(
        primary_hue="red",
        secondary_hue="red",
        neutral_hue="neutral",
        font=["Helvetica Neue", "Arial", "Noto Sans SC", "Microsoft YaHei", "sans-serif"],
        font_mono=["Consolas", "Cascadia Mono", "monospace"],
    )

    with gr.Blocks(title="本地文档问答 Agent · LocalDocsAgent", fill_width=True) as demo:
        gr.HTML(HEADER_HTML)
        with gr.Row(equal_height=False, elem_classes="sw-main"):
            # ------------------------- 左：对话 ------------------------- #
            with gr.Column(scale=7, min_width=520):
                chatbot = gr.Chatbot(
                    value=[],
                    show_label=False,
                    elem_id="chatbot",
                    height=430,
                    layout="bubble",
                    placeholder="输入问题，智能体会检索本地文档并给出带引用的回答。",
                    buttons=[],
                    feedback_options=None,
                )
                with gr.Row(elem_classes="sw-send-row"):
                    question_box = gr.Textbox(
                        placeholder="输入问题",
                        show_label=False,
                        lines=1,
                        max_lines=4,
                        scale=8,
                        autofocus=True,
                        elem_id="q-box",
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1, min_width=88)
                    clear_btn = gr.Button("清空", variant="secondary", scale=1, min_width=88)

                gr.HTML('<div class="sw-label">示例</div>')
                with gr.Row(elem_classes="sw-examples"):
                    ex_btns = [gr.Button(label, variant="secondary") for label, _ in EXAMPLES]
                for btn, (_, q) in zip(ex_btns, EXAMPLES):
                    btn.click(fn=lambda _q=q: _q, inputs=None, outputs=question_box)

            # ------------------------- 右：面板 ------------------------- #
            with gr.Column(scale=6, min_width=460, elem_id="a4-right"):
                with gr.Tabs():
                    with gr.Tab("执行轨迹"):
                        stats_md = gr.HTML("", elem_id="stats-md")
                        trace_md = gr.HTML(IDLE_TRACE, elem_id="trace-md")
                    with gr.Tab("引用来源"):
                        citations_md = gr.HTML(IDLE_CITATIONS, elem_id="citations-md")
                    with gr.Tab("文档管理"):
                        index_status_md = gr.HTML(init_status, elem_id="index-md")
                        gr.HTML('<div class="sw-label">已索引文档</div>')
                        docs_md = gr.HTML(init_docs, elem_id="docs-md")
                        upload_files = gr.File(
                            label="上传文档（.md / .txt / .pdf / .docx）",
                            file_count="multiple",
                            file_types=[".md", ".markdown", ".txt", ".pdf", ".docx"],
                            type="filepath",
                            elem_id="upload-files",
                        )
                        with gr.Row(elem_classes="sw-row"):
                            upload_btn = gr.Button("上传并建索引", variant="primary")
                            rebuild_btn = gr.Button("重建索引", variant="secondary")
                        upload_msg_md = gr.Markdown("", container=False, elem_id="upload-msg")
                    with gr.Tab("设置"):
                        model_radio = gr.Radio(MODEL_CHOICES, value="qwen3:8b", label="模型")
                        mode_radio = gr.Radio(MODE_CHOICES, value="hybrid", label="检索模式")
                        top_k_slider = gr.Slider(minimum=2, maximum=8, step=1, value=4, label="Top K")
                        rag_checkbox = gr.Checkbox(value=True, label="启用 RAG 与工具调用")

        history_state = gr.State([])

        send_btn.click(
            fn=on_send,
            inputs=[question_box, history_state, model_radio, mode_radio, top_k_slider, rag_checkbox],
            outputs=[question_box, chatbot, history_state, trace_md, citations_md, stats_md],
            api_name="ask",
        )
        question_box.submit(
            fn=on_send,
            inputs=[question_box, history_state, model_radio, mode_radio, top_k_slider, rag_checkbox],
            outputs=[question_box, chatbot, history_state, trace_md, citations_md, stats_md],
        )
        clear_btn.click(
            fn=on_clear,
            inputs=None,
            outputs=[question_box, chatbot, history_state, trace_md, citations_md, stats_md],
        )
        rebuild_btn.click(
            fn=on_rebuild,
            inputs=None,
            outputs=[index_status_md, docs_md, upload_msg_md],
            api_name="rebuild_index",
        )
        upload_btn.click(
            fn=on_upload,
            inputs=[upload_files],
            outputs=[index_status_md, docs_md, upload_msg_md],
            api_name="upload_docs",
        )
    return demo, theme


def main() -> None:
    ap = argparse.ArgumentParser(description="本地文档问答 Agent Gradio 界面")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    ap.add_argument("--port", type=int, default=7862, help="端口（默认 7862）")
    args = ap.parse_args()

    demo, theme = build_demo()
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        show_error=True,
        quiet=False,
        theme=theme,
        css=CSS,
        footer_links=[],
        allowed_paths=[str(DOCS_DIR), str(STORAGE_DIR)],
    )


if __name__ == "__main__":
    main()
