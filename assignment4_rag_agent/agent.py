# -*- coding: utf-8 -*-
"""agent.py —— RAGAgent 智能体循环（Ollama /api/chat tool calling）

核心流程：
  1. 系统提示词要求“先检索再回答、只依据文档、用 [来源: 文件名#块号] 标注引用、计算用 calculator”；
  2. 每轮把消息与工具 Schema 发给 Ollama /api/chat（stream=false, think=false）；
  3. 若模型返回 tool_calls：执行工具 → 记录轨迹 → 用 role="tool" 消息回填结果 → 进入下一轮；
  4. 若模型不再调用工具并给出答案：结束（若是首答且未检索，则触发强制兜底检索后让模型重新作答）；
  5. 最多 max_steps 轮；达到上限后强制模型基于已有结果给出最终答案；
  6. 记录每一步（决策 / 工具调用 / 观察 / 兜底 / 最终答案）的耗时、token 与引用来源。

使用：
    from agent import RAGAgent
    agent = RAGAgent(model="qwen3:8b", retrieval_mode="hybrid")
    result = agent.run("作业4 占总评的百分之多少？")
    for snap in agent.run_iter("..."):
        ...
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from rag import RAGIndex, DEFAULT_BASE_URL, DEFAULT_MODE, DEFAULT_TOP_K
from tools import AgentTools

logger = logging.getLogger("agent")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

DEFAULT_MODEL = os.getenv("RAG_LLM_MODEL", "qwen3:8b")

STEP_LABELS = {
    "decision": "🤔 决策",
    "tool_call": "🔧 工具调用",
    "observation": "👀 观察",
    "fallback": "🛟 兜底检索",
    "final": "✅ 最终答案",
    "error": "⚠️ 错误",
}

SYSTEM_PROMPT = """你是“本地文档问答 Agent”，一个严谨的本地文档助手。你可以调用工具查询本地文档库、读取原文和做计算。必须严格遵守以下规则：

1. **先检索再回答**：回答任何与本地文档有关的问题前，必须先调用 search_documents 检索文档库。一次检索不够时，应换用不同关键词再次检索，或用 read_document 读取原文核对细节。不要凭记忆直接作答。
2. **只依据文档**：回答只能依据工具返回的文档内容，不得用文档之外的知识编造事实、数字或结论。如果检索结果与问题无关或不足以回答，必须明确回复“文档中未找到相关信息”，并简要说明检索情况。
3. **必须标注引用**：每一个来自文档的事实都要标注出处，格式严格为 [来源: 文件名#块号]，例如 [来源: 课程作业说明.md#2]。文件名和块号必须与工具返回的 chunk_id 完全一致，不得编造。多个引用可并列书写，如 [来源: A.md#1][来源: B.md#2]。
4. **计算必须用工具**：涉及加减乘除、百分比、比例、单位换算等任何数值计算时，不要心算，必须调用 calculator 计算后再作答；复杂问题可以分多步调用。
5. **工具选择**：总览或列举文档用 list_documents，调用后直接依据返回的 documents 列表作答，列出全部文件名（可附类型、主题或块数），不要只挑一两个；追问细节、核对原文用 read_document；需要当前时间用 get_current_time。调用过 search_documents / list_documents / read_document 中任意一个，都说明你已经查过文档库。
6. **回答风格**：使用简洁、结构化的中文直接给出结论和依据（可用要点或小标题），不要描述内部思考过程，不要输出工具调用的原始 JSON。

可用工具：search_documents、list_documents、read_document、calculator、get_current_time。"""

DIRECT_PROMPT = """你是一个本地大模型助手。请直接回答用户问题，回答要简洁、准确。不要调用任何工具，也不要声称查阅了文档。"""

CITE_RE = re.compile(r"\[来源[:：]\s*([^\[\]]+?)#(\d+)\s*\]")
READ_MARK_RE = re.compile(r"〔([^〔〕]+#\d+)〕")


def _compact(obj: Any, limit: int = 180) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False)
    except Exception:
        s = str(obj)
    s = s.replace("\n", " ")
    return s if len(s) <= limit else s[:limit - 1] + "…"


def parse_arguments(raw: Any) -> Dict[str, Any]:
    """容错解析工具调用参数：dict 直接返回；字符串尝试 JSON → 花括号片段 → key=value 对。"""
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, (list, tuple)):
        return {"_raw": raw}
    s = str(raw).strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        return {"_value": obj}
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    kv: Dict[str, Any] = {}
    for mm in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(\"[^\"]*\"|'[^']*'|[^,，;；]+)", s):
        v = mm.group(2).strip().strip('"\'')
        kv[mm.group(1)] = v
    if kv:
        return kv
    return {"_value": s}


def _message_content(msg: Dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text", "")))
            else:
                parts.append(str(p))
        content = "".join(parts)
    text = (content or "").strip() if isinstance(content, str) else ""
    if not text and msg.get("thinking"):
        th = str(msg.get("thinking"))
        if "</think>" in th:
            text = th.split("</think>")[-1].strip()
        else:
            text = th.strip()
    return text


class RAGAgent:
    """带工具调用循环的本地文档问答 Agent。"""

    def __init__(self, index: Optional[RAGIndex] = None, model: str = DEFAULT_MODEL,
                 retrieval_mode: Optional[str] = None, top_k: int = DEFAULT_TOP_K,
                 max_steps: int = 6, think: bool = False, temperature: float = 0.1,
                 num_ctx: int = 8192, rag_enabled: bool = True,
                 base_url: Optional[str] = None, timeout: int = 300, max_retries: int = 2,
                 verbose: bool = False):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model
        self.retrieval_mode = (retrieval_mode or DEFAULT_MODE).lower()
        if self.retrieval_mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"不支持的检索模式：{self.retrieval_mode}")
        self.top_k = int(top_k)
        self.max_steps = int(max_steps)
        self.think = bool(think)
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.rag_enabled = bool(rag_enabled)
        self.timeout = int(timeout)
        self.max_retries = int(max_retries)
        self.verbose = bool(verbose)
        self.index = index
        self.tools: Optional[AgentTools] = None
        if self.rag_enabled:
            if self.index is None:
                self.index = RAGIndex(auto_load=True)
            if not self.index.is_ready():
                self.index.build_index(verbose=self.verbose)
            self.tools = AgentTools(self.index, top_k=self.top_k, retrieval_mode=self.retrieval_mode)
        self.session = requests.Session()

    # ------------------------------------------------------------------ 消息与 LLM 调用
    def _build_messages(self, question: str, history: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        system = SYSTEM_PROMPT if self.rag_enabled else DIRECT_PROMPT
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
        if history:
            turns: List[Dict[str, str]] = []
            for h in history:
                if not isinstance(h, dict):
                    continue
                role = h.get("role")
                content = h.get("content")
                if role not in ("user", "assistant") or not isinstance(content, str):
                    continue
                content = content.strip()
                if not content:
                    continue
                if role == "assistant" and content.startswith("（调用本地模型失败"):
                    continue
                turns.append({"role": role, "content": content[:1500]})
            for t in turns[-4:]:
                messages.append(t)
        messages.append({"role": "user", "content": question})
        return messages

    def _chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
              temperature: Optional[float] = None) -> Dict[str, Any]:
        """调用 Ollama /api/chat（非流式），带重试与 think=false。"""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else float(temperature),
                "num_ctx": self.num_ctx,
            },
        }
        if not self.think:
            payload["think"] = False
        if tools:
            payload["tools"] = tools

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                r = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                if r.status_code >= 400:
                    detail = ""
                    try:
                        detail = r.text[:400]
                    except Exception:
                        pass
                    # 某些模型/版本可能不接受 think 字段：去掉后重试一次
                    if r.status_code == 400 and "think" in detail.lower() and "think" in payload:
                        logger.warning("Ollama 拒绝 think 字段（%s），去掉后重试", detail[:120])
                        payload.pop("think", None)
                        r = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                        if r.status_code < 400:
                            data = r.json()
                            return self._pack_response(data, t0)
                        detail = r.text[:400] if hasattr(r, "text") else ""
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise RuntimeError(f"Ollama /api/chat 返回 HTTP {r.status_code}: {detail}")
                return self._pack_response(r.json(), t0)
            except requests.RequestException as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"无法连接 Ollama 服务 {self.base_url}：{exc}") from exc
        raise RuntimeError(f"Ollama 请求失败：{last_err}")

    def _pack_response(self, data: Dict[str, Any], t0: float) -> Dict[str, Any]:
        elapsed = time.time() - t0
        msg = data.get("message") or {}
        usage = {
            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
            "completion_tokens": int(data.get("eval_count") or 0),
            "eval_duration_ns": int(data.get("eval_duration") or 0),
            "total_duration_ns": int(data.get("total_duration") or 0),
        }
        return {"message": msg, "usage": usage, "elapsed": elapsed, "raw": data}

    # ------------------------------------------------------------------ 主流程
    def run(self, question: str, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """同步执行，返回最终结果字典。"""
        result: Dict[str, Any] = {}
        for snap in self.run_iter(question, history=history):
            result = snap
        return result

    def run_iter(self, question: str, history: Optional[List[Dict[str, Any]]] = None,
                 max_steps: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        """生成器版本：每完成一步 yield 一份结果快照（便于 UI 流式展示轨迹）。"""
        question = (question or "").strip()
        t_start = time.time()
        max_rounds = int(max_steps or self.max_steps)

        steps: List[Dict[str, Any]] = []
        citations: List[Dict[str, Any]] = []
        citation_ids: Dict[str, int] = {}
        stats: Dict[str, Any] = {
            "model": self.model,
            "rag_enabled": self.rag_enabled,
            "retrieval_mode": self.retrieval_mode if self.rag_enabled else "none",
            "top_k": self.top_k,
            "max_steps": max_rounds,
            "llm_calls": 0,
            "tool_calls": 0,
            "retrieval_tool_calls": 0,
            "retrieval_hits": 0,
            "fallback_used": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "eval_duration_ns": 0,
            "tokens_per_second": 0.0,
            "steps_count": 0,
            "citation_check": {"cited": [], "unmatched": [], "count": 0, "all_grounded": True},
        }

        def add_step(step_type: str, summary: str, tool: Optional[str] = None,
                     args: Any = None, elapsed: Optional[float] = None,
                     round_no: Optional[int] = None, detail: Optional[str] = None) -> Dict[str, Any]:
            s: Dict[str, Any] = {
                "index": len(steps) + 1,
                "type": step_type,
                "label": STEP_LABELS.get(step_type, step_type),
                "summary": str(summary)[:400],
                "elapsed": round(float(elapsed or 0.0), 3),
            }
            if tool:
                s["tool"] = tool
            if args is not None:
                s["args"] = args
            if round_no is not None:
                s["round"] = int(round_no)
            if detail:
                s["detail"] = str(detail)[:2400]
            steps.append(s)
            if self.verbose:
                logger.info("[step %d] %s %s (%.2fs)", s["index"], s["label"], s["summary"][:120], s["elapsed"])
            return s

        def snapshot(answer: str = "", status: str = "running", final: bool = False) -> Dict[str, Any]:
            st = dict(stats)
            st["elapsed"] = round(time.time() - t_start, 3)
            st["steps_count"] = len(steps)
            if st["eval_duration_ns"] > 0 and st["completion_tokens"] > 0:
                st["tokens_per_second"] = round(st["completion_tokens"] / (st["eval_duration_ns"] / 1e9), 2)
            return {
                "question": question,
                "answer": answer,
                "steps": [dict(s) for s in steps],
                "citations": [dict(c) for c in citations],
                "stats": st,
                "final": bool(final),
                "status": status,
                "model": self.model,
                "mode": self.retrieval_mode if self.rag_enabled else "none",
                "rag_enabled": self.rag_enabled,
            }

        def accumulate(resp: Dict[str, Any]) -> None:
            u = resp["usage"]
            stats["llm_calls"] += 1
            stats["prompt_tokens"] += u["prompt_tokens"]
            stats["completion_tokens"] += u["completion_tokens"]
            stats["eval_duration_ns"] += u["eval_duration_ns"]

        def chunk_lookup(chunk_id: str, fallback_text: str = "") -> str:
            if self.index is not None:
                for c in self.index.chunks:
                    if c["chunk_id"] == chunk_id:
                        return c["text"]
            return fallback_text

        def register_search_hits(hits: List[Dict[str, Any]], origin: str) -> None:
            for h in hits:
                cid = h.get("chunk_id")
                if not cid:
                    continue
                text = chunk_lookup(cid, h.get("text", ""))
                entry = {
                    "chunk_id": cid,
                    "source": h.get("source", ""),
                    "title": h.get("title", ""),
                    "heading": h.get("heading", ""),
                    "score": h.get("score"),
                    "vector_score": h.get("vector_score"),
                    "bm25_score": h.get("bm25_score"),
                    "text": text,
                    "origin": origin,
                }
                if cid in citation_ids:
                    old = citations[citation_ids[cid]]
                    if entry["score"] is not None and (old.get("score") is None or entry["score"] > old["score"]):
                        citations[citation_ids[cid]] = entry
                    if not old.get("text") and text:
                        old["text"] = text
                else:
                    citation_ids[cid] = len(citations)
                    citations.append(entry)
            stats["retrieval_hits"] = len(citations)

        def register_read_chunks(text_blob: str, filename: str) -> None:
            seen = set()
            for m in READ_MARK_RE.finditer(text_blob or ""):
                cid = m.group(1)
                if cid in seen:
                    continue
                seen.add(cid)
                if cid in citation_ids:
                    continue
                # 解析出块号匹配索引里的块
                base, _, idx_s = cid.rpartition("#")
                text = chunk_lookup(cid, "")
                if not text:
                    # text_blob 中该标记之后到下一个标记之前的内容
                    start = m.end()
                    nxt = READ_MARK_RE.search(text_blob, start)
                    text = text_blob[start:nxt.start() if nxt else len(text_blob)].strip()
                heading = ""
                if self.index is not None:
                    for c in self.index.chunks:
                        if c["chunk_id"] == cid:
                            heading = c.get("heading", "")
                            break
                citation_ids[cid] = len(citations)
                citations.append({
                    "chunk_id": cid, "source": base or filename, "title": "", "heading": heading,
                    "score": None, "vector_score": None, "bm25_score": None,
                    "text": text.strip(), "origin": "read_document",
                })
            stats["retrieval_hits"] = len(citations)

        def check_citations(answer: str) -> Dict[str, Any]:
            cited: List[str] = []
            for m in CITE_RE.finditer(answer or ""):
                cid = f"{m.group(1).strip()}#{m.group(2)}"
                if cid not in cited:
                    cited.append(cid)
            known = {c["chunk_id"] for c in citations}
            if self.index is not None:
                known |= {c["chunk_id"] for c in self.index.chunks}
            unmatched = [c for c in cited if c not in known]
            return {"cited": cited, "unmatched": unmatched, "count": len(cited), "all_grounded": len(unmatched) == 0}

        # ---------------- 不启用 RAG（对比实验 / 纯模型回答） ----------------
        if not self.rag_enabled:
            add_step("decision", "未启用 RAG，直接由本地模型回答（不调用任何工具）", round_no=1)
            yield snapshot(status="running")
            try:
                resp = self._chat(self._build_messages(question, history), tools=None)
                accumulate(resp)
                answer = _message_content(resp["message"]) or "（模型返回了空内容）"
                stats["citation_check"] = check_citations(answer)
                add_step("final", f"最终答案（{len(answer)} 字符，无文档检索）", elapsed=resp["elapsed"], round_no=1)
            except Exception as exc:  # noqa: BLE001
                answer = f"调用本地模型失败：{exc}"
                add_step("error", answer, round_no=1)
                yield snapshot(answer=answer, status="error", final=True)
                return
            yield snapshot(answer=answer, status="done", final=True)
            return

        # ---------------- 启用 RAG ----------------
        if self.tools is None or self.index is None or not self.index.is_ready():
            try:
                if self.index is None:
                    self.index = RAGIndex(auto_load=True)
                if not self.index.is_ready():
                    self.index.build_index(verbose=self.verbose)
                self.tools = AgentTools(self.index, top_k=self.top_k, retrieval_mode=self.retrieval_mode)
            except Exception as exc:  # noqa: BLE001
                msg = f"索引尚未就绪且自动构建失败：{exc}。请先运行 `python ingest.py`。"
                add_step("error", msg)
                yield snapshot(answer=msg, status="error", final=True)
                return

        messages = self._build_messages(question, history)
        tool_schemas = self.tools.schemas()
        retrieval_done = False
        fallback_done = False
        calc_called = False
        calc_nudged = False
        final_answer: Optional[str] = None
        final_status = "done"
        pending_partial = ""

        def build_fallback_context(round_no: int, reason: str) -> Optional[str]:
            """强制兜底：直接执行一次混合检索，把结果组织成 user 消息，返回给模型。"""
            nonlocal retrieval_done, fallback_done
            k = max(self.top_k, 4)
            fallback_done = True
            t_fb = time.time()
            try:
                hits = self.index.search(question, top_k=k, mode="hybrid")
            except Exception as exc:  # noqa: BLE001
                add_step("fallback", f"{reason}；系统尝试兜底混合检索但失败", round_no=round_no, elapsed=time.time() - t_fb)
                add_step("observation", f"兜底检索失败：{exc}", round_no=round_no, elapsed=time.time() - t_fb)
                retrieval_done = True
                return None
            fb_elapsed = time.time() - t_fb
            hits = hits or []
            register_search_hits(hits, "fallback")
            stats["fallback_used"] = True
            retrieval_done = True
            add_step(
                "fallback",
                f"{reason}；系统自动执行混合检索（hybrid, top_k={k}, 命中 {len(hits)} 个片段）",
                round_no=round_no, elapsed=fb_elapsed,
            )
            if hits:
                obs = "命中：" + "、".join(f"{h['chunk_id']}({h['score']:.4f})" for h in hits[:5])
            else:
                obs = "混合检索没有命中任何片段"
            add_step("observation", obs, round_no=round_no,
                     detail=_compact([{k2: h.get(k2) for k2 in ("chunk_id", "score", "vector_score", "bm25_score")} for h in hits], 1200))
            lines = ["【系统兜底检索结果】模型未先调用检索工具，系统已自动对用户问题执行混合检索，结果如下："]
            for i, h in enumerate(hits, 1):
                lines.append(
                    f"[{i}] chunk_id={h['chunk_id']} | 来源: {h['source']} | 标题: {h.get('title', '')}"
                    + (f" | 小标题: {h['heading']}" if h.get("heading") else "")
                    + f"\n{h['text']}"
                )
            if not hits:
                lines.append("（没有任何命中片段）")
            lines.append(
                "请严格依据以上检索结果回答用户问题，引用格式为 [来源: 文件名#块号]；"
                "如果以上内容与问题无关或不足以回答，请明确回答“文档中未找到相关信息”，不要编造。"
            )
            return "\n\n".join(lines)

        for round_no in range(1, max_rounds + 1):
            # 1) 调用 LLM
            try:
                resp = self._chat(messages, tools=tool_schemas)
            except Exception as exc:  # noqa: BLE001
                msg = f"调用本地模型失败：{exc}"
                add_step("error", msg, round_no=round_no)
                final_answer = msg
                final_status = "error"
                break
            accumulate(resp)
            llm_elapsed = resp["elapsed"]
            msg = resp["message"]
            content = _message_content(msg)
            tool_calls = msg.get("tool_calls") or []

            # 2) 没有工具调用 -> 可能是最终答案
            if not tool_calls:
                if not content:
                    # 空响应：记录并尝试一次不带工具的强制作答
                    add_step("decision", f"第 {round_no} 轮：模型返回空内容，重试直接作答", round_no=round_no, elapsed=llm_elapsed)
                    try:
                        resp2 = self._chat(messages + [{"role": "user", "content": "请直接给出最终答案。"}], tools=None)
                        accumulate(resp2)
                        content = _message_content(resp2["message"])
                        llm_elapsed += resp2["elapsed"]
                    except Exception as exc:  # noqa: BLE001
                        add_step("error", f"重试失败：{exc}", round_no=round_no)
                    if not content:
                        content = "（模型没有返回有效内容，请稍后重试或检查 Ollama 服务状态。）"
                        final_answer = content
                        final_status = "error"
                        add_step("error", "模型连续返回空内容", round_no=round_no, elapsed=llm_elapsed)
                        break

                if not retrieval_done and not fallback_done:
                    # 模型没检索就直接作答 -> 触发强制兜底
                    add_step("decision", f"第 {round_no} 轮：模型未调用检索工具就直接作答，触发兜底检索",
                             round_no=round_no, elapsed=llm_elapsed)
                    messages.append({"role": "assistant", "content": content})
                    ctx = build_fallback_context(round_no, "模型未先调用检索工具")
                    if ctx:
                        messages.append({"role": "user", "content": ctx})
                    else:
                        messages.append({"role": "user", "content": "此前自动检索失败，请如实告知用户暂时无法检索本地文档。"})
                    pending_partial = ""
                    yield snapshot(status="running")
                    if round_no == max_rounds:
                        # 已经是最后一轮，退出循环后进入强制最终作答
                        break
                    continue

                # 数值计算强制走 calculator：回答中出现算式但从未调用计算器 -> 提醒模型调用后再作答
                if not calc_called and not calc_nudged and round_no < max_rounds \
                        and self._looks_like_calculation(question, content):
                    calc_nudged = True
                    add_step("decision", f"第 {round_no} 轮：回答包含数值计算但尚未调用 calculator，要求先计算再作答",
                             round_no=round_no, elapsed=llm_elapsed)
                    messages.append({"role": "assistant", "content": content})
                    messages.append({"role": "user", "content": (
                        "【系统提醒】你在回答中直接进行了数值计算，但没有调用 calculator 工具。"
                        "请立即调用 calculator，把需要的算式（如 22 + 6*0.5、22 + 3 - 24 等）逐个计算，"
                        "再依据计算结果重新给出最终答案，并保留 [来源: 文件名#块号] 引用。"
                    )})
                    yield snapshot(status="running")
                    continue

                # 正常结束：模型给出了最终答案
                add_step("decision", f"第 {round_no} 轮：已有足够信息，不再调用工具，生成最终答案",
                         round_no=round_no, elapsed=llm_elapsed)
                final_answer = content
                add_step("final", f"生成最终答案（{len(content)} 字符）", round_no=round_no)
                break

            # 3) 有工具调用：记录决策、回填 assistant(tool_calls)、逐个执行并回填 tool 消息
            names = []
            normalized_calls: List[Dict[str, Any]] = []
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                func = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(func.get("name") or tc.get("name") or "").strip()
                raw_args = func.get("arguments", tc.get("arguments"))
                args = parse_arguments(raw_args)
                names.append(name or "(未知工具)")
                normalized_calls.append({"name": name, "args": args, "raw": tc})
            add_step("decision", f"第 {round_no} 轮：模型决定调用 {len(names)} 个工具 → {', '.join(names)}",
                     round_no=round_no, elapsed=llm_elapsed, args={"tools": names})

            assistant_tool_calls: List[Dict[str, Any]] = []
            for nc in normalized_calls:
                raw_tc = nc["raw"]
                if isinstance(raw_tc, dict) and isinstance(raw_tc.get("function"), dict):
                    assistant_tool_calls.append(raw_tc)
                else:
                    assistant_tool_calls.append({"function": {"name": nc["name"], "arguments": nc["args"]}})
            messages.append({"role": "assistant", "content": content, "tool_calls": assistant_tool_calls})

            for nc in normalized_calls[:8]:
                name, args = nc["name"], nc["args"]
                sig = _compact(args, 160)
                add_step("tool_call", f"{name}({sig})", tool=name, args=args, round_no=round_no)
                yield snapshot(status="running")  # 让 UI 先看到“正在调用工具”

                t_tool = time.time()
                raw_result = self.tools.execute(name, args)
                tool_elapsed = time.time() - t_tool
                stats["tool_calls"] += 1
                try:
                    parsed = json.loads(raw_result)
                    if not isinstance(parsed, dict):
                        parsed = {"ok": True, "value": parsed}
                except Exception:
                    parsed = {"ok": False, "error": "工具返回非 JSON 文本", "raw": raw_result[:200]}

                if name in ("search_documents", "read_document", "list_documents"):
                    # 三类文档类工具都说明模型已经查阅文档库（list_documents 用于列举类问题），不再触发兜底
                    stats["retrieval_tool_calls"] += 1
                    retrieval_done = True
                if name == "calculator":
                    calc_called = True

                if name == "search_documents":
                    if parsed.get("ok") and isinstance(parsed.get("hits"), list):
                        register_search_hits(parsed["hits"], "search_documents")
                        obs = self._summarize_search(parsed)
                    else:
                        obs = f"检索失败：{parsed.get('error', '未知错误')}"
                elif name == "list_documents":
                    docs = parsed.get("documents", []) if parsed.get("ok") else []
                    obs = f"共 {len(docs)} 份文档：" + "、".join(d.get("source", "") for d in docs) if parsed.get("ok") \
                        else f"失败：{parsed.get('error', '未知错误')}"
                elif name == "read_document":
                    if parsed.get("ok"):
                        register_read_chunks(parsed.get("text", ""), parsed.get("filename", ""))
                        obs = (f"读取 {parsed.get('filename')} 第 {parsed.get('start_chunk')}~{parsed.get('end_chunk')} 块"
                               f"（共 {parsed.get('total_chunks')} 块，{parsed.get('chars')} 字符"
                               + ("，内容已截断" if parsed.get("truncated") else "") + "）")
                    else:
                        obs = f"读取失败：{parsed.get('error', '未知错误')}"
                elif name == "calculator":
                    obs = (f"{parsed.get('normalized', parsed.get('expression', ''))} = {parsed.get('display')}"
                           if parsed.get("ok") else f"计算失败：{parsed.get('error', '未知错误')}")
                elif name == "get_current_time":
                    obs = f"{parsed.get('datetime')} {parsed.get('weekday')}" if parsed.get("ok") else f"失败：{parsed.get('error')}"
                else:
                    obs = f"未知工具：{name}" if parsed.get("ok") is not False else f"失败：{parsed.get('error', '')}"

                add_step("observation", obs, tool=name, round_no=round_no, elapsed=tool_elapsed,
                         detail=raw_result[:1200])
                tool_content = raw_result if len(raw_result) <= 8000 else raw_result[:8000] + "…(截断)"
                messages.append({"role": "tool", "tool_name": name, "content": tool_content})
                yield snapshot(status="running")

            # 4) 工具执行完仍没有任何检索 -> 第二轮后强制兜底
            if not retrieval_done and not fallback_done and round_no >= 2:
                add_step("decision", f"第 {round_no} 轮结束：模型已调用工具但始终未检索文档，系统触发兜底",
                         round_no=round_no)
                ctx = build_fallback_context(round_no, "模型连续多轮未调用检索工具")
                messages.append({"role": "user", "content": ctx or "此前自动检索失败，请如实告知用户暂时无法检索本地文档。"})
                yield snapshot(status="running")

        # ---------------- 循环结束后仍没有最终答案：强制生成 ----------------
        if final_answer is None:
            add_step("decision", f"达到最大步数（{max_rounds} 轮），强制模型基于已有结果给出最终答案",
                     round_no=max_rounds)
            instr = "请立即基于以上工具结果与检索内容，直接给出最终答案（不要再调用工具）。必须用 [来源: 文件名#块号] 标注引用；若信息不足以回答，请明确说明“文档中未找到相关信息”。"
            try:
                resp_f = self._chat(messages + [{"role": "user", "content": instr}], tools=None)
                accumulate(resp_f)
                final_answer = _message_content(resp_f["message"])
                if not final_answer:
                    final_answer = "（模型未能在步数限制内给出最终答案，请重试或检查模型输出。）"
                    final_status = "error"
                    add_step("error", "强制最终作答返回空内容", round_no=max_rounds, elapsed=resp_f["elapsed"])
                else:
                    add_step("final", f"强制生成最终答案（{len(final_answer)} 字符）", round_no=max_rounds, elapsed=resp_f["elapsed"])
            except Exception as exc:  # noqa: BLE001
                final_answer = f"调用本地模型失败：{exc}"
                final_status = "error"
                add_step("error", final_answer, round_no=max_rounds)

        stats["citation_check"] = check_citations(final_answer or "")
        yield snapshot(answer=final_answer or "", status=final_status, final=True)

    @staticmethod
    def _looks_like_calculation(question: str, answer: str) -> bool:
        """启发式判断：问题涉及数值计算且回答中出现了自行计算的算式/等式。"""
        q = question or ""
        a = answer or ""
        if not re.search(r"\d", q):
            return False
        math_words = ("多少", "几", "计算", "费用", "价格", "比例", "百分比", "占", "折算",
                      "平均", "至少", "需支付", "得分", "合计", "之和", "总共", "一共", "倍", "单价")
        if not any(w in q for w in math_words):
            return False
        for pat in (
            r"\d+(?:\.\d+)?\s*[×xX*÷/＋+]\s*\d+(?:\.\d+)?",
            r"\d+(?:\.\d+)?\s*[-−]\s*\d+(?:\.\d+)?\s*=",
            r"=\s*-?\d+(?:\.\d+)?",
            r"\d+(?:\.\d+)?\s*[×xX*÷]\s*\d",
        ):
            if re.search(pat, a):
                return True
        return False

    @staticmethod
    def _summarize_search(parsed: Dict[str, Any]) -> str:
        hits = parsed.get("hits") or []
        mode = parsed.get("mode", "")
        if not hits:
            return f"检索（{mode}）未命中任何片段"
        parts = []
        for h in hits[:5]:
            sc = h.get("score")
            sc_s = f"{sc:.4f}" if isinstance(sc, (int, float)) else str(sc)
            parts.append(f"{h.get('chunk_id')}({sc_s})")
        more = f" 等 {len(hits)} 个" if len(hits) > 5 else ""
        return f"检索（{mode}）命中 {len(hits)} 个片段：" + "、".join(parts) + more


if __name__ == "__main__":
    # 简单命令行自测：python agent.py "问题"
    import argparse

    ap = argparse.ArgumentParser(description="RAGAgent 自测")
    ap.add_argument("question", nargs="+", help="要提问的问题")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", default=DEFAULT_MODE, choices=["hybrid", "vector", "bm25"])
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--no-rag", action="store_true")
    args = ap.parse_args()
    ag = RAGAgent(model=args.model, retrieval_mode=args.mode, top_k=args.top_k,
                  rag_enabled=not args.no_rag, verbose=True)
    res = ag.run(" ".join(args.question))
    print(json.dumps({"answer": res["answer"], "steps": res["steps"], "stats": res["stats"]},
                     ensure_ascii=False, indent=2))
