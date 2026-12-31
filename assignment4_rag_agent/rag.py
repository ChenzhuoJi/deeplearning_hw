# -*- coding: utf-8 -*-
"""rag.py —— 本地文档 RAG 核心模块

功能：
  1. 多格式文档加载：.md / .txt / .pdf(pypdf) / .docx(python-docx)
  2. 标题感知的递归切块（约 420 字符 / 重叠 80 字符），保留 source、chunk_id、title、heading 元数据
  3. 调用 Ollama /api/embed 做批量向量化（主选 bge-m3，失败自动回退 nomic-embed-text）
  4. 余弦相似度向量检索 + 纯 Python BM25（中文字符 bigram）关键词检索 + RRF 融合混合检索
  5. 持久化到 storage/vectors.npy 与 storage/index.json
  6. 提供 build_index() / search() / list_docs() / read_doc() 等接口

环境变量（均可选）：
  OLLAMA_BASE_URL   Ollama 服务地址，默认 http://127.0.0.1:11434
  RAG_EMBED_MODEL   默认向量模型，默认 bge-m3
  RAG_EMBED_FALLBACK 回退向量模型，默认 nomic-embed-text
  RAG_CHUNK_SIZE    目标块大小（字符），默认 420
  RAG_CHUNK_OVERLAP 块重叠（字符），默认 80
  RAG_TOP_K         默认 top_k，默认 4
  RAG_RRF_K         RRF 平滑常数，默认 60
  RAG_RETRIEVAL_MODE 默认检索模式 hybrid / vector / bm25，默认 hybrid
  RAG_DOCS_DIR      文档目录，默认 <项目>/docs
  RAG_STORAGE_DIR   索引目录，默认 <项目>/storage
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests

logger = logging.getLogger("rag")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ----------------------------------------------------------------------------
# 默认配置
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "bge-m3")
DEFAULT_EMBED_FALLBACK = os.getenv("RAG_EMBED_FALLBACK", "nomic-embed-text")
DEFAULT_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "420"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "80"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
DEFAULT_RRF_K = int(os.getenv("RAG_RRF_K", "60"))
DEFAULT_MODE = os.getenv("RAG_RETRIEVAL_MODE", "hybrid")
DEFAULT_BM25_K1 = float(os.getenv("RAG_BM25_K1", "1.5"))
DEFAULT_BM25_B = float(os.getenv("RAG_BM25_B", "0.75"))
DEFAULT_DOCS_DIR = Path(os.getenv("RAG_DOCS_DIR", str(BASE_DIR / "docs")))
DEFAULT_STORAGE_DIR = Path(os.getenv("RAG_STORAGE_DIR", str(BASE_DIR / "storage")))

SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
DOC_TYPE_NAMES = {".md": "markdown", ".markdown": "markdown", ".txt": "text", ".pdf": "pdf", ".docx": "docx"}

INDEX_SCHEMA_VERSION = 2


# ----------------------------------------------------------------------------
# 文档加载
# ----------------------------------------------------------------------------
class DocumentLoadError(RuntimeError):
    pass


def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover
        raise DocumentLoadError(f"缺少 pypdf，无法读取 PDF：{exc}") from exc
    reader = PdfReader(str(path))
    pages: List[str] = []
    item_start = re.compile(r"^(?:\d+[.、)）]|[一二三四五六七八九十]+、|[①②③④⑤⑥⑦⑧⑨⑩]|附(?:表|录)|[（(][一二三四五六七八九十\d]+[)）])")
    for idx, page in enumerate(reader.pages, 1):
        try:
            txt = page.extract_text() or ""
        except Exception as exc:
            logger.warning("PDF %s 第 %d 页提取失败：%s", path.name, idx, exc)
            txt = ""
        raw_lines = [ln.strip() for ln in txt.splitlines()]
        # 合并 PDF 自动换行造成的句中折行（上一行不是句末标点且下一行不是新条目/标题时拼回同一段）
        merged_lines: List[str] = []
        for ln in raw_lines:
            if not ln:
                merged_lines.append("")
                continue
            if merged_lines and merged_lines[-1] and not re.search(r"[。！？!?:：；;]$", merged_lines[-1]) \
                    and not item_start.match(ln):
                prev = merged_lines[-1]
                if prev[-1].isascii() and prev[-1].isalnum() and ln[0].isascii() and ln[0].isalnum():
                    merged_lines[-1] = prev + " " + ln
                else:
                    merged_lines[-1] = prev + ln
            else:
                merged_lines.append(ln)
        txt = "\n".join(merged_lines).strip()
        if txt:
            pages.append(txt)
    if not pages:
        raise DocumentLoadError("PDF 中未提取到任何文本（可能是扫描件）")
    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except Exception as exc:  # pragma: no cover
        raise DocumentLoadError(f"缺少 python-docx，无法读取 DOCX：{exc}") from exc
    document = docx.Document(str(path))
    parts: List[str] = []
    for para in document.paragraphs:
        t = para.text.strip()
        if t:
            parts.append(t)
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    if not text:
        raise DocumentLoadError("DOCX 中未提取到任何文本")
    return text


def load_document(path: Path) -> Tuple[str, str]:
    """加载单个文档，返回 (纯文本, 类型名)。"""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise DocumentLoadError(f"不支持的文档类型：{ext}")
    if ext == ".pdf":
        text = _load_pdf(path)
    elif ext == ".docx":
        text = _load_docx(path)
    else:
        text = _read_text_file(path)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        raise DocumentLoadError("文档内容为空")
    return text, DOC_TYPE_NAMES[ext]


def extract_title(text: str, filename: str) -> str:
    for line in text.splitlines()[:12]:
        m = re.match(r"^#\s+(.+?)\s*#*\s*$", line.strip())
        if m:
            return m.group(1).strip()
    return Path(filename).stem


# ----------------------------------------------------------------------------
# 切块：标题感知 + 递归字符切分 + 重叠打包
# ----------------------------------------------------------------------------
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def split_markdown_sections(text: str) -> List[Tuple[str, str]]:
    """按 Markdown 标题分节，返回 [(heading, body), ...]。代码块内的 # 不视为标题。"""
    sections: List[Tuple[str, str]] = []
    heading = ""
    buf: List[str] = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue
        m = None if in_fence else _HEADING_RE.match(stripped)
        if m:
            if any(x.strip() for x in buf):
                sections.append((heading, "\n".join(buf).strip()))
            heading = m.group(2).strip().rstrip("#").strip()
            buf = []
        else:
            buf.append(line)
    if any(x.strip() for x in buf):
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _split_keep_separator(text: str, sep: str) -> List[str]:
    parts = text.split(sep)
    out: List[str] = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            out.append(part + sep)
        elif part:
            out.append(part)
    return out


def recursive_split(text: str, max_len: int, separators: Optional[Sequence[str]] = None) -> List[str]:
    """递归字符切分：优先在段落/换行/句末标点处断开，保证每段 <= max_len。"""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_len:
        return [text]
    seps = list(_SEPARATORS if separators is None else separators)
    for i, sep in enumerate(seps):
        if sep == "":
            return [text[j:j + max_len] for j in range(0, len(text), max_len)]
        if sep in text:
            parts = _split_keep_separator(text, sep)
            if len(parts) <= 1:
                continue
            out: List[str] = []
            for part in parts:
                if not part.strip():
                    continue
                if len(part) > max_len:
                    out.extend(recursive_split(part, max_len, seps[i + 1:]))
                else:
                    out.append(part)
            return out
    return [text[j:j + max_len] for j in range(0, len(text), max_len)]


def _overlap_tail(cur: str, overlap: int) -> str:
    """取上一块末尾约 overlap 字符作为重叠；尽量从完整句子/行的开头开始。"""
    if overlap <= 0 or not cur:
        return ""
    tail = cur[-overlap:]
    best = -1
    for i, ch in enumerate(tail):
        if ch in "\n。！？；" and i + 1 < len(tail) and len(tail) - (i + 1) >= 24:
            best = i + 1
            break
    if best > 0:
        tail = tail[best:]
    return tail.lstrip(" \n，。；：、,.;:")


def _fit_tail(tail: str, room: int) -> str:
    """把重叠片段裁剪到 room 字符以内，尽量从分隔符之后开始。"""
    if not tail or room < 24:
        return ""
    if len(tail) <= room:
        return tail
    cut = tail[-room:]
    for sep in ("\n", "。", "；", "，", " "):
        pos = cut.find(sep)
        if 0 <= pos < len(cut) - 24:
            cut = cut[pos + 1:]
            break
    return cut.lstrip(" \n，。；：、,.;:")


def chunk_document(text: str, filename: str, doc_title: str,
                   chunk_size: int = DEFAULT_CHUNK_SIZE,
                   chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """把一篇文档切成带元数据的块列表（chunk_index 从 1 开始）。

    策略：Markdown 先按标题分节（其他格式按段落），每节递归切成句子级小片段；
    然后跨节贪心打包到接近 chunk_size，跨块时携带上一块末尾约 chunk_overlap 字符作为重叠。
    一个块内跨越多个小节时，会在小节开头插入【小标题】标记；块元数据 heading 记录块首小标题。
    """
    ext = Path(filename).suffix.lower()
    is_markdown = ext in (".md", ".markdown")
    if is_markdown:
        sections = split_markdown_sections(text)
    else:
        # 纯文本 / PDF / DOCX：按段落切分，不解析 Markdown 标题
        sections = []
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if para:
                sections.append(("", para))
        if not sections:
            sections = [("", text)]

    # 1) 展开为句子级小片段 [(heading, piece), ...]
    pieces: List[Tuple[str, str]] = []
    for heading, body in sections:
        if not body.strip():
            continue
        prefix_len = len(f"【{heading}】\n") if heading else 0
        budget = max(140, chunk_size - prefix_len)
        fine = max(80, min(180, budget // 2))
        for p in recursive_split(body, fine):
            p = p.strip()
            if p:
                pieces.append((heading, p))

    # 2) 跨节贪心打包 + 重叠
    def render(heading: str, piece: str) -> str:
        return f"【{heading}】\n{piece}" if heading else piece

    chunks: List[Dict[str, Any]] = []
    cur = ""
    cur_heading = ""
    last_heading_in_cur: Optional[str] = None
    for heading, piece in pieces:
        first_render = render(heading, piece)
        if len(first_render) > chunk_size:
            first_render = first_render[:chunk_size]
        if not cur:
            cur = first_render
            cur_heading = heading
            last_heading_in_cur = heading
            continue
        inline = piece if (not heading or heading == last_heading_in_cur) else first_render
        if len(cur) + 1 + len(inline) <= chunk_size:
            cur = cur + "\n" + inline
            last_heading_in_cur = heading
            continue
        # 当前块装不下：输出当前块，并携带上一块末尾的重叠
        chunks.append({"heading": cur_heading, "text": cur})
        tail = _overlap_tail(cur, chunk_overlap)
        head_for_new = first_render
        if tail and heading and f"【{heading}】" in tail:
            # 重叠片段已包含当前小节标记，避免重复
            head_for_new = piece[:chunk_size]
        tail = _fit_tail(tail, chunk_size - len(head_for_new) - 1)
        if tail:
            cur = tail + "\n" + head_for_new
            if len(cur) > chunk_size:
                cur = head_for_new
        else:
            cur = head_for_new
        cur_heading = heading
        last_heading_in_cur = heading
    if cur:
        chunks.append({"heading": cur_heading, "text": cur})

    if not chunks and text.strip():
        chunks = [{"heading": "", "text": text.strip()[:chunk_size]}]

    out: List[Dict[str, Any]] = []
    for i, c in enumerate(chunks, 1):
        out.append({
            "chunk_id": f"{filename}#{i}",
            "chunk_index": i,
            "source": filename,
            "doc_type": DOC_TYPE_NAMES.get(ext, ext.lstrip(".")),
            "title": doc_title,
            "heading": c["heading"],
            "text": c["text"],
            "char_len": len(c["text"]),
        })
    return out


# ----------------------------------------------------------------------------
# 中文 BM25（字符 bigram + 英文/数字词）
# ----------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._:\-/][A-Za-z0-9]+)*")


def tokenize_zh(text: str) -> List[str]:
    """中文连续汉字切成 bigram（另保留长度 2~8 的整串），英文/数字按词切分并小写。"""
    tokens: List[str] = []
    if not text:
        return tokens
    for m in _TOKEN_RE.finditer(text):
        s = m.group(0)
        if "\u4e00" <= s[0] <= "\u9fff":
            if len(s) == 1:
                tokens.append(s)
            else:
                for i in range(len(s) - 1):
                    tokens.append(s[i:i + 2])
                if 2 <= len(s) <= 8:
                    tokens.append(s)
        else:
            tokens.append(s.lower())
    return tokens


class BM25Index:
    """Okapi BM25 的纯 Python 实现。"""

    def __init__(self, texts: Sequence[str], k1: float = DEFAULT_BM25_K1, b: float = DEFAULT_BM25_B):
        self.k1 = float(k1)
        self.b = float(b)
        self.N = len(texts)
        self.tf: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()
        for t in texts:
            toks = tokenize_zh(t)
            c = Counter(toks)
            self.tf.append(c)
            self.doc_lens.append(len(toks))
            df.update(c.keys())
        self.avgdl = (sum(self.doc_lens) / self.N) if self.N else 0.0
        self.idf: Dict[str, float] = {
            term: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0) for term, n in df.items()
        }

    def score_all(self, query: str, allowed: Optional[Sequence[bool]] = None) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        if not self.N:
            return scores
        q_terms = list(dict.fromkeys(tokenize_zh(query)))  # 去重，避免查询词重复放大
        avgdl = self.avgdl or 1.0
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                if allowed is not None and not allowed[i]:
                    continue
                f = c.get(term, 0)
                if not f:
                    continue
                dl = self.doc_lens[i]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[i] += idf * f * (self.k1 + 1.0) / denom
        return scores

    def search(self, query: str, top_k: Optional[int] = None,
               allowed: Optional[Sequence[bool]] = None) -> List[Tuple[int, float]]:
        scores = self.score_all(query, allowed=allowed)
        order = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        if top_k is not None:
            order = order[:top_k]
        return [(i, float(scores[i])) for i in order]


# ----------------------------------------------------------------------------
# Ollama 向量模型客户端（带回退）
# ----------------------------------------------------------------------------
class OllamaEmbedder:
    """调用 Ollama /api/embed 做批量向量化；主模型不可用时自动回退到备用模型。"""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 fallback_model: Optional[str] = None, timeout: int = 180, batch_size: int = 16):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or DEFAULT_EMBED_MODEL
        self.fallback_model = fallback_model if fallback_model is not None else DEFAULT_EMBED_FALLBACK
        self.timeout = timeout
        self.batch_size = max(1, int(batch_size))
        self.session = requests.Session()
        self.active_model: Optional[str] = None
        self.warnings: List[str] = []
        self._available: Optional[List[str]] = None

    def _list_models(self) -> List[str]:
        if self._available is not None:
            return self._available
        try:
            r = self.session.get(f"{self.base_url}/api/tags", timeout=10)
            r.raise_for_status()
            self._available = [m.get("name", "") for m in r.json().get("models", [])]
        except Exception:
            self._available = []
        return self._available

    def _is_available(self, name: str) -> Optional[bool]:
        """返回 True/False；无法获取模型列表时返回 None（交给实际请求判断）。"""
        models = self._list_models()
        if not models:
            return None
        base = name.split(":")[0]
        for m in models:
            if m == name or m.split(":")[0] == base:
                return True
        return False

    def _embed_with_model(self, model: str, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            try:
                r = self.session.post(
                    f"{self.base_url}/api/embed",
                    json={"model": model, "input": batch},
                    timeout=self.timeout,
                )
                if r.status_code == 404 and "/api/embed" in r.text:
                    return self._embed_legacy(model, texts)
                r.raise_for_status()
                data = r.json()
                embs = data.get("embeddings")
                if embs is None:
                    if "embedding" in data:
                        embs = [data["embedding"]]
                    else:
                        raise RuntimeError(f"/api/embed 返回格式异常：{str(data)[:200]}")
                if len(embs) != len(batch):
                    raise RuntimeError(f"返回向量数({len(embs)})与输入数({len(batch)})不一致")
                out.extend(embs)
            except requests.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.response.text[:200]
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {exc.response.status_code}: {detail}") from exc
        return out

    def _embed_legacy(self, model: str, texts: Sequence[str]) -> List[List[float]]:
        """兼容旧版 /api/embeddings 接口（逐条）。"""
        out: List[List[float]] = []
        for t in texts:
            r = self.session.post(
                f"{self.base_url}/api/embeddings",
                json={"model": model, "prompt": t},
                timeout=self.timeout,
            )
            r.raise_for_status()
            out.append(r.json()["embedding"])
        return out

    def embed(self, texts: Sequence[str]) -> Tuple[np.ndarray, str]:
        """返回 (L2 归一化后的 float32 矩阵, 实际使用的模型名)。"""
        clean = [t if isinstance(t, str) and t.strip() else " " for t in texts]
        if not clean:
            return np.zeros((0, 0), dtype=np.float32), self.model
        candidates: List[str] = []
        for m in (self.model, self.fallback_model):
            if m and m not in candidates:
                candidates.append(m)
        errors: List[str] = []
        for cand in candidates:
            avail = self._is_available(cand)
            if avail is False:
                errors.append(f"{cand}: 模型未拉取")
                if cand == self.model and self.fallback_model:
                    self.warnings.append(f"向量模型 {self.model} 不可用，回退到 {self.fallback_model}")
                continue
            try:
                vecs = self._embed_with_model(cand, clean)
                arr = np.asarray(vecs, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] != len(clean):
                    raise RuntimeError(f"向量矩阵形状异常：{arr.shape}")
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                arr = (arr / norms).astype(np.float32)
                self.active_model = cand
                if cand != self.model:
                    msg = f"向量模型 {self.model} 不可用，已回退到 {cand}"
                    if msg not in self.warnings:
                        self.warnings.append(msg)
                return arr, cand
            except Exception as exc:
                errors.append(f"{cand}: {exc}")
                if cand == self.model:
                    self.warnings.append(f"向量模型 {self.model} 调用失败，尝试回退")
                continue
        raise RuntimeError("向量化失败，所有候选模型均不可用：" + "；".join(errors))


# ----------------------------------------------------------------------------
# RAG 索引
# ----------------------------------------------------------------------------
class RAGIndex:
    """本地文档索引：构建、持久化、向量 + BM25 + RRF 混合检索。"""

    def __init__(self, docs_dir: Optional[Path] = None, storage_dir: Optional[Path] = None,
                 embed_model: Optional[str] = None, embed_fallback: Optional[str] = None,
                 chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None,
                 default_mode: Optional[str] = None, top_k: Optional[int] = None,
                 base_url: Optional[str] = None, auto_load: bool = True):
        self.docs_dir = Path(docs_dir) if docs_dir else DEFAULT_DOCS_DIR
        self.storage_dir = Path(storage_dir) if storage_dir else DEFAULT_STORAGE_DIR
        self.requested_embed_model = embed_model or DEFAULT_EMBED_MODEL
        self.embed_fallback = embed_fallback if embed_fallback is not None else DEFAULT_EMBED_FALLBACK
        self.chunk_size = int(chunk_size or DEFAULT_CHUNK_SIZE)
        self.chunk_overlap = int(chunk_overlap or DEFAULT_CHUNK_OVERLAP)
        self.default_mode = (default_mode or DEFAULT_MODE).lower()
        self.default_top_k = int(top_k or DEFAULT_TOP_K)
        self.base_url = base_url or DEFAULT_BASE_URL
        self.rrf_k = DEFAULT_RRF_K

        self.meta: Dict[str, Any] = {}
        self.chunks: List[Dict[str, Any]] = []
        self.vectors: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Index] = None
        self._query_embedder: Optional[OllamaEmbedder] = None
        self.ready: bool = False
        if auto_load:
            try:
                self.load()
            except Exception as exc:
                logger.info("未加载到已有索引：%s", exc)

    # ---------------- 路径与状态 ----------------
    @property
    def index_json_path(self) -> Path:
        return self.storage_dir / "index.json"

    @property
    def vectors_path(self) -> Path:
        return self.storage_dir / "vectors.npy"

    @property
    def embed_model(self) -> str:
        return self.meta.get("embed_model", self.requested_embed_model)

    @property
    def dim(self) -> int:
        return int(self.meta.get("dim", 0))

    def is_ready(self) -> bool:
        return bool(self.ready and self.vectors is not None and len(self.chunks) > 0)

    # ---------------- 构建索引 ----------------
    def discover_files(self) -> List[Path]:
        if not self.docs_dir.exists():
            return []
        files: List[Path] = []
        for p in sorted(self.docs_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file():
                continue
            if p.name.startswith(".") or p.name.startswith("~$"):
                continue
            if p.suffix.lower() in SUPPORTED_EXTS:
                files.append(p)
        return files

    def build_index(self, embed_model: Optional[str] = None, verbose: bool = True,
                    progress_cb=None) -> Dict[str, Any]:
        """扫描 docs/、切块、向量化并写入 storage/。返回索引统计信息。"""
        t0 = time.time()
        docs_dir = self.docs_dir
        docs_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        files = self.discover_files()
        if not files:
            raise RuntimeError(f"文档目录 {docs_dir} 中没有可索引的文件（支持 .md/.txt/.pdf/.docx）")

        model_req = embed_model or self.requested_embed_model
        embedder = OllamaEmbedder(base_url=self.base_url, model=model_req, fallback_model=self.embed_fallback)

        documents: List[Dict[str, Any]] = []
        all_chunks: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for fi, path in enumerate(files, 1):
            try:
                text, doc_type = load_document(path)
                title = extract_title(text, path.name)
                chunks = chunk_document(text, path.name, title, self.chunk_size, self.chunk_overlap)
                if not chunks:
                    raise DocumentLoadError("切块结果为空")
            except Exception as exc:
                msg = f"跳过 {path.name}：{exc}"
                warnings.append(msg)
                logger.warning(msg)
                continue
            documents.append({
                "source": path.name,
                "type": doc_type,
                "title": title,
                "chars": len(text),
                "chunk_count": len(chunks),
                "size_bytes": path.stat().st_size,
            })
            all_chunks.extend(chunks)
            if verbose:
                logger.info("[%d/%d] %s -> %d 块，%d 字符", fi, len(files), path.name, len(chunks), len(text))
            if progress_cb:
                progress_cb(fi, len(files), path.name)

        if not all_chunks:
            raise RuntimeError("所有文档均加载失败，无法构建索引：" + "；".join(warnings))

        t_embed = time.time()
        texts = [c["text"] for c in all_chunks]
        try:
            vectors, used_model = embedder.embed(texts)
        except Exception as exc:
            raise RuntimeError(f"向量化失败：{exc}") from exc
        embed_seconds = time.time() - t_embed
        warnings.extend(dict.fromkeys(embedder.warnings))
        dim = int(vectors.shape[1])

        # 持久化
        np.save(self.vectors_path, vectors.astype(np.float32))
        char_lens = [c["char_len"] for c in all_chunks]
        stats = {
            "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "docs_count": len(documents),
            "chunks_count": len(all_chunks),
            "dim": dim,
            "embed_model": used_model,
            "embed_model_requested": model_req,
            "embed_seconds": round(embed_seconds, 3),
            "total_seconds": round(time.time() - t0, 3),
            "vector_file_bytes": int(vectors.nbytes),
            "chunk_chars": {
                "min": int(min(char_lens)),
                "avg": round(sum(char_lens) / len(char_lens), 1),
                "max": int(max(char_lens)),
            },
            "warnings": warnings,
        }
        meta = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "built_at": stats["built_at"],
            "embed_model": used_model,
            "embed_model_requested": model_req,
            "dim": dim,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "rrf_k": self.rrf_k,
            "bm25": {"k1": DEFAULT_BM25_K1, "b": DEFAULT_BM25_B, "tokenizer": "cjk-bigram+word"},
            "docs_dir": str(docs_dir),
            "documents": documents,
            "chunks": all_chunks,
            "stats": stats,
        }
        tmp = self.index_json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_json_path)

        self.meta = meta
        self.chunks = all_chunks
        self.vectors = vectors.astype(np.float32)
        self.bm25 = BM25Index(texts, k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
        self._query_embedder = None
        self.ready = True
        if verbose:
            logger.info(
                "索引构建完成：%d 份文档，%d 个块，维度 %d，模型 %s，向量化 %.2fs，总耗时 %.2fs",
                stats["docs_count"], stats["chunks_count"], dim, used_model,
                embed_seconds, stats["total_seconds"],
            )
            for w in warnings:
                logger.warning("提示：%s", w)
        return dict(stats)

    # ---------------- 加载索引 ----------------
    def load(self) -> None:
        if not self.index_json_path.exists() or not self.vectors_path.exists():
            raise FileNotFoundError("索引文件不存在，请先运行 ingest.py 构建索引")
        meta = json.loads(self.index_json_path.read_text(encoding="utf-8"))
        vectors = np.load(self.vectors_path).astype(np.float32)
        chunks = meta.get("chunks", [])
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise RuntimeError("索引损坏：vectors.npy 行数与 index.json 块数不一致，请重建索引")
        if meta.get("dim") and int(meta["dim"]) != vectors.shape[1]:
            raise RuntimeError("索引损坏：记录维度与向量维度不一致，请重建索引")
        self.meta = meta
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25Index([c["text"] for c in chunks],
                              k1=float(meta.get("bm25", {}).get("k1", DEFAULT_BM25_K1)),
                              b=float(meta.get("bm25", {}).get("b", DEFAULT_BM25_B)))
        self._query_embedder = None
        self.ready = True
        logger.info("已加载索引：%d 份文档，%d 个块，维度 %d，模型 %s（构建于 %s）",
                    len(meta.get("documents", [])), len(chunks), self.dim, self.embed_model, meta.get("built_at"))

    def ensure_ready(self) -> None:
        if not self.is_ready():
            if self.index_json_path.exists():
                self.load()
            else:
                raise RuntimeError("索引尚未构建，请先运行 `python ingest.py` 或调用 build_index()")

    # ---------------- 文档列表与读取 ----------------
    def list_docs(self) -> List[Dict[str, Any]]:
        if not self.meta:
            self.ensure_ready()
        out = []
        for d in self.meta.get("documents", []):
            out.append({
                "source": d["source"],
                "type": d.get("type", Path(d["source"]).suffix.lstrip(".")),
                "title": d.get("title", ""),
                "chunks": int(d.get("chunk_count", 0)),
                "chars": int(d.get("chars", 0)),
            })
        return out

    def resolve_doc_name(self, filename: str) -> Optional[str]:
        if not filename:
            return None
        name = str(filename).strip().strip("`'\"").replace("\\", "/").split("/")[-1]
        sources = [d["source"] for d in self.meta.get("documents", [])]
        if name in sources:
            return name
        low = name.lower()
        for s in sources:
            if s.lower() == low:
                return s
        # 去掉扩展名后比较
        stem = Path(name).stem.lower()
        by_stem = [s for s in sources if Path(s).stem.lower() == stem]
        if len(by_stem) == 1:
            return by_stem[0]
        # 子串模糊匹配
        cands = [s for s in sources if low and (low in s.lower() or Path(s).stem.lower() in low)]
        if cands:
            cands.sort(key=lambda s: (not s.lower().startswith(low), len(s)))
            return cands[0]
        return None

    def read_doc(self, filename: str, chunk_start: Optional[int] = 0,
                 max_chars: int = 4000) -> Dict[str, Any]:
        """读取指定文档从 chunk_start（0 起）开始的文本片段，最多 max_chars 字符。"""
        self.ensure_ready()
        source = self.resolve_doc_name(filename)
        if not source:
            return {"ok": False, "error": f"未找到文档：{filename}",
                    "available": [d["source"] for d in self.meta.get("documents", [])]}
        doc_chunks = [c for c in self.chunks if c["source"] == source]
        total = len(doc_chunks)
        try:
            start = int(chunk_start or 0)
        except Exception:
            start = 0
        start = max(0, min(start, total - 1)) if total else 0
        max_chars = max(200, int(max_chars or 4000))
        pieces: List[str] = []
        used = 0
        last = start - 1
        truncated = False
        for idx in range(start, total):
            c = doc_chunks[idx]
            piece = f"〔{c['chunk_id']}〕\n{c['text']}"
            sep = "\n\n" if pieces else ""
            if pieces and used + len(sep) + len(piece) > max_chars:
                truncated = True
                break
            if not pieces and len(piece) > max_chars:
                piece = piece[:max_chars]
                truncated = True
            pieces.append(sep + piece)
            used += len(sep) + len(piece)
            last = idx
            if truncated:
                break
        doc_info = next((d for d in self.meta.get("documents", []) if d["source"] == source), {})
        return {
            "ok": True,
            "filename": source,
            "title": doc_info.get("title", ""),
            "total_chunks": total,
            "start_chunk": start,
            "end_chunk": last,
            "next_chunk": (last + 1) if (last + 1) < total else None,
            "truncated": truncated or (last + 1) < total,
            "chars": used,
            "text": "".join(pieces),
        }

    # ---------------- 检索 ----------------
    def _allowed_mask(self, source_filter: Optional[Any] = None,
                      type_filter: Optional[Any] = None) -> Optional[List[bool]]:
        if not source_filter and not type_filter:
            return None
        if isinstance(source_filter, str):
            sfs = [x.strip() for x in re.split(r"[,，;；]", source_filter) if x.strip()]
        elif source_filter:
            sfs = [str(x).strip() for x in source_filter if str(x).strip()]
        else:
            sfs = []
        if isinstance(type_filter, str):
            tfs = [type_filter.lower().lstrip(".")]
        elif type_filter:
            tfs = [str(x).lower().lstrip(".") for x in type_filter]
        else:
            tfs = []
        mask: List[bool] = []
        for c in self.chunks:
            ok = True
            if sfs:
                src_low = c["source"].lower()
                stem_low = Path(c["source"]).stem.lower()
                ok = ok and any((f.lower() in src_low) or (f.lower() in stem_low) for f in sfs)
            if ok and tfs:
                ok = ok and (c.get("doc_type", "").lower() in tfs or
                             Path(c["source"]).suffix.lower().lstrip(".") in tfs)
            mask.append(ok)
        return mask

    def _embed_query(self, query: str) -> np.ndarray:
        if self._query_embedder is None:
            # 查询向量必须使用与索引一致的模型：不做跨模型回退，避免维度不一致
            self._query_embedder = OllamaEmbedder(
                base_url=self.base_url, model=self.embed_model,
                fallback_model=None, timeout=300, batch_size=1,
            )
        arr, used = self._query_embedder.embed([query])
        if arr.shape[1] != self.dim:
            raise RuntimeError(
                f"查询向量维度 {arr.shape[1]}（模型 {used}）与索引维度 {self.dim}（模型 {self.embed_model}）不一致，请重建索引"
            )
        return arr[0]

    def search(self, query: str, top_k: Optional[int] = None, mode: Optional[str] = None,
               source_filter: Optional[Any] = None, type_filter: Optional[Any] = None,
               min_score: Optional[float] = None) -> List[Dict[str, Any]]:
        """混合检索：返回按相关性排序的块列表。

        mode:
          - "hybrid": 向量余弦 + BM25 各自排序后做 RRF 融合（默认）
          - "vector": 纯向量余弦相似度
          - "bm25"  : 纯 BM25 关键词检索
        """
        self.ensure_ready()
        if not query or not str(query).strip():
            return []
        mode = (mode or self.default_mode or "hybrid").lower()
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"不支持的检索模式：{mode}（可选 hybrid / vector / bm25）")
        k = max(1, int(top_k or self.default_top_k))
        query = str(query).strip()
        n = len(self.chunks)

        mask = self._allowed_mask(source_filter, type_filter)
        if mask is not None and not any(mask):
            return []
        allowed_idx = [i for i in range(n) if (mask is None or mask[i])]
        if not allowed_idx:
            return []
        cand_n = min(len(allowed_idx), max(k * 4, 12))

        v_scores: Optional[np.ndarray] = None
        v_order: List[int] = []
        v_rank: Dict[int, int] = {}
        degraded_reason: Optional[str] = None
        if mode in ("hybrid", "vector"):
            try:
                qv = self._embed_query(query)
                v_scores = (self.vectors.astype(np.float32) @ qv).astype(np.float64)
                v_order = sorted(allowed_idx, key=lambda i: (-float(v_scores[i]), i))[:cand_n]
                v_rank = {i: r for r, i in enumerate(v_order, 1)}
            except Exception as exc:
                # 混合检索在向量模型暂时不可用（如 GPU 排队/超时）时降级为 BM25，保证可用性
                if mode == "vector":
                    raise
                degraded_reason = str(exc)[:200]
                logger.warning("向量查询失败，hybrid 检索降级为 BM25：%s", degraded_reason)
                v_scores, v_order, v_rank = None, [], {}

        bm_scores: Optional[np.ndarray] = None
        bm_order: List[int] = []
        bm_rank: Dict[int, int] = {}
        if mode in ("hybrid", "bm25"):
            bm_scores = self.bm25.score_all(query, allowed=mask)
            bm_order = [i for i, s in self.bm25.search(query, top_k=cand_n, allowed=mask)]
            bm_rank = {i: r for r, i in enumerate(bm_order, 1)}

        def make_item(i: int, score: float) -> Dict[str, Any]:
            c = self.chunks[i]
            item = {
                "chunk_id": c["chunk_id"],
                "chunk_index": c["chunk_index"],
                "source": c["source"],
                "doc_type": c.get("doc_type", ""),
                "title": c.get("title", ""),
                "heading": c.get("heading", ""),
                "text": c["text"],
                "score": round(float(score), 6),
                "mode": mode,
                "vector_score": round(float(v_scores[i]), 4) if v_scores is not None else None,
                "bm25_score": round(float(bm_scores[i]), 4) if bm_scores is not None else None,
                "vector_rank": v_rank.get(i),
                "bm25_rank": bm_rank.get(i),
                "degraded": bool(degraded_reason),
                "degraded_reason": degraded_reason,
            }
            return item

        results: List[Dict[str, Any]] = []
        if mode == "vector":
            for i in v_order[:k]:
                results.append(make_item(i, float(v_scores[i])))
        elif mode == "bm25":
            for i in bm_order[:k]:
                results.append(make_item(i, float(bm_scores[i])))
        else:
            rrf: Dict[int, float] = {}
            for rank, i in enumerate(v_order, 1):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, i in enumerate(bm_order, 1):
                rrf[i] = rrf.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
            ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            for i, s in ranked:
                results.append(make_item(i, s))

        if min_score is not None:
            results = [r for r in results if r["score"] >= float(min_score)]
        return results

    # ---------------- 便于外部阅读的摘要 ----------------
    def summary(self) -> Dict[str, Any]:
        if not self.meta:
            return {"ready": False}
        st = self.meta.get("stats", {})
        return {
            "ready": self.is_ready(),
            "docs_count": len(self.meta.get("documents", [])),
            "chunks": len(self.chunks),
            "dim": self.dim,
            "embed_model": self.embed_model,
            "built_at": self.meta.get("built_at"),
            "chunk_chars": st.get("chunk_chars"),
            "chunk_size": self.meta.get("chunk_size"),
            "chunk_overlap": self.meta.get("chunk_overlap"),
            "stats": st,
        }


def format_search_hit(hit: Dict[str, Any], text_limit: int = 900) -> Dict[str, Any]:
    """把检索结果整理为适合返回给 LLM 的紧凑 JSON（去掉冗余字段、截断正文）。"""
    out = {
        "chunk_id": hit["chunk_id"],
        "source": hit["source"],
        "title": hit.get("title", ""),
        "heading": hit.get("heading", ""),
        "score": hit["score"],
        "mode": hit["mode"],
        "vector_score": hit.get("vector_score"),
        "bm25_score": hit.get("bm25_score"),
        "text": hit["text"][:text_limit],
    }
    if len(hit["text"]) > text_limit:
        out["text_truncated"] = True
    return out


if __name__ == "__main__":
    # 简单自测：python rag.py "查询语句" [mode]
    import argparse

    ap = argparse.ArgumentParser(description="RAGIndex 检索自测")
    ap.add_argument("query", help="查询语句")
    ap.add_argument("--mode", default=None, choices=["hybrid", "vector", "bm25"])
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--source", default=None, help="按文件名过滤")
    args = ap.parse_args()

    idx = RAGIndex()
    hits = idx.search(args.query, top_k=args.top_k, mode=args.mode, source_filter=args.source)
    for r, h in enumerate(hits, 1):
        print(f"[{r}] {h['chunk_id']}  score={h['score']}  vec={h['vector_score']}  bm25={h['bm25_score']}")
        print("    " + h["text"][:160].replace("\n", " "))
