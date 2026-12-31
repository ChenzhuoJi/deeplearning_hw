# -*- coding: utf-8 -*-
"""多模态大模型（Qwen3-VL via Ollama）调用封装。

职责：
  * 图像预处理与 base64 编码（长边限制、等比缩放、JPEG 压缩，控制视觉 token 数量）
  * 调用 Ollama /api/chat（stream=True）实现流式多模态对话
  * 统一解析"思考过程"（message.thinking 字段或 <think>...</think> 标签，逐块流式兼容）
  * 统计首 token 延迟、总耗时、tokens/s、prompt/eval 数量等性能指标
  * 查询已安装模型及其能力（capabilities: vision / thinking / tools ...）

只用标准库 + requests + Pillow，不依赖 ollama Python SDK，便于看清底层 HTTP 协议。
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

import requests
from PIL import Image

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("VL_MODEL", "qwen3-vl:8b")
DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨、细致的中文多模态 AI 助手。回答关于图片的问题时，"
    "请以图片中实际可见的内容为准，看不清或不确定的地方要明确说明，不要编造。"
)


class OllamaError(RuntimeError):
    """Ollama 服务不可达、模型不存在或请求返回错误时抛出。"""


_THINK_TAG_RE = re.compile(r"</?think>")


def _clean_thinking(text: str) -> str:
    """去掉思考文本里可能夹带的 <think> / </think> 字面标签（部分构建在 think=false 时也会输出思考）。"""
    return _THINK_TAG_RE.sub("", text).strip()


@dataclass
class VLStats:
    """一次生成请求的性能统计（时间单位：秒）。"""

    total_s: float = 0.0                    # 客户端墙钟总耗时
    server_total_s: Optional[float] = None  # 服务端 total_duration
    load_duration_s: Optional[float] = None # 模型加载耗时（首次加载时非 0）
    ttft_s: Optional[float] = None          # 首 token 延迟（任意输出，含思考）
    ttft_content_s: Optional[float] = None  # 首个正文 token 延迟（不含思考）
    prompt_eval_count: int = 0
    prompt_eval_duration_s: Optional[float] = None
    prompt_tokens_per_s: Optional[float] = None
    eval_count: int = 0
    eval_duration_s: Optional[float] = None
    tokens_per_s: Optional[float] = None    # 解码速度 = eval_count / eval_duration
    wall_tokens_per_s: Optional[float] = None  # 墙钟解码速度
    done_reason: str = ""
    thinking_chars: int = 0
    content_chars: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_s": round(self.total_s, 3),
            "server_total_s": round(self.server_total_s, 3) if self.server_total_s is not None else None,
            "load_duration_s": round(self.load_duration_s, 3) if self.load_duration_s is not None else None,
            "ttft_s": round(self.ttft_s, 3) if self.ttft_s is not None else None,
            "ttft_content_s": round(self.ttft_content_s, 3) if self.ttft_content_s is not None else None,
            "prompt_eval_count": self.prompt_eval_count,
            "prompt_eval_duration_s": round(self.prompt_eval_duration_s, 3) if self.prompt_eval_duration_s is not None else None,
            "prompt_tokens_per_s": round(self.prompt_tokens_per_s, 1) if self.prompt_tokens_per_s is not None else None,
            "eval_count": self.eval_count,
            "eval_duration_s": round(self.eval_duration_s, 3) if self.eval_duration_s is not None else None,
            "tokens_per_s": round(self.tokens_per_s, 1) if self.tokens_per_s is not None else None,
            "wall_tokens_per_s": round(self.wall_tokens_per_s, 1) if self.wall_tokens_per_s is not None else None,
            "done_reason": self.done_reason,
            "thinking_chars": self.thinking_chars,
            "content_chars": self.content_chars,
        }


# --------------------------------------------------------------------------- #
# Ollama 基础信息查询
# --------------------------------------------------------------------------- #
def _error_text(resp: requests.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "error" in data:
            return str(data["error"])
    except Exception:
        pass
    return (resp.text or "").strip()[:300]


def check_connection(host: str = DEFAULT_HOST, timeout: float = 4.0) -> Dict[str, Any]:
    """返回 {"ok": bool, "version": str|None, "error": str|None}。"""
    try:
        r = requests.get(f"{host}/api/version", timeout=timeout)
        r.raise_for_status()
        return {"ok": True, "version": r.json().get("version"), "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "version": None, "error": f"{type(exc).__name__}: {exc}"}


def list_models(host: str = DEFAULT_HOST, timeout: float = 8.0) -> List[Dict[str, Any]]:
    """调用 /api/tags 返回已安装模型列表，失败抛 OllamaError。"""
    try:
        r = requests.get(f"{host}/api/tags", timeout=timeout)
        if r.status_code != 200:
            raise OllamaError(f"获取模型列表失败（HTTP {r.status_code}）：{_error_text(r)}")
        return list(r.json().get("models", []))
    except OllamaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise OllamaError(f"无法连接 Ollama 服务（{host}）：{type(exc).__name__}: {exc}") from exc


_CAPS_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def show_model(model: str, host: str = DEFAULT_HOST, timeout: float = 15.0, use_cache: bool = True) -> Dict[str, Any]:
    """调用 /api/show 获取模型详情：capabilities、参数规模、量化方式、上下文长度等。"""
    key = (host, model)
    if use_cache and key in _CAPS_CACHE:
        return _CAPS_CACHE[key]
    try:
        r = requests.post(f"{host}/api/show", json={"model": model}, timeout=timeout)
        if r.status_code != 200:
            raise OllamaError(f"查询模型 {model} 信息失败（HTTP {r.status_code}）：{_error_text(r)}")
        data = r.json()
    except OllamaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise OllamaError(f"无法连接 Ollama 服务（{host}）：{type(exc).__name__}: {exc}") from exc
    _CAPS_CACHE[key] = data
    return data


def list_vision_models(host: str = DEFAULT_HOST) -> Tuple[List[str], Dict[str, List[str]]]:
    """返回 (支持视觉的模型名列表, {模型名: capabilities})。"""
    models = list_models(host)
    vision: List[str] = []
    caps_map: Dict[str, List[str]] = {}
    for m in models:
        name = m.get("name") or m.get("model")
        if not name:
            continue
        try:
            info = show_model(name, host)
            caps = list(info.get("capabilities") or [])
        except OllamaError:
            caps = []
        caps_map[name] = caps
        if "vision" in caps:
            vision.append(name)
    return vision, caps_map


def running_models(host: str = DEFAULT_HOST, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """调用 /api/ps 查看当前已加载进显存/内存的模型。"""
    try:
        r = requests.get(f"{host}/api/ps", timeout=timeout)
        if r.status_code != 200:
            return []
        return list(r.json().get("models", []))
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------- #
# 图像编码
# --------------------------------------------------------------------------- #
def encode_image(
    image: Union[str, os.PathLike, Image.Image, bytes],
    max_side: int = 1280,
    jpeg_quality: int = 88,
) -> Tuple[str, Dict[str, Any]]:
    """把图片转成 base64 字符串（不带 data: 前缀）及元数据。

    - 支持文件路径 / PIL.Image / 原始字节；
    - 长边超过 max_side 时等比缩小（大幅降低视觉 token 与推理耗时）；
    - 统一转成 RGB 后编码为 JPEG（透明背景铺白）。
    """
    if isinstance(image, (str, os.PathLike)):
        img = Image.open(image)
        img.load()
    elif isinstance(image, Image.Image):
        img = image.copy()
    elif isinstance(image, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image))
        img.load()
    else:  # pragma: no cover
        raise TypeError(f"不支持的图像类型：{type(image)!r}")

    orig_w, orig_h = img.size
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    meta = {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "width": img.size[0],
        "height": img.size[1],
        "bytes": len(raw),
        "jpeg_quality": jpeg_quality,
        "max_side": max_side,
    }
    return b64, meta


# --------------------------------------------------------------------------- #
# <think> 标签流式拆分器
# --------------------------------------------------------------------------- #
class ThinkTagSplitter:
    """把流式文本拆成 ('thinking'|'content', text) 片段，兼容标签被切分到多个 chunk。

    用法：for kind, text in splitter.feed(delta): ...；结束时调用 splitter.flush()。
    """

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self.buf: str = ""
        self.in_think: bool = False

    def feed(self, text: str) -> List[Tuple[str, str]]:
        self.buf += text
        out: List[Tuple[str, str]] = []
        while self.buf:
            tag = self.CLOSE if self.in_think else self.OPEN
            idx = self.buf.find(tag)
            if idx != -1:
                if idx > 0:
                    out.append(("thinking" if self.in_think else "content", self.buf[:idx]))
                self.buf = self.buf[idx + len(tag):]
                self.in_think = not self.in_think
                continue
            # 当前缓冲区没有完整标签：保留可能是标签前缀的末尾部分
            keep = 0
            for k in range(min(len(self.buf), len(tag) - 1), 0, -1):
                if tag.startswith(self.buf[-k:]):
                    keep = k
                    break
            if keep:
                emit, self.buf = self.buf[:-keep], self.buf[-keep:]
            else:
                emit, self.buf = self.buf, ""
            if emit:
                out.append(("thinking" if self.in_think else "content", emit))
            break
        return out

    def flush(self) -> List[Tuple[str, str]]:
        if not self.buf:
            return []
        out = [("thinking" if self.in_think else "content", self.buf)]
        self.buf = ""
        return out


# --------------------------------------------------------------------------- #
# 消息构造与流式对话
# --------------------------------------------------------------------------- #
def make_ollama_messages(
    history: Iterable[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    max_side: int = 1280,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把应用层会话历史转换为 Ollama /api/chat 的 messages。

    history 元素格式：
      {"role": "user", "content": "...", "images": [图片路径, ...]}   # images 可选
      {"role": "assistant", "content": "..."}
    返回 (ollama_messages, image_metas)。用户消息里出现的每张图片都会被重新编码并附带 images 字段。
    """
    msgs: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    for item in history:
        role = item.get("role", "user")
        content = item.get("content", "") or ""
        if role == "user":
            images = item.get("images") or []
            msg: Dict[str, Any] = {"role": "user", "content": content}
            if images:
                b64_list: List[str] = []
                for path in images:
                    try:
                        b64, meta = encode_image(path, max_side=max_side)
                    except Exception as exc:  # noqa: BLE001
                        raise OllamaError(f"图片读取/编码失败：{path}（{type(exc).__name__}: {exc}）") from exc
                    b64_list.append(b64)
                    meta = dict(meta)
                    meta["path"] = str(path)
                    metas.append(meta)
                msg["images"] = b64_list
            msgs.append(msg)
        else:
            msgs.append({"role": role, "content": content})
    return msgs, metas


def stream_chat(
    messages: List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    think: Optional[bool] = None,
    options: Optional[Dict[str, Any]] = None,
    host: str = DEFAULT_HOST,
    timeout: Tuple[float, float] = (10.0, 600.0),
) -> Iterator[Dict[str, Any]]:
    """流式调用 /api/chat，逐次 yield 累积快照：

        {"thinking": str, "content": str, "done": bool, "stats": VLStats|None}

    - think=None 时不传 think 参数（使用模型默认，如 DeepSeek-R1 始终思考）；
      think=True/False 时显式开启/关闭思考模式（Qwen3 / Qwen3-VL 支持）。
    - 若模型在正文里输出 <think>...</think> 标签，会自动拆分到 thinking 中。
    """
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if think is not None:
        payload["think"] = bool(think)
    opts = dict(options or {})
    if opts:
        payload["options"] = opts

    stats = VLStats()
    t0 = time.perf_counter()
    first_any_t: Optional[float] = None
    first_content_t: Optional[float] = None

    thinking_parts: List[str] = []
    content_parts: List[str] = []
    splitter = ThinkTagSplitter()

    try:
        resp = requests.post(f"{host}/api/chat", json=payload, stream=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise OllamaError(f"无法连接 Ollama 服务（{host}）：{type(exc).__name__}: {exc}") from exc

    try:
        if resp.status_code != 200:
            err = _error_text(resp)
            resp.close()
            hint = ""
            if "think" in err.lower():
                hint = "（该模型可能不支持思考模式开关，请尝试关闭/自动）"
            raise OllamaError(f"Ollama 返回错误（HTTP {resp.status_code}）：{err}{hint}")
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            try:
                chunk = json.loads(raw_line.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                raise OllamaError(f"Ollama 流式返回错误：{chunk['error']}")

            msg = chunk.get("message") or {}
            t_now = time.perf_counter()
            raw_content = msg.get("content") or ""
            raw_thinking = msg.get("thinking") or ""

            if raw_thinking:
                if first_any_t is None:
                    first_any_t = t_now
                thinking_parts.append(raw_thinking)

            if raw_content:
                # 兼容两种模式：message.thinking 字段（官方思考模式）与正文内 <think> 标签
                for kind, piece in splitter.feed(raw_content):
                    if not piece:
                        continue
                    if kind == "thinking":
                        if first_any_t is None:
                            first_any_t = t_now
                        thinking_parts.append(piece)
                    else:
                        if first_any_t is None:
                            first_any_t = t_now
                        if first_content_t is None:
                            first_content_t = t_now
                        content_parts.append(piece)

            done = bool(chunk.get("done"))
            snapshot: Dict[str, Any] = {
                "thinking": _clean_thinking("".join(thinking_parts)),
                "content": "".join(content_parts),
                "done": done,
                "stats": None,
            }
            if done:
                for kind, piece in splitter.flush():
                    if kind == "thinking":
                        thinking_parts.append(piece)
                    else:
                        if first_content_t is None:
                            first_content_t = t_now
                        content_parts.append(piece)
                t_end = time.perf_counter()
                stats.total_s = t_end - t0
                stats.ttft_s = (first_any_t - t0) if first_any_t is not None else None
                stats.ttft_content_s = (first_content_t - t0) if first_content_t is not None else None
                if chunk.get("total_duration"):
                    stats.server_total_s = chunk["total_duration"] / 1e9
                if chunk.get("load_duration"):
                    stats.load_duration_s = chunk["load_duration"] / 1e9
                stats.prompt_eval_count = int(chunk.get("prompt_eval_count") or 0)
                if chunk.get("prompt_eval_duration"):
                    stats.prompt_eval_duration_s = chunk["prompt_eval_duration"] / 1e9
                    if stats.prompt_eval_duration_s > 0:
                        stats.prompt_tokens_per_s = stats.prompt_eval_count / stats.prompt_eval_duration_s
                stats.eval_count = int(chunk.get("eval_count") or 0)
                if chunk.get("eval_duration"):
                    stats.eval_duration_s = chunk["eval_duration"] / 1e9
                    if stats.eval_duration_s > 0:
                        stats.tokens_per_s = stats.eval_count / stats.eval_duration_s
                stats.done_reason = chunk.get("done_reason") or ""
                if first_content_t is not None and t_end > first_content_t:
                    stats.wall_tokens_per_s = stats.eval_count / (t_end - first_content_t)
                cleaned_thinking = _clean_thinking("".join(thinking_parts))
                stats.thinking_chars = len(cleaned_thinking)
                stats.content_chars = len("".join(content_parts))
                snapshot["thinking"] = cleaned_thinking
                snapshot["content"] = "".join(content_parts)
                snapshot["stats"] = stats
                yield snapshot
                break
            yield snapshot
        # 若服务端没有返回 done 字段就关闭了连接，直接进入 finally 关闭响应
    finally:
        resp.close()


def chat(
    messages: List[Dict[str, Any]],
    model: str = DEFAULT_MODEL,
    think: Optional[bool] = None,
    options: Optional[Dict[str, Any]] = None,
    host: str = DEFAULT_HOST,
) -> Dict[str, Any]:
    """非流式包装：跑完整个 stream_chat，返回最终结果字典。"""
    thinking = ""
    content = ""
    stats = VLStats()
    last: Dict[str, Any] = {}
    for snap in stream_chat(messages, model=model, think=think, options=options, host=host):
        last = snap
        thinking = snap["thinking"]
        content = snap["content"]
        if snap["stats"] is not None:
            stats = snap["stats"]
    if "stats" not in last or last.get("stats") is None:
        # 流异常结束（无 done 块）
        stats.total_s = 0.0
        stats.content_chars = len(content)
        stats.thinking_chars = len(thinking)
    return {"thinking": thinking, "content": content, "stats": stats, "model": model, "raw_last": last.get("stats")}


if __name__ == "__main__":  # 简单自检
    print("host:", DEFAULT_HOST)
    info = check_connection()
    print("connection:", info)
    if info["ok"]:
        vision, caps = list_vision_models()
        print("vision models:", vision)
        print("capabilities:", json.dumps(caps, ensure_ascii=False, indent=2))
