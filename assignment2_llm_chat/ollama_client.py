"""轻量 Ollama REST 客户端（仅依赖 requests）。

封装了作业 2 需要的 Ollama 接口：
  * GET  /api/tags   已安装模型列表
  * POST /api/show   模型元信息（参数规模、量化方式、能力列表等）
  * GET  /api/ps     当前已加载到显存/内存的模型
  * POST /api/chat   流式对话（NDJSON），解析 thinking / content 与最终统计字段

设计要点：
  * 基地址从环境变量 ``OLLAMA_HOST`` 读取，默认 ``http://127.0.0.1:11434``。
  * 服务不可达、模型不存在、请求异常统一转成带中文提示的异常类型，方便上层展示。
  * 客户端侧用墙钟时间统计总耗时与首 token 延迟（TTFT）；服务端在最后一个
    chunk 里返回 eval_count / eval_duration 等纳秒级统计，用于计算 tokens/s。
  * 某些模型（如 deepseek-r1）可能把思考过程写在 ``<think>...</think>`` 标签里
    而不是 ``message.thinking`` 字段，提供 ``ThinkTagSplitter`` 在流式过程中拆分。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Iterator

import requests

DEFAULT_HOST = "http://127.0.0.1:11434"


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #
class OllamaError(RuntimeError):
    """Ollama 相关错误的基类，message 为可直接展示给用户的中文提示。"""


class OllamaConnectionError(OllamaError):
    """无法连接 Ollama 服务（未启动 / 地址错误 / 超时）。"""


class OllamaModelNotFoundError(OllamaError):
    """请求的模型未安装或不存在。"""


class OllamaResponseError(OllamaError):
    """Ollama 返回了错误信息或非法响应。"""


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def normalize_host(host: str | None) -> str:
    """把 OLLAMA_HOST 规范化为 http://host:port 形式（去掉末尾斜杠）。"""
    host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip()
    if not host:
        host = DEFAULT_HOST
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


def _ns_to_s(ns: int | float | None) -> float:
    return float(ns or 0) / 1e9


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class ChatStats:
    """一次 /api/chat 请求的统计信息（服务端字段 + 客户端墙钟测量）。"""

    # --- 服务端返回（单位：纳秒 / token 数） ---
    total_duration_ns: int = 0
    load_duration_ns: int = 0
    prompt_eval_count: int = 0
    prompt_eval_duration_ns: int = 0
    eval_count: int = 0
    eval_duration_ns: int = 0
    done_reason: str = ""
    # --- 客户端测量（秒） ---
    wall_time_s: float = 0.0          # 从发出请求到收到 done chunk 的墙钟耗时
    first_token_s: float | None = None  # 首 token 延迟 TTFT（首个非空 thinking/content）
    thinking_chars: int = 0
    content_chars: int = 0

    # --- 派生指标 ---
    @property
    def total_duration_s(self) -> float:
        return _ns_to_s(self.total_duration_ns)

    @property
    def load_duration_s(self) -> float:
        return _ns_to_s(self.load_duration_ns)

    @property
    def prompt_eval_duration_s(self) -> float:
        return _ns_to_s(self.prompt_eval_duration_ns)

    @property
    def eval_duration_s(self) -> float:
        return _ns_to_s(self.eval_duration_ns)

    @property
    def tokens_per_second(self) -> float:
        """生成速度（tokens/s）= eval_count / eval_duration。"""
        d = self.eval_duration_s
        return (self.eval_count / d) if d > 0 else 0.0

    @property
    def prompt_tokens_per_second(self) -> float:
        d = self.prompt_eval_duration_s
        return (self.prompt_eval_count / d) if d > 0 else 0.0

    @property
    def completion_tokens(self) -> int:
        return self.eval_count

    @property
    def prompt_tokens(self) -> int:
        return self.prompt_eval_count

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            {
                "total_duration_s": round(self.total_duration_s, 4),
                "load_duration_s": round(self.load_duration_s, 4),
                "prompt_eval_duration_s": round(self.prompt_eval_duration_s, 4),
                "eval_duration_s": round(self.eval_duration_s, 4),
                "tokens_per_second": round(self.tokens_per_second, 2),
                "prompt_tokens_per_second": round(self.prompt_tokens_per_second, 2),
                "wall_time_s": round(self.wall_time_s, 4),
                "first_token_s": (round(self.first_token_s, 4) if self.first_token_s is not None else None),
            }
        )
        return d


@dataclass
class ChatChunk:
    """流式对话的一个增量块。"""

    content: str = ""
    thinking: str = ""
    done: bool = False
    done_reason: str = ""
    stats: ChatStats | None = None
    raw: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# <think> 标签流式拆分器
# --------------------------------------------------------------------------- #
class ThinkTagSplitter:
    """把正文流里的 ``<think>...</think>`` 拆分到 thinking 通道。

    用于模型把思考内容直接写进 content 的情况（例如部分版本的 deepseek-r1）。
    逐块 feed，自动处理标签被切分到两个 chunk 的情况；flush 在流结束时调用。
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._state = "before"  # before | think | after
        self._saw_tag = False
        self._trim_think = True    # 跳过 <think> 后紧跟的空白
        self._trim_content = True  # 跳过 </think> 后紧跟的空白

    @property
    def saw_tag(self) -> bool:
        """本次流中是否真的出现过 <think> 标签。"""
        return self._saw_tag

    @property
    def state(self) -> str:
        """当前状态：before（尚未遇到标签）/ think（在思考区内）/ after（正文区）。"""
        return self._state

    @staticmethod
    def _append_trimmed(out: list[str], text: str, trim_flag: bool) -> bool:
        """把 text 追加到 out；trim_flag 为 True 时先去掉开头空白。返回更新后的 trim_flag。"""
        if trim_flag:
            text = text.lstrip()
            if text:
                trim_flag = False
        if text:
            out.append(text)
        return trim_flag

    def feed(self, text: str) -> tuple[str, str]:
        """输入一段正文增量，返回 (thinking_delta, content_delta)。"""
        if not text:
            return "", ""
        self._buf += text
        thinking: list[str] = []
        content: list[str] = []

        while True:
            if self._state == "before":
                stripped = self._buf.lstrip()
                if stripped.startswith(self._OPEN):
                    # 丢弃标签前的空白
                    self._buf = stripped[len(self._OPEN):]
                    self._state = "think"
                    self._saw_tag = True
                    self._trim_think = True
                    continue
                if stripped and self._OPEN.startswith(stripped):
                    # 目前只收到 "<thi" 这样的前缀，等待更多字符
                    self._buf = stripped
                    break
                if not stripped:
                    # 全是空白，继续等
                    break
                # 不是以 <think> 开头：整段都是正文
                self._state = "after"
                self._trim_content = False  # 没有思考标签，正文原样输出
                content.append(self._buf)
                self._buf = ""
                break
            elif self._state == "think":
                idx = self._buf.find(self._CLOSE)
                if idx >= 0:
                    self._trim_think = self._append_trimmed(thinking, self._buf[:idx], self._trim_think)
                    self._buf = self._buf[idx + len(self._CLOSE):]
                    self._state = "after"
                    self._trim_content = True
                    continue
                # 保留末尾可能是半个 </think> 的部分
                keep = len(self._CLOSE) - 1
                if len(self._buf) > keep:
                    self._trim_think = self._append_trimmed(thinking, self._buf[:-keep], self._trim_think)
                    self._buf = self._buf[-keep:]
                break
            else:  # after
                self._trim_content = self._append_trimmed(content, self._buf, self._trim_content)
                self._buf = ""
                break

        return "".join(thinking), "".join(content)

    def flush(self) -> tuple[str, str]:
        """流结束：把缓冲区剩余内容按当前状态吐出。"""
        rest = self._buf
        self._buf = ""
        if not rest:
            return "", ""
        if self._state == "think":
            out: list[str] = []
            self._trim_think = self._append_trimmed(out, rest, self._trim_think)
            return "".join(out), ""
        out = []
        self._trim_content = self._append_trimmed(out, rest, self._trim_content)
        return "", "".join(out)


# --------------------------------------------------------------------------- #
# 客户端
# --------------------------------------------------------------------------- #
class OllamaClient:
    """Ollama REST API 的轻量封装。"""

    def __init__(
        self,
        host: str | None = None,
        timeout: tuple[float, float] = (5.0, 900.0),
    ) -> None:
        self.host = normalize_host(host)
        self.timeout = timeout  # (连接超时, 读取超时)
        self._session = requests.Session()
        # 本地服务不走系统代理，避免 HTTP_PROXY 干扰 127.0.0.1
        self._session.trust_env = False

    # ------------------------------ 底层请求 ------------------------------ #
    def _url(self, path: str) -> str:
        return f"{self.host}{path}"

    def _handle_http_error(self, resp: requests.Response, model: str | None = None) -> None:
        detail = ""
        try:
            payload = resp.json()
            detail = str(payload.get("error", "")) if isinstance(payload, dict) else str(payload)
        except Exception:
            detail = (resp.text or "").strip()[:300]
        low = detail.lower()
        if resp.status_code == 404 or "not found" in low or "try pulling" in low:
            name = model or ""
            raise OllamaModelNotFoundError(
                f"模型 {name} 不存在或尚未下载完成。请在服务器执行 `ollama pull {name}` 后重试。（Ollama 返回：{detail}）"
            )
        raise OllamaResponseError(f"Ollama 请求失败（HTTP {resp.status_code}）：{detail or resp.reason}")

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float | tuple[float, float] | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        try:
            resp = self._session.request(
                method, self._url(path), json=json_body, timeout=timeout or self.timeout
            )
        except requests.exceptions.ConnectTimeout as exc:
            raise OllamaConnectionError(
                f"连接 Ollama 服务超时（{self.host}）。请确认 Ollama 已启动，且 SSH 隧道已建立。"
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(
                f"无法连接 Ollama 服务（{self.host}）。请确认服务器上的 Ollama 已启动（/data/deeplearning_hw/scripts/start_ollama.sh），"
                f"并且本机到服务器的 SSH 隧道（11434 端口）已建立。"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaConnectionError(f"Ollama 服务响应超时（{self.host}），请稍后重试。") from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaResponseError(f"请求 Ollama 失败：{exc}") from exc

        if resp.status_code >= 400:
            self._handle_http_error(resp, model=model)
        try:
            return resp.json()
        except ValueError as exc:
            raise OllamaResponseError(f"Ollama 返回了无法解析的响应：{resp.text[:200]}") from exc

    # ------------------------------ 元信息接口 ------------------------------ #
    def version(self) -> str:
        """GET /api/version → 版本号字符串。"""
        return str(self._request_json("GET", "/api/version", timeout=(3.0, 10.0)).get("version", "unknown"))

    def list_models(self) -> list[dict[str, Any]]:
        """GET /api/tags → 已安装模型列表（按名称排序）。"""
        data = self._request_json("GET", "/api/tags", timeout=(3.0, 15.0))
        models = data.get("models") or []
        return sorted(models, key=lambda m: m.get("name", ""))

    def show_model(self, model: str) -> dict[str, Any]:
        """POST /api/show → 模型详细信息。"""
        return self._request_json("POST", "/api/show", json_body={"model": model}, timeout=(3.0, 30.0), model=model)

    def running_models(self) -> list[dict[str, Any]]:
        """GET /api/ps → 当前已加载的模型。"""
        data = self._request_json("GET", "/api/ps", timeout=(3.0, 10.0))
        return data.get("models") or []

    def model_capabilities(self, model: str) -> list[str]:
        """返回模型能力列表（如 ["completion", "tools", "thinking"]）。"""
        try:
            info = self.show_model(model)
        except OllamaError:
            return []
        caps = info.get("capabilities")
        if isinstance(caps, list):
            return [str(c) for c in caps]
        return []

    def supports_thinking(self, model: str) -> bool:
        """模型是否声明支持思考模式（Ollama capabilities 含 thinking）。"""
        return "thinking" in self.model_capabilities(model)

    # ------------------------------ 流式对话 ------------------------------ #
    def chat_stream(
        self,
        model: str,
        messages: Iterable[dict[str, str]],
        *,
        think: bool | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        split_think_tags: bool = True,
        timeout: tuple[float, float] | None = None,
    ) -> Iterator[ChatChunk]:
        """POST /api/chat（stream=True），逐行解析 NDJSON，产出 ChatChunk。

        参数：
            model:   模型名，如 "qwen3:8b"
            messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
            think:   思考模式开关；None 表示不发送该字段（用模型默认行为）。
                     qwen3 等支持思考的模型：True 开启思考，False 关闭思考。
            options: Ollama options，如 {"temperature": 0.7, "num_predict": 1024, "num_ctx": 8192}
            keep_alive: 模型驻留时间，如 "30m" 或 0（立即卸载）；None 用服务端默认。
            split_think_tags: 若模型把 <think> 写在 content 里，自动拆分到 thinking 通道。
        产出：
            ChatChunk；最后一个 chunk 的 done=True 且 stats 已填充。
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": True,
        }
        if think is not None:
            payload["think"] = bool(think)
        if options:
            payload["options"] = options
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive

        stats = ChatStats()
        splitter = ThinkTagSplitter() if split_think_tags else None
        t0 = time.perf_counter()

        try:
            resp = self._session.post(
                self._url("/api/chat"),
                json=payload,
                stream=True,
                timeout=timeout or self.timeout,
            )
        except requests.exceptions.ConnectTimeout as exc:
            raise OllamaConnectionError(
                f"连接 Ollama 服务超时（{self.host}）。请确认 Ollama 已启动，且 SSH 隧道已建立。"
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(
                f"无法连接 Ollama 服务（{self.host}）。请确认服务器上的 Ollama 已启动，"
                f"并且本机到服务器的 SSH 隧道（11434 端口）已建立。"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaConnectionError(f"Ollama 服务响应超时（{self.host}），请稍后重试。") from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaResponseError(f"请求 Ollama 失败：{exc}") from exc

        try:
            if resp.status_code >= 400:
                self._handle_http_error(resp, model=model)

            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 忽略无法解析的行
                if not isinstance(data, dict):
                    continue
                if "error" in data:
                    err = str(data["error"])
                    low = err.lower()
                    if "not found" in low or "try pulling" in low:
                        raise OllamaModelNotFoundError(
                            f"模型 {model} 不存在或尚未下载完成。请在服务器执行 `ollama pull {model}` 后重试。（Ollama 返回：{err}）"
                        )
                    raise OllamaResponseError(f"Ollama 推理出错：{err}")

                msg = data.get("message") or {}
                raw_thinking = msg.get("thinking") or ""
                raw_content = msg.get("content") or ""

                # 若服务端没有单独的 thinking 字段，尝试从 content 中拆分 <think>
                if splitter is not None and not raw_thinking:
                    th_delta, ct_delta = splitter.feed(raw_content)
                else:
                    if splitter is not None and splitter.state == "before":
                        # 服务端已用 message.thinking 单独返回思考内容，不再拆分正文
                        splitter = None
                    th_delta, ct_delta = raw_thinking, raw_content

                if th_delta or ct_delta:
                    if stats.first_token_s is None:
                        stats.first_token_s = time.perf_counter() - t0
                    stats.thinking_chars += len(th_delta)
                    stats.content_chars += len(ct_delta)

                if data.get("done"):
                    # 流结束：刷新拆分器残留
                    if splitter is not None:
                        th_rest, ct_rest = splitter.flush()
                        if th_rest or ct_rest:
                            stats.thinking_chars += len(th_rest)
                            stats.content_chars += len(ct_rest)
                            th_delta += th_rest
                            ct_delta += ct_rest
                    stats.total_duration_ns = int(data.get("total_duration") or 0)
                    stats.load_duration_ns = int(data.get("load_duration") or 0)
                    stats.prompt_eval_count = int(data.get("prompt_eval_count") or 0)
                    stats.prompt_eval_duration_ns = int(data.get("prompt_eval_duration") or 0)
                    stats.eval_count = int(data.get("eval_count") or 0)
                    stats.eval_duration_ns = int(data.get("eval_duration") or 0)
                    stats.done_reason = str(data.get("done_reason") or "")
                    stats.wall_time_s = time.perf_counter() - t0
                    yield ChatChunk(
                        content=ct_delta,
                        thinking=th_delta,
                        done=True,
                        done_reason=stats.done_reason,
                        stats=stats,
                        raw=data,
                    )
                    break

                if th_delta or ct_delta:
                    yield ChatChunk(content=ct_delta, thinking=th_delta, raw=data)
            else:
                # 连接在未收到 done 的情况下结束
                stats.wall_time_s = time.perf_counter() - t0
                yield ChatChunk(done=True, stats=stats)
        finally:
            resp.close()

    # ------------------------------ 便捷方法 ------------------------------ #
    def chat(
        self,
        model: str,
        messages: Iterable[dict[str, str]],
        *,
        think: bool | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        split_think_tags: bool = True,
        timeout: tuple[float, float] | None = None,
    ) -> tuple[str, str, ChatStats]:
        """非流式便捷调用：返回 (content, thinking, stats)。"""
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        stats = ChatStats()
        for chunk in self.chat_stream(
            model,
            messages,
            think=think,
            options=options,
            keep_alive=keep_alive,
            split_think_tags=split_think_tags,
            timeout=timeout,
        ):
            if chunk.thinking:
                thinking_parts.append(chunk.thinking)
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.stats is not None:
                stats = chunk.stats
        return "".join(content_parts), "".join(thinking_parts), stats


if __name__ == "__main__":  # 简单自检：python ollama_client.py
    client = OllamaClient()
    print("Ollama host:", client.host)
    try:
        print("version:", client.version())
        for m in client.list_models():
            d = m.get("details") or {}
            print(
                f"- {m['name']:<24} {m['size'] / 1e9:6.2f} GB  "
                f"{d.get('parameter_size', '?')} {d.get('quantization_level', '?')} caps={m.get('capabilities')}"
            )
    except OllamaError as exc:
        print("ERROR:", exc)
