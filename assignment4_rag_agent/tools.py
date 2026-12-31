# -*- coding: utf-8 -*-
"""tools.py —— Agent 工具集（Ollama tool calling JSON Schema + 实现）

工具列表：
  - search_documents(query, top_k=4, mode=None, source=None)  混合检索本地文档库
  - list_documents()                                          列出已索引文档
  - read_document(filename, start_chunk=0, max_chars=4000)    读取指定文档原文片段
  - calculator(expression)                                    安全四则/幂/括号/sqrt/百分比计算
  - get_current_time()                                        获取当前时间
"""
from __future__ import annotations

import ast
import json
import math
import operator
from datetime import datetime
from typing import Any, Dict, List, Optional

from rag import RAGIndex, format_search_hit

WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

# ----------------------------------------------------------------------------
# JSON Schema（Ollama /api/chat 的 tools 字段，OpenAI function calling 风格）
# ----------------------------------------------------------------------------
TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "在本地文档库中检索与查询最相关的文档片段（默认使用 向量+BM25 的 RRF 混合检索）。"
                "回答任何与文档、课程、服务器、模型相关的问题前都应先调用本工具。"
                "返回的 hits 中每项包含 chunk_id、source、heading、score、text 等字段；"
                "引用时请使用 chunk_id，格式为 [来源: 文件名#块号]。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索查询语句，建议使用简洁的关键词或完整问题，例如“作业4 占总评比例 截止时间”"},
                    "top_k": {"type": "integer", "description": "返回的片段数量，默认 4，范围 1~10", "default": 4},
                    "mode": {"type": "string", "enum": ["hybrid", "vector", "bm25"], "description": "检索模式，默认 hybrid（混合检索）；一般无需指定"},
                    "source": {"type": "string", "description": "可选，仅在指定文件名内检索，例如“课程作业说明.md”"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出本地文档库中已索引的全部文档，返回每份文档的文件名、类型、标题、块数量和字符数。当用户询问“有哪些文档/文档库包含什么”或需要总览资料时调用。",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "读取指定文档从 start_chunk 开始的原文片段（按块顺序拼接，每块带〔文件名#块号〕标记）。当检索片段不完整、需要核对细节或阅读上下文时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "文档文件名，例如“Transformer原理笔记.md”，可只写文件名或去掉扩展名"},
                    "start_chunk": {"type": "integer", "description": "起始块序号（从 0 开始），默认 0", "default": 0},
                    "max_chars": {"type": "integer", "description": "最多读取的字符数，默认 4000，范围 200~8000", "default": 4000}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "安全计算器，用于所有数值计算（加减乘除、括号、幂运算 ^ 或 **、sqrt、百分比等），不要心算。"
                "expression 为纯数学表达式字符串，例如：(85-76)/0.2、22+6*0.5、sqrt(144)、17% of 240。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，例如 (85-76)/0.2 或 2*(3+4)"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取服务器当前的日期、时间和星期。当问题涉及“今天/现在/本周”等时间信息时调用。",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
]


# ----------------------------------------------------------------------------
# 安全计算器
# ----------------------------------------------------------------------------
class CalcError(ValueError):
    pass


_SAFE_FUNCS: Dict[str, Any] = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "pow": math.pow, "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "floor": math.floor, "ceil": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}

_SAFE_NAMES: Dict[str, float] = {"pi": math.pi, "e": math.e}


def _factorial(n: float) -> int:
    if not float(n).is_integer() or n < 0 or n > 170:
        raise CalcError("factorial 只支持 0~170 的整数")
    return math.factorial(int(n))


_SAFE_FUNCS["factorial"] = _factorial

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _normalize_expression(expr: str) -> str:
    if not isinstance(expr, str):
        raise CalcError("expression 必须是字符串")
    s = expr.strip()
    if not s:
        raise CalcError("expression 不能为空")
    table = {
        "（": "(", "）": ")", "＋": "+", "－": "-", "−": "-", "—": "-", "×": "*", "✕": "*",
        "÷": "/", "／": "/", "＊": "*", "％": "%", "^": "**", "，": ",", "＝": "=",
    }
    for a, b in table.items():
        s = s.replace(a, b)
    s = s.strip().rstrip("=").strip()
    if s.startswith("="):
        s = s[1:].strip()
    # 千分位逗号：1,000 -> 1000
    s = __import__("re").sub(r"(?<=\d),(?=\d)", "", s)
    # 百分比表达：A% of B / A% 的 B / B 的 A% / 其余 A% -> (A/100)
    import re
    num = r"\d+(?:\.\d+)?"
    s = re.sub(rf"({num})\s*%\s*(?:of|的)\s*({num})", r"((\1/100)*(\2))", s, flags=re.I)
    s = re.sub(rf"({num})\s*的\s*({num})\s*%", r"((\2/100)*(\1))", s)
    s = re.sub(rf"({num})\s*%", r"((\1)/100)", s)
    s = s.strip()
    if len(s) > 300:
        raise CalcError("表达式过长（超过 300 字符）")
    return s


class _SafeEvaluator(ast.NodeVisitor):
    MAX_DEPTH = 30
    MAX_NODES = 200

    def __init__(self) -> None:
        self.nodes = 0

    def visit(self, node: ast.AST) -> Any:
        self.nodes += 1
        if self.nodes > self.MAX_NODES:
            raise CalcError("表达式过于复杂")
        return super().visit(node)

    def generic_visit(self, node: ast.AST) -> Any:
        raise CalcError(f"不支持的语法：{type(node).__name__}")

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError("只支持数字常量")
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]
        raise CalcError(f"不支持的变量名：{node.id}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        val = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, ast.UAdd):
            return +val
        raise CalcError("不支持的一元运算")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise CalcError(f"不支持的运算符：{op_type.__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if op_type is ast.Pow:
            if abs(right) > 1000:
                raise CalcError("指数过大（|指数| 需 ≤ 1000）")
            if abs(left) > 10 ** 6 and right > 10:
                raise CalcError("幂运算结果过大")
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise CalcError("除数不能为 0")
        try:
            result = _BIN_OPS[op_type](left, right)
        except OverflowError as exc:
            raise CalcError("数值溢出") from exc
        if isinstance(result, complex):
            raise CalcError("不支持复数结果")
        return result

    def visit_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise CalcError("只允许直接调用白名单函数")
        fname = node.func.id
        if fname not in _SAFE_FUNCS:
            raise CalcError(f"不支持的函数：{fname}")
        if node.keywords:
            raise CalcError("不支持关键字参数")
        args = [self.visit(a) for a in node.args]
        try:
            return _SAFE_FUNCS[fname](*args)
        except CalcError:
            raise
        except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
            raise CalcError(f"函数 {fname} 计算出错：{exc}") from exc


def safe_calculate(expression: str) -> Dict[str, Any]:
    """安全计算数学表达式，返回结构化的结果字典。"""
    try:
        normalized = _normalize_expression(expression)
        tree = ast.parse(normalized, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > _SafeEvaluator.MAX_NODES:
            raise CalcError("表达式过于复杂")
        value = _SafeEvaluator().visit(tree)
        if isinstance(value, complex):
            raise CalcError("不支持复数结果")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CalcError("结果不是数字")
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise CalcError("结果不是有限数字")
        if abs(value) > 1e15:
            raise CalcError("结果过大（绝对值超过 1e15）")
        if isinstance(value, float):
            value = round(value, 10)
            if value.is_integer() and abs(value) < 1e15:
                value = int(value)
        display = str(value)
        return {"ok": True, "expression": expression, "normalized": normalized, "result": value, "display": display}
    except CalcError as exc:
        return {"ok": False, "expression": str(expression), "error": f"计算失败：{exc}"}
    except SyntaxError as exc:
        return {"ok": False, "expression": str(expression), "error": f"表达式语法错误：{exc.msg}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "expression": str(expression), "error": f"计算失败：{exc}"}


# ----------------------------------------------------------------------------
# Agent 工具集
# ----------------------------------------------------------------------------
def _as_int(value: Any, default: int, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    if value is None or value == "":
        out = default
    else:
        try:
            f = float(value)
            out = int(f)
        except Exception:
            out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


class AgentTools:
    """绑定到 RAGIndex 的工具实现；execute() 返回 JSON 字符串供回填给 LLM。"""

    def __init__(self, index: RAGIndex, top_k: int = 4, retrieval_mode: Optional[str] = None,
                 hit_text_limit: int = 900):
        self.index = index
        self.top_k = int(top_k)
        self.retrieval_mode = retrieval_mode
        self.hit_text_limit = int(hit_text_limit)
        self.registry = {
            "search_documents": self.search_documents,
            "list_documents": self.list_documents,
            "read_document": self.read_document,
            "calculator": self.calculator,
            "get_current_time": self.get_current_time,
        }

    def schemas(self) -> List[Dict[str, Any]]:
        return TOOL_SCHEMAS

    def tool_names(self) -> List[str]:
        return list(self.registry.keys())

    # ---------- 工具实现（均返回 dict，execute 时序列化为 JSON 字符串） ----------
    def search_documents(self, query: str, top_k: Any = None, mode: Any = None,
                         source: Any = None, **_ignored: Any) -> Dict[str, Any]:
        if isinstance(query, (list, tuple)):
            query = " ".join(str(x) for x in query)
        query = str(query or "").strip()
        if not query:
            return {"ok": False, "error": "query 不能为空", "hits": []}
        k = _as_int(top_k, self.top_k, 1, 10)
        mode_s = str(mode).strip().lower() if mode else None
        if mode_s not in ("hybrid", "vector", "bm25"):
            mode_s = self.retrieval_mode
        try:
            hits = self.index.search(query, top_k=k, mode=mode_s, source_filter=source or None)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"检索失败：{exc}", "query": query, "hits": []}
        items = [format_search_hit(h, text_limit=self.hit_text_limit) for h in hits]
        result: Dict[str, Any] = {
            "ok": True,
            "query": query,
            "mode": mode_s or self.index.default_mode,
            "top_k": k,
            "count": len(items),
            "hits": items,
        }
        if items:
            result["note"] = "引用时请使用 chunk_id 字段，格式为 [来源: 文件名#块号]；只依据片段内容作答。"
            if any(h.get("degraded") for h in hits):
                result["degraded"] = True
                result["note"] += "（提示：向量查询暂时不可用，本次结果由 BM25 降级兜底。）"
        else:
            result["note"] = "没有检索到相关片段；请如实告知用户文档中未找到相关信息，不要编造。"
        return result

    def list_documents(self, **_ignored: Any) -> Dict[str, Any]:
        try:
            docs = self.index.list_docs()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"读取文档列表失败：{exc}", "documents": []}
        return {"ok": True, "count": len(docs), "documents": docs}

    def read_document(self, filename: str, start_chunk: Any = 0, max_chars: Any = None,
                      **_ignored: Any) -> Dict[str, Any]:
        if not filename:
            return {"ok": False, "error": "filename 不能为空"}
        start = _as_int(start_chunk, 0, 0, None)
        limit = _as_int(max_chars, 4000, 200, 8000)
        try:
            res = self.index.read_doc(str(filename), chunk_start=start, max_chars=limit)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"读取失败：{exc}"}
        return res

    def calculator(self, expression: str, **_ignored: Any) -> Dict[str, Any]:
        if expression is None:
            return {"ok": False, "error": "expression 不能为空"}
        return safe_calculate(str(expression))

    def get_current_time(self, **_ignored: Any) -> Dict[str, Any]:
        now = datetime.now()
        return {
            "ok": True,
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": WEEKDAYS[now.weekday()],
            "timezone": "Asia/Shanghai (server local time)",
        }

    # ---------- 统一执行入口 ----------
    def execute(self, name: str, arguments: Any) -> str:
        """执行工具并返回 JSON 字符串；任何异常都转换为 {"ok": false, "error": ...}。"""
        if isinstance(arguments, str):
            raw = arguments.strip()
            args: Dict[str, Any] = {}
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        args = parsed
                    else:
                        args = {"_raw": parsed}
                except Exception:
                    args = {"_value": raw}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        elif arguments is None:
            args = {}
        else:
            args = {"_value": arguments}

        fn = self.registry.get(name)
        if fn is None:
            return _dumps({"ok": False, "error": f"未知工具：{name}", "available_tools": list(self.registry.keys())})
        # 容错：模型把参数放进了 _value / _raw 或用了非标准键名
        if name == "search_documents" and "query" not in args:
            for key in ("q", "question", "keyword", "keywords", "text", "input", "_value", "_raw"):
                if key in args and args[key]:
                    args["query"] = args[key]
                    break
        if name == "read_document" and "filename" not in args:
            for key in ("file", "file_name", "source", "document", "doc", "name", "_value", "_raw"):
                if key in args and args[key]:
                    args["filename"] = args[key]
                    break
        if name == "read_document" and "start_chunk" not in args:
            for key in ("chunk_start", "start", "chunk"):
                if key in args:
                    args["start_chunk"] = args[key]
                    break
        if name == "calculator" and "expression" not in args:
            for key in ("expr", "formula", "expression_string", "_value", "_raw"):
                if key in args and args[key]:
                    args["expression"] = args[key]
                    break
        # 去掉私有键，避免被工具函数误用（它们都有 **ignored 兜底）
        try:
            result = fn(**args)
        except TypeError as exc:
            result = {"ok": False, "error": f"工具 {name} 参数不合法：{exc}", "received_args": args}
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": f"工具 {name} 执行异常：{exc}"}
        return _dumps(result)


if __name__ == "__main__":
    # 自测计算器
    tests = ["1+2*3", "(85-76)/0.2", "2^10", "sqrt(144)", "17% of 240", "15%", "22+6*0.5", "100/0", "__import__('os').system('echo hi')"]
    for t in tests:
        print(t, "=>", safe_calculate(t))
