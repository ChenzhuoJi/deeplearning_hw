"""深度学习上机作业 2：本地部署大语言模型 + Gradio 聊天窗。

架构：
    Gradio 6 前端（app.py）
        └── OllamaClient（ollama_client.py，requests 调用 Ollama REST /api/chat 流式接口）
                └── 服务器本机 Ollama 服务（127.0.0.1:11434，GPU1 / A100 40GB）
                        └── GGUF 量化模型（qwen3:8b、deepseek-r1:14b ...）

运行（服务器）：
    /data/deeplearning_hw/venv/bin/python app.py
默认监听 127.0.0.1:7860，通过 SSH 隧道在本机浏览器访问 http://127.0.0.1:7860。

说明：Gradio 6 的 Chatbot 只支持 messages 格式（[{"role": ..., "content": ...}]），
theme / css 需传给 Blocks.launch()。
"""

from __future__ import annotations

import html
import os
import time
from typing import Any, Iterator

import gradio as gr

from ollama_client import (
    ChatStats,
    OllamaClient,
    OllamaError,
    OllamaModelNotFoundError,
)

# --------------------------------------------------------------------------- #
# 常量与默认配置
# --------------------------------------------------------------------------- #
APP_TITLE = "本地大语言模型聊天窗 · DeepSeek / Qwen"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_SYSTEM_PROMPT = (
    "你是一个乐于助人的中文 AI 助手。请用清晰、准确、简洁的中文回答用户的问题。"
)
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 2048
DEFAULT_NUM_CTX = 8192  # 上下文窗口长度（tokens），多轮对话时保留完整历史
MAX_TOKENS_MIN, MAX_TOKENS_MAX, MAX_TOKENS_STEP = 128, 8192, 128
THINKING_PLACEHOLDER = "_（本次回答没有产生思考内容：未开启思考模式，或当前模型不输出思考过程。）_"
GENERATING_PLACEHOLDER = "正在生成…"

# 模型下拉框显示名（简洁：名称 + 模型 ID）
MODEL_NOTES: dict[str, str] = {
    "qwen3:8b": "Qwen3-8B · qwen3:8b",
    "deepseek-r1:14b": "DeepSeek-R1-14B · deepseek-r1:14b",
    "qwen3-vl:8b": "Qwen3-VL-8B · qwen3-vl:8b",
}
MODEL_ORDER = ["qwen3:8b", "deepseek-r1:14b", "qwen3-vl:8b"]

# 示例问题（点击后填入输入框）
EXAMPLES: list[tuple[str, str]] = [
    ("Transformer 原理", "请用通俗易懂的三句话解释什么是 Transformer 架构，以及它为什么适合处理文本。"),
    ("鸡兔同笼", "鸡兔同笼问题：笼子里共有 35 个头、94 只脚，问鸡和兔各有多少只？请一步步写出推理过程。"),
    ("Python 快排", "请用 Python 写一个快速排序函数，并解释它的时间复杂度和最坏情况。"),
    ("多轮对话", "你好，我叫小明，我最喜欢的编程语言是 Python。请记住这两个信息，稍后我会考考你。"),
]

EXAMPLES_MD = '<div class="sw-label">示例问题</div>'

# --------------------------------------------------------------------------- #
# 自定义 CSS（使用 Gradio 主题变量，自动适配浅色 / 深色模式）
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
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
.gradio-container, .gradio-container .main, .gradio-container .app, .gradio-container .contain,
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

/* ---------- a2 布局 ---------- */
#a2-sidebar { border-right: 1px solid #111111; padding: 2px 26px 6px 0 !important; gap: 14px !important; }
#a2-status { font-size: 16px; font-weight: 700; line-height: 1.4; color: #111111; }
#a2-status .dot { display: inline-block; width: 10px; height: 10px; background: #E1251B; margin-right: 8px; vertical-align: 1px; }
#a2-status .dot.off { background: #111111; }
#a2-status .addr { font-weight: 400; color: #111111; margin-left: 6px; }
#thinking-md { font-size: 17px !important; line-height: 1.6 !important; max-height: 165px; overflow-y: auto; padding: 4px 0 !important; }
#thinking-md .prose, #thinking-md p { font-size: 17px !important; }
#stats-box .html-container, #stats-box [data-testid="block-info"] { padding: 0 !important; }
#msg-box textarea { min-height: 46px; }
#send-btn { min-width: 96px; }
"""

HEADER_HTML = """
<header class="sw-head">
  <div class="sw-head-num">02</div>
  <div class="sw-head-body">
    <h1>本地大语言模型聊天窗</h1>
    <div class="sw-head-meta">Qwen3-8B　DeepSeek-R1-14B　·　Ollama 本地推理　·　A100 40 GB</div>
  </div>
</header>
"""


# --------------------------------------------------------------------------- #
# 客户端单例与模型列表
# --------------------------------------------------------------------------- #
_CLIENT: OllamaClient | None = None
_CAPS_CACHE: dict[str, list[str]] = {}


def get_client() -> OllamaClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OllamaClient()  # 读取 OLLAMA_HOST，默认 http://127.0.0.1:11434
    return _CLIENT


def _model_label(model: dict[str, Any]) -> str:
    """把 /api/tags 里的模型条目转成带中文备注的下拉框显示文本。"""
    name = model.get("name", "")
    if name in MODEL_NOTES:
        return MODEL_NOTES[name]
    details = model.get("details") or {}
    size = model.get("size") or 0
    param = details.get("parameter_size") or ""
    quant = details.get("quantization_level") or ""
    extra = " ".join(x for x in (param, quant) if x)
    gb = f"{size / 1e9:.1f} GB" if size else ""
    tail = " · ".join(x for x in (extra, gb) if x)
    return f"{name} · {tail}" if tail else name


def _is_chat_model(model: dict[str, Any]) -> bool:
    """过滤掉纯 embedding 模型（如 nomic-embed-text、bge-m3）。"""
    caps = model.get("capabilities")
    if isinstance(caps, list) and caps:
        return any(c in ("completion", "thinking", "vision", "tools") for c in caps)
    name = str(model.get("name", "")).lower()
    return not any(k in name for k in ("embed", "bge-", "bge_"))


def fetch_model_choices(client: OllamaClient | None = None) -> list[tuple[str, str]]:
    """读取 /api/tags，返回 [(显示文本, 模型名), ...]，按偏好排序。"""
    client = client or get_client()
    models = [m for m in client.list_models() if _is_chat_model(m)]
    names = {m["name"] for m in models}
    ordered = [m for n in MODEL_ORDER for m in models if m["name"] == n]
    ordered += [m for m in models if m["name"] not in MODEL_ORDER]
    choices: list[tuple[str, str]] = []
    for m in ordered:
        if m["name"] in names:
            choices.append((_model_label(m), m["name"]))
    return choices


def _supports_thinking(model: str) -> bool:
    """查询（并缓存）模型是否声明支持思考模式。"""
    if model in _CAPS_CACHE:
        return "thinking" in _CAPS_CACHE[model]
    try:
        caps = get_client().model_capabilities(model)
    except OllamaError:
        caps = []
    _CAPS_CACHE[model] = caps
    return "thinking" in caps


def _reset_caps_cache() -> None:
    _CAPS_CACHE.clear()


def status_html() -> str:
    """侧边栏 Ollama 服务状态（一行，大字号）。"""
    client = get_client()
    try:
        ver = client.version()
        return (
            f'<div id="a2-status"><span class="dot"></span>Ollama 已连接'
            f'<span class="addr">v{html.escape(ver)} · {html.escape(client.host)}</span></div>'
        )
    except OllamaError as exc:
        return (
            f'<div id="a2-status"><span class="dot off"></span>Ollama 未连接'
            f'<span class="addr">{html.escape(str(exc))[:120]}</span></div>'
        )


def model_info_md(model: str | None) -> str:
    """根据所选模型给出能力提示。"""
    if not model:
        return "⚠️ 未选择模型。请先确认 Ollama 中已安装对话模型，然后点击「刷新模型列表」。"
    supports = _supports_thinking(model)
    is_r1 = model.startswith("deepseek-r1")
    if is_r1:
        return (
            f"当前模型 **{model}**：推理模型，会先输出较长的思考过程（显示在上方「模型思考过程」面板），"
            "再给出最终答案；思考过程会占用生成长度，建议最大生成长度 ≥ 2048。"
        )
    if supports:
        return (
            f"当前模型 **{model}**：支持思考模式。勾选「思考模式」后会先展示思考过程再回答；"
            "关闭时直接回答，速度更快。"
        )
    return f"当前模型 **{model}**：通用对话模型（不支持单独的思考模式开关）。"


# --------------------------------------------------------------------------- #
# 统计区渲染
# --------------------------------------------------------------------------- #
def _fmt_s(v: float | None) -> str:
    if v is None:
        return "—"
    if v < 1:
        return f"{v * 1000:.0f} ms"
    return f"{v:.2f} s"


def _stat_cell(label: str, value: str, unit: str = "") -> str:
    unit_html = f"<span>{unit}</span>" if unit else ""
    return f'<div class="sw-stat"><div class="sw-stat-k">{label}</div><div class="sw-stat-v">{value}{unit_html}</div></div>'


def render_stats(
    stats: ChatStats | None,
    *,
    model: str = "",
    note: str = "",
    live_s: float | None = None,
    live_chars: int | None = None,
) -> str:
    """瑞士风格统计条：大字号数字 + 发丝分隔线；无小字说明。"""
    if stats is None:
        if live_s is not None:
            cells = _stat_cell("状态", "生成中") + _stat_cell("已用时", f"{live_s:.1f}", "s") + _stat_cell("已生成", f"{live_chars or 0}", "字")
            return f'<div class="sw-stats n3">{cells}</div>'
        return f'<div class="sw-note">{html.escape(note)}</div>' if note else ""
    items = [
        ("总耗时", _fmt_s(stats.wall_time_s).replace(" ", "\u00a0"), ""),
        ("首 token 延迟", _fmt_s(stats.first_token_s).replace(" ", "\u00a0"), ""),
        ("生成速度", f"{stats.tokens_per_second:.1f}", "tokens/s"),
        ("生成 tokens", f"{stats.eval_count}", ""),
        ("prompt tokens", f"{stats.prompt_eval_count}", ""),
        ("模型加载", _fmt_s(stats.load_duration_s).replace(" ", "\u00a0"), ""),
    ]
    cells = "".join(_stat_cell(k, v, u) for k, v, u in items)
    out = f'<div class="sw-stats n6">{cells}</div>'
    if note:
        out += f'<div class="sw-note">{html.escape(note)}</div>'
    return out


# --------------------------------------------------------------------------- #
# 核心对话生成器（纯 Python，可脱离 Gradio 直接测试）
# --------------------------------------------------------------------------- #
def build_messages(
    state_messages: list[dict[str, str]],
    user_message: str,
    system_prompt: str,
) -> list[dict[str, str]]:
    """组装发送给 Ollama 的完整消息列表：system + 历史多轮 + 当前用户消息。"""
    messages: list[dict[str, str]] = []
    sys_text = (system_prompt or "").strip()
    if sys_text:
        messages.append({"role": "system", "content": sys_text})
    for m in state_messages or []:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message})
    return messages


def think_param_for(model: str, think_enabled: bool) -> bool | None:
    """决定 /api/chat 的 think 参数。

    * Qwen3 系列（支持思考）：跟随界面开关（开=True，关=False）。
    * DeepSeek-R1 等推理模型（支持思考）：始终 True，保持其推理能力。
    * 不支持思考的模型：不发送该字段（None）。
    """
    if not _supports_thinking(model):
        return None
    if model.startswith("deepseek-r1"):
        return True
    return bool(think_enabled)


def _normalize_state(state_messages: Any) -> list[dict[str, str]]:
    """把 State 中的多轮历史规范化为 [{"role": "user"|"assistant", "content": str}, ...]。"""
    result: list[dict[str, str]] = []
    for m in state_messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            # 兼容 Gradio 消息格式：content 为 [{"type": "text", "text": "..."}]
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        if role in ("user", "assistant") and isinstance(content, str):
            result.append({"role": role, "content": content})
    return result


def respond(
    message: str,
    state_messages: list[dict[str, str]] | None,
    model: str | None,
    system_prompt: str,
    temperature: float,
    max_new_tokens: int,
    think_enabled: bool,
) -> Iterator[tuple[Any, ...]]:
    """Gradio 发送事件的处理函数（生成器，流式 yield）。

    yield 的元组顺序与 SEND_OUTPUTS 对应：
        (chatbot, thinking_md, stats_html, state_messages, msg_box)

    多轮历史保存在 state_messages 中（不含 system），每轮请求都会把
    system_prompt + 完整历史 + 当前用户消息一起发给 Ollama。
    """
    state: list[dict[str, str]] = _normalize_state(state_messages)
    history: list[dict[str, str]] = [dict(m) for m in state]
    message = (message or "").strip()

    # ---- 空消息：直接返回 ----
    if not message:
        yield history, "", render_stats(None), state, message
        return

    client = get_client()

    # ---- 1) 检查 Ollama 连接与模型是否可用 ----
    err: str | None = None
    try:
        installed = [m["name"] for m in client.list_models()]
        if not model:
            err = "未选择模型，请先在左侧选择模型。"
        elif model not in installed:
            err = (
                f"模型 `{model}` 未安装或尚未下载完成。"
                f"当前已安装的模型：{'、'.join(installed) if installed else '（无）'}。"
                "请在服务器执行 `ollama pull` 后点击「刷新模型列表」。"
            )
    except OllamaError as exc:
        err = str(exc)

    if err:
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": f"⚠️ {err}"},
        ]
        yield history, THINKING_PLACEHOLDER, render_stats(None, note="请求未发送"), state, ""
        return

    assert model is not None
    think_param = think_param_for(model, think_enabled)
    messages = build_messages(state, message, system_prompt)
    options: dict[str, Any] = {
        "temperature": float(temperature),
        "num_predict": int(max_new_tokens),
        "num_ctx": DEFAULT_NUM_CTX,
    }

    # ---- 2) 先把用户消息与占位回答放进聊天区 ----
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": GENERATING_PLACEHOLDER},
    ]
    t0 = time.perf_counter()
    yield history, "", render_stats(None, live_s=0.0, live_chars=0), state, ""

    # ---- 3) 流式接收 ----
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    stats: ChatStats | None = None
    last_emit = 0.0
    try:
        for chunk in client.chat_stream(model, messages, think=think_param, options=options):
            if chunk.thinking:
                thinking_parts.append(chunk.thinking)
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.stats is not None:
                stats = chunk.stats
            if chunk.done:
                break
            now = time.perf_counter()
            if now - last_emit >= 0.08:  # 节流：约 12 次/秒刷新界面
                last_emit = now
                content = "".join(content_parts).strip()
                history = history[:-1] + [
                    {
                        "role": "assistant",
                        "content": content if content else "正在思考…",
                    }
                ]
                thinking_text = "".join(thinking_parts)
                yield (
                    history,
                    thinking_text,
                    render_stats(
                        None,
                        live_s=now - t0,
                        live_chars=len(content) + len(thinking_text),
                    ),
                    state,
                    "",
                )
    except OllamaError as exc:
        partial = "".join(content_parts).strip()
        err_text = f"⚠️ {exc}"
        history = history[:-1] + [
            {
                "role": "assistant",
                "content": f"{partial}\n\n---\n{err_text}" if partial else err_text,
            }
        ]
        yield history, "".join(thinking_parts), render_stats(None, note=f"出错：{exc}"), state, ""
        return
    except Exception as exc:  # 兜底：任何意外异常都转成友好提示，不让应用崩溃
        partial = "".join(content_parts).strip()
        err_text = f"⚠️ 发生未知错误：{type(exc).__name__}: {exc}"
        history = history[:-1] + [
            {
                "role": "assistant",
                "content": f"{partial}\n\n---\n{err_text}" if partial else err_text,
            }
        ]
        yield history, "".join(thinking_parts), render_stats(None, note="发生未知错误"), state, ""
        return

    # ---- 4) 收尾：写入最终内容与统计 ----
    content = "".join(content_parts).strip()
    thinking_text = "".join(thinking_parts).strip()
    note = ""
    if stats is not None and stats.done_reason == "length":
        note = "已达到最大生成长度，回答可能被截断"
        content += "\n\n> ⚠️ 已达到最大生成长度限制，回答可能被截断，可调大「最大生成长度」后重试。"
    if not content:
        content = "（模型没有返回正文内容，可能全部生成长度都用在了思考过程上，请调大「最大生成长度」后重试。）"
        note = note or "未返回正文内容"
    history = history[:-1] + [{"role": "assistant", "content": content}]
    state = state + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": content},
    ]
    thinking_show = thinking_text if thinking_text else (THINKING_PLACEHOLDER if stats is None or stats.thinking_chars == 0 else thinking_text)
    yield history, thinking_show, render_stats(stats, model=model, note=note), state, ""


# --------------------------------------------------------------------------- #
# 其他事件处理
# --------------------------------------------------------------------------- #
def refresh_models(current: str | None = None) -> tuple[Any, str, str]:
    """刷新模型列表与连接状态，返回 (dropdown_update, status_html, model_info_md)。"""
    client = get_client()
    _reset_caps_cache()
    try:
        choices = fetch_model_choices(client)
    except OllamaError:
        choices = []
    values = [v for _, v in choices]
    if current in values:
        value = current
    elif DEFAULT_MODEL in values:
        value = DEFAULT_MODEL
    elif values:
        value = values[0]
    else:
        value = None
    return gr.update(choices=choices, value=value), status_html(), model_info_md(value)


def refresh_models_ui(current: str | None = None) -> tuple[Any, str]:
    """界面用：只返回下拉框更新与状态（不显示冗长的模型说明）。"""
    upd, status, _info = refresh_models(current)
    return upd, status


def clear_all() -> tuple[Any, ...]:
    """清空对话：返回 (chatbot, thinking_md, stats_html, state_messages, msg_box)。"""
    return [], "", render_stats(None), [], ""


# --------------------------------------------------------------------------- #
# 界面搭建
# --------------------------------------------------------------------------- #
def build_demo() -> tuple[gr.Blocks, gr.Theme]:
    # 启动时先尝试读取一次模型列表（Ollama 未连接时返回空列表，页面加载后 demo.load 会再刷新）
    try:
        init_choices = fetch_model_choices()
    except OllamaError:
        init_choices = []
    init_values = [v for _, v in init_choices]
    init_model = DEFAULT_MODEL if DEFAULT_MODEL in init_values else (init_values[0] if init_values else None)

    theme = gr.themes.Base(
        primary_hue="red",
        secondary_hue="red",
        neutral_hue="neutral",
        font=["Helvetica Neue", "Arial", "Noto Sans SC", "Microsoft YaHei", "sans-serif"],
        font_mono=["Consolas", "Cascadia Mono", "monospace"],
    )

    with gr.Blocks(title=APP_TITLE, fill_width=True) as demo:
        gr.HTML(HEADER_HTML)

        with gr.Row(equal_height=False, elem_classes="sw-main"):
            # ------------------------- 左侧：参数 ------------------------- #
            with gr.Column(scale=3, min_width=320, elem_id="a2-sidebar"):
                model_dd = gr.Dropdown(
                    choices=init_choices,
                    value=init_model,
                    label="模型",
                    interactive=True,
                    elem_id="model-dd",
                )
                refresh_btn = gr.Button("刷新模型列表", size="sm", variant="secondary")
                status_box = gr.HTML(status_html(), elem_id="a2-status-box")

                think_cb = gr.Checkbox(value=False, label="思考模式", elem_id="think-cb")
                temperature_sl = gr.Slider(
                    minimum=0.0,
                    maximum=1.5,
                    value=DEFAULT_TEMPERATURE,
                    step=0.05,
                    label="Temperature",
                )
                max_tokens_sl = gr.Slider(
                    minimum=MAX_TOKENS_MIN,
                    maximum=MAX_TOKENS_MAX,
                    value=DEFAULT_MAX_TOKENS,
                    step=MAX_TOKENS_STEP,
                    label="最大生成长度",
                )
                system_prompt_tb = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT,
                    lines=3,
                    max_lines=6,
                    label="系统提示词",
                )
                clear_btn = gr.Button("清空对话", variant="secondary", size="md")

            # ------------------------- 右侧：对话 ------------------------- #
            with gr.Column(scale=7, min_width=460):
                chatbot = gr.Chatbot(
                    value=[],
                    show_label=False,
                    elem_id="chatbot",
                    height=350,
                    layout="bubble",
                    placeholder="在下方输入问题，开始对话。",
                    buttons=[],
                    feedback_options=None,
                )

                with gr.Accordion("思考过程", open=False, elem_id="thinking-acc"):
                    thinking_md = gr.Markdown(
                        value="",
                        elem_id="thinking-md",
                        line_breaks=True,
                        container=False,
                    )

                stats_html = gr.HTML("", elem_id="stats-box")

                with gr.Row(elem_classes="sw-send-row"):
                    msg_box = gr.Textbox(
                        value="",
                        lines=1,
                        max_lines=4,
                        placeholder="输入问题",
                        show_label=False,
                        scale=8,
                        autofocus=True,
                        elem_id="msg-box",
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1, min_width=96, elem_id="send-btn")

                gr.HTML(EXAMPLES_MD)
                with gr.Row(elem_classes="sw-examples"):
                    example_btns = [
                        gr.Button(label, variant="secondary") for label, _ in EXAMPLES
                    ]

        # 隐藏状态：保存多轮对话历史（user/assistant 消息列表，供下一轮请求使用）
        state_messages = gr.State([])

        # ------------------------- 事件绑定 ------------------------- #
        send_inputs = [
            msg_box,
            state_messages,
            model_dd,
            system_prompt_tb,
            temperature_sl,
            max_tokens_sl,
            think_cb,
        ]
        send_outputs = [chatbot, thinking_md, stats_html, state_messages, msg_box]

        send_btn.click(respond, inputs=send_inputs, outputs=send_outputs, api_name="chat")
        msg_box.submit(respond, inputs=send_inputs, outputs=send_outputs, api_visibility="private")

        # 示例按钮：点击后把示例问题填入输入框
        for btn, (_, question) in zip(example_btns, EXAMPLES):
            btn.click(lambda q=question: q, inputs=None, outputs=msg_box, queue=False, api_visibility="private")

        clear_btn.click(clear_all, inputs=None, outputs=send_outputs, queue=False, api_visibility="private")

        refresh_btn.click(
            refresh_models_ui,
            inputs=[model_dd],
            outputs=[model_dd, status_box],
            queue=False,
            api_visibility="private",
        )

        # 页面加载时自动刷新一次模型列表与连接状态
        demo.load(
            refresh_models_ui,
            inputs=[model_dd],
            outputs=[model_dd, status_box],
            api_visibility="private",
        )

    return demo, theme


def main() -> None:
    demo, theme = build_demo()
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        theme=theme,
        css=CUSTOM_CSS,
        show_error=True,
        quiet=False,
        inbrowser=False,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
