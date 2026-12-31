# -*- coding: utf-8 -*-
"""作业3：多模态大模型本地部署交互界面（Qwen3-VL-8B via Ollama + Gradio）。

功能：
  * 图片上传（主图 + 可选第二张图用于多图对比）
  * 快捷任务：图像描述 / OCR 文字提取 / 视觉问答 / 图表解读 / 多图对比
  * 多轮流式图文对话（历史消息中的图片会一并传入模型）
  * 思考过程展示（可开关）、性能统计（首 token 延迟、tokens/s 等）
  * 示例图片一键加载、模型列表自动检测（只列出支持 vision 的模型）

启动：python app.py  （监听 127.0.0.1:7861；本机通过 SSH 隧道访问 http://127.0.0.1:7861）
"""
from __future__ import annotations

import html as html_lib
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import gradio as gr

import ollama_vl
from ollama_vl import DEFAULT_HOST, VLStats

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
HOST = DEFAULT_HOST
DEFAULT_MODEL = os.environ.get("VL_MODEL", "qwen3-vl:8b")
SERVER_NAME = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
SERVER_PORT = int(os.environ.get("GRADIO_SERVER_PORT", "7861"))
DEFAULT_NUM_CTX = int(os.environ.get("VL_NUM_CTX", "8192"))

APP_TITLE = "多模态大模型交互 · Qwen3-VL-8B（本地部署）"
GENERATING_PLACEHOLDER = "正在分析图片…"
DEFAULT_SYSTEM_PROMPT = ollama_vl.DEFAULT_SYSTEM_PROMPT
DEFAULT_PROMPT = "请描述这张图片的内容。"

TASK_PROMPTS: Dict[str, str] = {
    "自由提问": "请描述这张图片的内容。",
    "图像描述": "请详细描述这张图片：主体是什么、场景/背景如何、有哪些颜色与构图特点，以及整体氛围或风格。",
    "OCR 文字提取": "请提取图片中的全部文字（包括标题、表头、字段和数字），按原始结构整理输出；单据或表格请用 Markdown 表格或列表呈现，保持数字与单位准确。",
    "视觉问答": "请观察图片并回答问题：图中有哪些主要对象？画面传达了什么信息或故事？",
    "图表/表格解读": "请解读这张图表：图表标题是什么？横轴和纵轴分别表示什么？每个类别的数据分别是多少？最后总结主要趋势或结论。",
    "多图对比": "请对比这两张图片的异同：先分别说明每张图片的主体和关键信息，再逐项指出它们的相同点与不同点。",
}

SAMPLE_CHOICES: List[Tuple[str, str]] = [
    ("不使用示例图片", ""),
    ("校园咖啡店消费收据", str(SAMPLES_DIR / "receipt_coffee.png")),
    ("鲜果时光水果店小票", str(SAMPLES_DIR / "receipt_fruit.png")),
    ("星辰科技营收与增长率图表", str(SAMPLES_DIR / "chart_revenue.png")),
    ("抽象蓝色 3D 壁纸场景", str(SAMPLES_DIR / "scene_wallpaper.jpg")),
]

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
.gradio-container .sw-examples button { flex: 1 1 0 !important; background: #FFFFFF !important; color: #111111 !important;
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

.gradio-container #chatbot [data-testid="user"] .image-container { justify-content: flex-start !important; }
.gradio-container #chatbot [data-testid="user"] .image-container > button { justify-content: flex-start !important; }
.gradio-container #chatbot [data-testid="user"] .image-container img { max-height: 170px !important; width: auto !important; }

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

/* ---------- a3 布局 ---------- */
.sw-img-row { gap: 10px !important; align-items: flex-start; }
.sw-img-row .column { gap: 6px !important; }
.sw-img-row .sw-label { margin: 0; font-size: 16px; white-space: nowrap; }
#img1, #img2 { border: 1px solid #111111 !important; background: #FFFFFF !important; }
#img1 button.upload-container, #img2 button.upload-container { border: none !important; background: #FFFFFF !important;
    min-height: 0 !important; padding: 8px !important; }
#img1 [data-testid="upload-icon"], #img2 [data-testid="upload-icon"] { display: none !important; }
#img1 [data-testid="upload-text"], #img2 [data-testid="upload-text"] { font-size: 15px !important; font-weight: 700 !important;
    line-height: 1.5 !important; color: #111111 !important; text-align: center !important; white-space: normal !important;
    overflow: visible !important; text-overflow: clip !important; display: flex !important; flex-wrap: wrap !important;
    justify-content: center !important; align-items: center !important; gap: 0 6px !important; }
#img1 [data-testid="upload-text"] .or, #img2 [data-testid="upload-text"] .or { display: none !important; }
#img1 .source-selection, #img2 .source-selection { display: none !important; }
#img1 .image-container, #img2 .image-container { border: none !important; }
#a3-sidebar { border-right: 1px solid #111111; padding: 2px 26px 6px 0 !important; gap: 12px !important; }
#a3-sidebar .gr-accordion { margin-top: 2px; }
#img1, #img2 { border: 1px solid #111111 !important; background: #FFFFFF !important; }
#img1 .image-container, #img2 .image-container { border: none !important; }
#img1 [data-testid="image"], #img2 [data-testid="image"] { border: none !important; }
#img1 .upload-container, #img2 .upload-container { border: none !important; background: #FFFFFF !important; }
#img1 .wrap, #img2 .wrap { padding: 0 !important; }
#a3-adv { margin-top: 2px; }
#a3-adv .column { gap: 12px !important; }
#a3-status { font-size: 16px; font-weight: 700; line-height: 1.4; color: #111111; }
#a3-status .dot { display: inline-block; width: 10px; height: 10px; background: #E1251B; margin-right: 8px; vertical-align: 1px; }
#a3-status .dot.off { background: #111111; }
#a3-status .addr { font-weight: 400; margin-left: 6px; }
#thinking-acc { margin-top: 6px; }
#thinking-md { font-size: 17px !important; line-height: 1.6 !important; max-height: 170px; overflow-y: auto; padding: 4px 0 !important; }
#thinking-md .prose, #thinking-md p { font-size: 17px !important; }
#a3-sidebar textarea { font-size: 17px !important; }
#task-radio label[data-testid$="-radio-label"] { padding: 7px 12px; font-size: 16px; margin: 0 6px 6px 0; }
#task-radio label[data-testid$="-radio-label"] span { font-size: 16px !important; }
#send-btn { min-width: 96px; }
#clear-btn { min-width: 88px; }
"""

HEADER_HTML = """
<header class="sw-head">
  <div class="sw-head-num">03</div>
  <div class="sw-head-body">
    <h1>多模态大模型交互</h1>
    <div class="sw-head-meta">Qwen3-VL-8B　·　OCR　图像描述　图表解读　多图对比　·　Ollama · A100 40 GB</div>
  </div>
</header>
"""


# --------------------------------------------------------------------------- #
# HTML 小工具
# --------------------------------------------------------------------------- #
def _pretty_model(name: str) -> str:
    if name.startswith("qwen3-vl"):
        return "Qwen3-VL（通义千问3 视觉语言模型）"
    if name.startswith("qwen2.5vl"):
        return "Qwen2.5-VL"
    if name.startswith("gemma3"):
        return "Gemma 3（多模态）"
    return name


def _esc(s: Any) -> str:
    return html_lib.escape(str(s))


def render_status(ok: bool, detail: str = "") -> str:
    if ok:
        return f'<div id="a3-status" class="sw-status"><span class="dot"></span>Ollama 已连接<span class="addr">{_esc(HOST)}</span></div>'
    return f'<div id="a3-status" class="sw-status"><span class="dot off"></span>Ollama 未连接<span class="addr">{_esc(_short_text(detail, 80))}</span></div>'


def _short_text(v: Any, n: int = 80) -> str:
    t = str(v if v is not None else "").replace("\n", " ").strip()
    return t if len(t) <= n else t[: n - 1] + "…"


def _cell(label: str, value: str, unit: str = "") -> str:
    u = f"<span>{_esc(unit)}</span>" if unit else ""
    return f'<div class="sw-stat"><div class="sw-stat-k">{_esc(label)}</div><div class="sw-stat-v">{_esc(value)}{u}</div></div>'


def render_stats(
    stats: VLStats | None,
    *,
    live_s: float | None = None,
    live_chars: int = 0,
    note: str = "",
    metas: List[Dict[str, Any]] | None = None,
) -> str:
    """瑞士风格统计条：4 列数据表，大字号数字，无小字说明。"""
    out = ""
    if stats is not None:
        def fmt(v: float | None, unit: str) -> Tuple[str, str]:
            return (f"{v:.2f}", unit) if v is not None else ("—", "")

        cells = [
            ("总耗时", f"{stats.total_s:.2f}", "s"),
            ("首 token 延迟", f"{stats.ttft_s:.2f}" if stats.ttft_s is not None else "—", "s" if stats.ttft_s is not None else ""),
            ("首正文延迟", f"{stats.ttft_content_s:.2f}" if stats.ttft_content_s is not None else "—", "s" if stats.ttft_content_s is not None else ""),
            ("解码速度", f"{stats.tokens_per_s:.1f}" if stats.tokens_per_s is not None else "—", "tok/s" if stats.tokens_per_s is not None else ""),
            ("生成 tokens", f"{stats.eval_count}", ""),
            ("prompt tokens", f"{stats.prompt_eval_count}", ""),
            ("思考字数", f"{stats.thinking_chars}", ""),
            ("正文字数", f"{stats.content_chars}", ""),
        ]
        out = '<div class="sw-stats grid4">' + "".join(_cell(k, v, u) for k, v, u in cells) + "</div>"
        if stats.done_reason and stats.done_reason not in ("stop",):
            out += f'<div class="sw-note">生成结束原因：{_esc(stats.done_reason)}</div>'
    elif live_s is not None:
        cells = _cell("状态", "生成中") + _cell("已用时间", f"{live_s:.1f}", "s") + _cell("已输出字数", f"{live_chars}", "")
        out = f'<div class="sw-stats">{cells}</div>'
    if note:
        out += f'<div class="sw-note">{_esc(note)}</div>'
    return out


# --------------------------------------------------------------------------- #
# 会话状态与渲染
# --------------------------------------------------------------------------- #
def _norm_state(state: Any) -> List[Dict[str, Any]]:
    """规范化会话状态：[{"role": "user"/"assistant", "content": str, "images": [路径]}]。"""
    out: List[Dict[str, Any]] = []
    if not isinstance(state, list):
        return out
    for m in state:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content")
        content = content if isinstance(content, str) else str(content or "")
        images = m.get("images") or []
        images = [str(p) for p in images if p]
        out.append({"role": role, "content": content, "images": images})
    return out


def render_ui(state: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """把内部会话状态渲染为 Gradio Chatbot（messages 格式）所需的历史列表。"""
    ui: List[Dict[str, Any]] = []
    for m in state:
        if m["role"] == "user":
            content: List[Any] = []
            for p in m.get("images") or []:
                content.append({"path": p})
            txt = (m.get("content") or "").strip()
            if txt:
                content.append({"type": "text", "text": txt})
            if not content:
                content = [{"type": "text", "text": "（空消息）"}]
            ui.append({"role": "user", "content": content})
        else:
            ui.append({"role": "assistant", "content": m.get("content") or ""})
    return ui


# --------------------------------------------------------------------------- #
# 事件处理函数
# --------------------------------------------------------------------------- #
def apply_task(task: str) -> str:
    return TASK_PROMPTS.get(task, "")


def pick_sample(sample_path: str):
    """选择示例图片：返回给主图上传框的新值。"""
    if sample_path and Path(sample_path).exists():
        return sample_path
    return None


def refresh_models(current: str | None = None) -> Tuple[Any, str, str]:
    """刷新视觉模型列表与连接状态，返回 (dropdown_update, status_html, model_info_md)。"""
    try:
        conn = ollama_vl.check_connection(HOST)
        if not conn["ok"]:
            raise ollama_vl.OllamaError(conn["error"] or "无法连接")
        vision, caps_map = ollama_vl.list_vision_models(HOST)
        all_models = ollama_vl.list_models(HOST)
    except ollama_vl.OllamaError as exc:
        return (
            gr.update(choices=[(DEFAULT_MODEL, DEFAULT_MODEL)], value=current or DEFAULT_MODEL),
            render_status(False, str(exc)),
            f"**模型说明**：无法获取模型列表（{_esc(exc)}）。",
        )

    if not vision:  # 没有检测到带 vision 能力的模型时，退而列出所有已安装模型，避免下拉框为空
        vision = [m.get("name") for m in all_models if m.get("name")]
    choices = [(n, n) for n in vision]
    values = [v for _, v in choices]
    if current in values:
        value = current
    elif DEFAULT_MODEL in values:
        value = DEFAULT_MODEL
    else:
        value = values[0] if values else None

    info_lines: List[str] = []
    if value:
        try:
            detail = ollama_vl.show_model(value, HOST)
            caps = detail.get("capabilities") or []
            mi = detail.get("model_info") or {}
            params = None
            for k, v in mi.items():
                if k.endswith(".parameter_count"):
                    params = v
                    break
            bits = [f"**当前模型**：`{value}`", f"能力：{', '.join(caps) or '—'}"]
            if params:
                try:
                    bits.append(f"参数量：{float(params) / 1e9:.2f} B")
                except Exception:
                    pass
            qt = detail.get("details", {}).get("quantization_level")
            if qt:
                bits.append(f"量化：{qt}")
            info_lines.append(" ｜ ".join(bits))
        except ollama_vl.OllamaError:
            pass
    if len(vision) == 1:
        info_lines.append("（当前仅检测到 1 个视觉模型；`ollama pull` 安装更多视觉模型后可下拉切换）")
    return (
        gr.update(choices=choices, value=value),
        render_status(True, f"{HOST} · 已安装 {len(all_models)} 个模型，其中视觉模型 {len(vision)} 个"),
        "\n\n".join(info_lines) or "—",
    )


def respond(
    prompt: str,
    img1: str | None,
    img2: str | None,
    model: str | None,
    think_enabled: bool,
    temperature: float,
    max_new_tokens: int,
    system_prompt: str,
    state: Any,
) -> Iterator[Tuple[Any, ...]]:
    """发送事件（生成器，流式 yield）。

    yield 顺序与 SEND_OUTPUTS 对应：
        (chatbot, thinking_md, stats_html, state, prompt_box, img1, img2)
    """
    state = _norm_state(state)
    prompt = (prompt or "").strip()
    images = [p for p in (img1, img2) if p]

    if not prompt:
        yield render_ui(state), "", render_stats(None, note="请输入问题，或从「快捷任务」中选择一个任务"), state, prompt, img1, img2
        return

    has_any_image = bool(images) or any(m.get("images") for m in state if m["role"] == "user")
    if not has_any_image:
        yield render_ui(state), "", render_stats(None, note="请先上传一张图片（或从「示例图片」中选择），也可以直接在下方输入框中拖入图片"), state, prompt, img1, img2
        return

    # 1) 检查模型是否可用
    err: str | None = None
    try:
        installed = [m.get("name") for m in ollama_vl.list_models(HOST)]
        if not model:
            err = "未选择模型，请先在左侧选择视觉模型。"
        elif model not in installed:
            err = (
                f"模型 `{model}` 未安装或尚未下载完成。"
                f"当前已安装模型：{'、'.join(installed) if installed else '（无）'}。"
                "请在服务器执行 `ollama pull` 后点击「刷新模型列表」。"
            )
    except ollama_vl.OllamaError as exc:
        err = str(exc)

    if err:
        state = state + [
            {"role": "user", "content": prompt, "images": images},
            {"role": "assistant", "content": f"⚠️ {err}"},
        ]
        yield render_ui(state), "", render_stats(None, note="请求未发送"), state, "", None, None
        return

    assert model is not None
    sys_prompt = (system_prompt or "").strip() or None
    think_param = bool(think_enabled)
    options: Dict[str, Any] = {
        "temperature": float(temperature),
        "num_predict": int(max_new_tokens),
        "num_ctx": DEFAULT_NUM_CTX,
    }

    # 2) 把用户消息（含本次图片）与占位回答放进会话
    state = state + [
        {"role": "user", "content": prompt, "images": images},
        {"role": "assistant", "content": GENERATING_PLACEHOLDER},
    ]
    t0 = time.perf_counter()
    yield render_ui(state), "", render_stats(None, live_s=0.0, live_chars=0), state, "", None, None

    try:
        msgs, metas = ollama_vl.make_ollama_messages(state[:-1], system_prompt=sys_prompt)
    except Exception as exc:  # noqa: BLE001
        state[-1] = {"role": "assistant", "content": f"⚠️ 处理输入失败：{type(exc).__name__}: {exc}"}
        yield render_ui(state), "", render_stats(None, note=f"出错：{exc}"), state, "", None, None
        return

    # 3) 流式调用
    content_parts: List[str] = []
    thinking_parts: List[str] = []
    stats: VLStats | None = None
    last_emit = 0.0
    try:
        for snap in ollama_vl.stream_chat(msgs, model=model, think=think_param, options=options, host=HOST):
            content_parts = [snap["content"]]
            thinking_parts = [snap["thinking"]]
            if snap["done"] and snap["stats"] is not None:
                stats = snap["stats"]
                break
            now = time.perf_counter()
            if now - last_emit >= 0.1:  # 约 10 次/秒刷新
                last_emit = now
                shown = snap["content"].strip() or ("正在思考…" if snap["thinking"].strip() else GENERATING_PLACEHOLDER)
                state[-1] = {"role": "assistant", "content": shown}
                yield (
                    render_ui(state),
                    snap["thinking"],
                    render_stats(None, live_s=now - t0, live_chars=len(snap["content"]) + len(snap["thinking"])),
                    state,
                    "",
                    None,
                    None,
                )
    except ollama_vl.OllamaError as exc:
        partial = "".join(content_parts).strip()
        msg = f"⚠️ {exc}"
        if partial:
            msg = f"{msg}\n\n---\n**出错前已生成的部分内容：**\n{partial}"
        state[-1] = {"role": "assistant", "content": msg}
        yield render_ui(state), "\n".join(thinking_parts), render_stats(None, note=f"出错：{exc}"), state, "", None, None
        return
    except Exception as exc:  # noqa: BLE001
        partial = "".join(content_parts).strip()
        msg = f"⚠️ 发生未知错误：{type(exc).__name__}: {exc}"
        if partial:
            msg = f"{msg}\n\n---\n**出错前已生成的部分内容：**\n{partial}"
        state[-1] = {"role": "assistant", "content": msg}
        yield render_ui(state), "\n".join(thinking_parts), render_stats(None, note="发生未知错误"), state, "", None, None
        return

    # 4) 收尾
    final_text = "".join(content_parts).strip()
    thinking_text = "\n".join(thinking_parts).strip()
    note = ""
    if not final_text:
        if thinking_text:
            final_text = "（模型只输出了思考过程，没有给出正文；请展开「思考过程」查看，或关闭思考模式/增大最大生成长度后重试）"
            note = "正文为空：可能达到最大生成长度限制，建议增大「最大生成长度」"
        else:
            final_text = "（模型没有返回任何内容，请重试或检查模型服务）"
    if stats is not None and stats.done_reason == "length":
        note = "已达到最大生成长度限制，回答可能被截断，可增大「最大生成长度」后重试。"
    state[-1] = {"role": "assistant", "content": final_text}
    yield render_ui(state), thinking_text, render_stats(stats, note=note, metas=metas), state, "", None, None


def clear_all() -> Tuple[Any, ...]:
    """清空对话与输入，返回与 SEND_OUTPUTS 相同顺序的值。"""
    return [], "", render_stats(None), [], DEFAULT_PROMPT, None, None


def refresh_models_ui(current: str | None = None) -> Tuple[Any, str]:
    """界面用：只返回下拉框更新与连接状态（不显示模型说明小字）。"""
    upd, status, _info = refresh_models(current)
    return upd, status


# --------------------------------------------------------------------------- #
# 界面搭建
# --------------------------------------------------------------------------- #
def build_demo() -> Tuple[gr.Blocks, gr.Theme]:
    try:
        init_choices_raw = ollama_vl.list_vision_models(HOST)
        vision, caps_map = init_choices_raw
        all_models = ollama_vl.list_models(HOST)
        if not vision:
            vision = [m.get("name") for m in all_models if m.get("name")]
        init_choices = [(n, n) for n in vision]
    except ollama_vl.OllamaError:
        init_choices = [(DEFAULT_MODEL, DEFAULT_MODEL)]
    init_values = [v for _, v in init_choices]
    init_model = DEFAULT_MODEL if DEFAULT_MODEL in init_values else (init_values[0] if init_values else DEFAULT_MODEL)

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
            # ------------------------- 左侧：图片与任务 ------------------------- #
            with gr.Column(scale=4, min_width=340, elem_id="a3-sidebar"):
                with gr.Row(elem_classes="sw-img-row"):
                    with gr.Column(scale=1, min_width=0):
                        gr.HTML('<div class="sw-label">图 1 · 主图</div>')
                        img1 = gr.Image(label="图 1", show_label=False, type="filepath", height=128, elem_id="img1")
                    with gr.Column(scale=1, min_width=0):
                        gr.HTML('<div class="sw-label">图 2 · 对比图（可选）</div>')
                        img2 = gr.Image(label="图 2", show_label=False, type="filepath", height=128, elem_id="img2")
                sample_dd = gr.Dropdown(
                    choices=SAMPLE_CHOICES,
                    value="",
                    label="示例图片",
                    elem_id="sample-dd",
                )
                task_radio = gr.Radio(
                    choices=list(TASK_PROMPTS.keys()),
                    value="图像描述",
                    label="任务",
                    elem_id="task-radio",
                )
                prompt_box = gr.Textbox(
                    value=TASK_PROMPTS["图像描述"],
                    lines=2,
                    max_lines=5,
                    label="问题",
                    placeholder="输入问题",
                    elem_id="prompt-box",
                )
                with gr.Row(elem_classes="sw-send-row"):
                    send_btn = gr.Button("发送", variant="primary", scale=2, elem_id="send-btn")
                    clear_btn = gr.Button("清空", variant="secondary", scale=1, elem_id="clear-btn")

                with gr.Accordion("高级设置", open=False, elem_id="a3-adv"):
                    model_dd = gr.Dropdown(choices=init_choices, value=init_model, label="模型", elem_id="model-dd")
                    refresh_btn = gr.Button("刷新模型列表", size="sm", variant="secondary")
                    think_cb = gr.Checkbox(value=False, label="思考模式", elem_id="think-cb")
                    temperature_sl = gr.Slider(0.0, 1.2, value=0.2, step=0.05, label="Temperature")
                    max_tokens_sl = gr.Slider(256, 6144, value=4096, step=128, label="最大生成长度")
                    system_tb = gr.Textbox(value=DEFAULT_SYSTEM_PROMPT, lines=2, max_lines=5, label="系统提示词")

                status_box = gr.HTML(render_status(False, "正在检查…"), elem_id="a3-status-box")

            # ------------------------- 右侧：对话与结果 ------------------------- #
            with gr.Column(scale=7, min_width=480):
                chatbot = gr.Chatbot(
                    value=[],
                    show_label=False,
                    elem_id="chatbot",
                    height=470,
                    layout="bubble",
                    placeholder="加载示例图片或上传图片，选择任务后发送。",
                    buttons=[],
                    feedback_options=None,
                )
                with gr.Accordion("思考过程", open=False, elem_id="thinking-acc"):
                    thinking_md = gr.Markdown(value="", elem_id="thinking-md", line_breaks=True, container=False)
                stats_html = gr.HTML("", elem_id="stats-box")

        state = gr.State([])

        SEND_OUTPUTS = [chatbot, thinking_md, stats_html, state, prompt_box, img1, img2]
        SEND_INPUTS = [prompt_box, img1, img2, model_dd, think_cb, temperature_sl, max_tokens_sl, system_tb, state]

        send_btn.click(respond, inputs=SEND_INPUTS, outputs=SEND_OUTPUTS, api_name="chat")
        prompt_box.submit(respond, inputs=SEND_INPUTS, outputs=SEND_OUTPUTS, api_visibility="private")
        clear_btn.click(clear_all, inputs=None, outputs=SEND_OUTPUTS, queue=False, api_visibility="private")

        task_radio.change(apply_task, inputs=[task_radio], outputs=[prompt_box], queue=False, api_visibility="private")
        sample_dd.change(pick_sample, inputs=[sample_dd], outputs=[img1], queue=False, api_visibility="private")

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
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        server_name=SERVER_NAME,
        server_port=SERVER_PORT,
        theme=theme,
        css=CUSTOM_CSS,
        allowed_paths=[str(SAMPLES_DIR)],
        show_error=True,
        quiet=False,
        inbrowser=False,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
