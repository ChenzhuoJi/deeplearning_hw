# -*- coding: utf-8 -*-
"""生成示例 PDF 文档《课程补充通知.pdf》。

在本地 Windows 环境运行（需要 PyMuPDF）：
    python scripts/gen_pdf.py
说明：使用 PyMuPDF 内置的 CJK 字体 "china-s"，不依赖系统字体文件。
"""
from pathlib import Path
import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "课程补充通知.pdf"

TITLE = "《深度学习上机实践》作业4 补充通知与答疑"
SUBTITLE = "课程组 · 2025 年 12 月 22 日 · 适用于 2026 年秋季学期"

BLOCKS = [
    ("h", "一、作业4 文档与报告要求"),
    ("p", "1. 自建文档：不少于 6 份，主题互不重复，每份不少于 1.5KB；其中至少 1 份为 PDF 或 DOCX 格式，用于验证多格式文档加载能力。"),
    ("p", "2. 实验报告：正文 1500～3000 字，须包含不少于 5 个测试问题，并覆盖单跳事实检索、跨文档多跳、需要计算器、列举文档、文档外无关问题拒答五类场景；对比实验至少 2 组，全部数据必须来自真实运行。"),
    ("p", "3. 报告截图：至少 4 张，建议分别为 Gradio 主界面、Agent 执行轨迹面板、引用来源面板、文档管理（上传与重建索引）页面。"),
    ("p", "4. 成绩占比：作业4 仍按《课程作业说明》执行，占总评成绩的 20%，本补充通知不改变总评构成。"),
    ("h", "二、演示预约与检查安排"),
    ("p", "1. 预约方式：2026 年 1 月 5 日 10:00 起在学习通“作业4 演示预约”板块登记，预约截止时间为 2026 年 1 月 9 日 18:00。"),
    ("p", "2. 演示流程：每人 8 分钟，其中项目介绍 1 分钟、现场演示 4 分钟、提问 3 分钟。演示时通过 SSH 隧道访问服务器 127.0.0.1:7862 端口的 Gradio 界面。"),
    ("p", "3. 时间节点：2026 年 1 月 15 日 23:59 为最终提交截止时间；1 月 16 日至 18 日集中评阅；1 月 20 日公布作业4 成绩。"),
    ("h", "三、技术深度评分补充说明"),
    ("p", "作业4 评分标准中“技术深度”一项共 25 分，细分为三部分：混合检索（向量检索 + 关键词检索 + RRF 融合）实现 10 分；Agent 工具调用循环（模型自主决策、工具执行、结果回填）10 分；兜底与容错机制（如模型未检索时的强制检索、工具参数解析容错）5 分。"),
    ("h", "四、常见问题答疑"),
    ("p", "问：可以调用在线大模型 API 吗？答：不可以。推理必须使用本地 Ollama 服务中的模型，允许使用公开开源模型，但需在报告中列出模型名称、版本与量化格式。"),
    ("p", "问：bge-m3 还在下载，能否先用其他向量模型？答：可以。项目实现了向量模型回退机制，bge-m3 未就绪时可临时使用 nomic-embed-text（768 维），但切换模型后需要重建索引，并在报告中说明实际使用的模型。"),
    ("p", "问：报告中可以引用其他同学的结果吗？答：所有测试数据必须来自本人项目的真实运行，禁止编造或抄袭；引用公开资料需注明出处。"),
    ("h", "五、提交材料清单"),
    ("p", "① 源代码（含 README 与启动脚本）；② 中文实验报告 PDF；③ results 目录下的测试证据（测试记录、索引日志、界面日志）；④ 自建示例文档。材料统一放入“学号_姓名/assignment4”目录后打包提交。"),
]


def wrap_text(text, fontsize, max_width):
    """按估算字符宽度换行，兼顾中英文。"""
    lines, cur, w = [], "", 0.0
    for ch in text:
        cw = fontsize * (0.55 if ord(ch) < 128 else 1.0)
        if w + cw > max_width and cur:
            lines.append(cur)
            cur, w = "", 0.0
        cur += ch
        w += cw
    if cur:
        lines.append(cur)
    return lines


def main():
    doc = fitz.open()
    W, H = 595, 842  # A4 点数
    margin = 58
    usable = W - margin * 2
    page = doc.new_page(width=W, height=H)
    y = margin + 10

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=W, height=H)
        y = margin

    def draw(text, size, step, color=(0.12, 0.12, 0.12), gap_before=0):
        nonlocal y
        lines = wrap_text(text, size, usable)
        need = gap_before + len(lines) * step
        if y + need > H - margin - 18:
            new_page()
        y += gap_before
        for line in lines:
            page.insert_text((margin, y), line, fontname="china-s", fontsize=size, color=color)
            y += step

    draw(TITLE, 17, 26, color=(0.10, 0.20, 0.55))
    draw(SUBTITLE, 9.5, 16, color=(0.4, 0.4, 0.4), gap_before=2)
    y += 8
    page.draw_line(fitz.Point(margin, y), fitz.Point(W - margin, y), color=(0.2, 0.35, 0.7), width=1.2)
    y += 8

    for kind, text in BLOCKS:
        if kind == "h":
            draw(text, 12.5, 20, color=(0.10, 0.20, 0.55), gap_before=8)
        else:
            draw(text, 10.5, 17, gap_before=2)

    # 页脚
    n = len(doc)
    for i, p in enumerate(doc, 1):
        p.insert_text((W / 2 - 40, H - 30), f"深度学习上机实践 · 作业4 补充通知  第 {i}/{n} 页",
                      fontname="china-s", fontsize=8.5, color=(0.5, 0.5, 0.5))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT), deflate=True, garbage=3)
    doc.close()
    print(f"written: {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
