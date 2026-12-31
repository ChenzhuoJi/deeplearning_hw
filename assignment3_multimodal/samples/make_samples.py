# -*- coding: utf-8 -*-
"""生成多模态大模型作业的 4 张测试样例图。

在 Windows 本机运行（依赖系统字体 msyh.ttc / msyhbd.ttc 与系统壁纸）：
    python make_samples.py

生成结果（位于本脚本所在目录 samples/）：
    receipt_coffee.png   中文消费收据（中文 + 数字 + 英文混合，测 OCR）
    chart_revenue.png    柱状图 + 折线图（标题、坐标轴、数值标注，测图表理解）
    scene_wallpaper.jpg  系统壁纸场景图（缩放压缩后 < 300KB，测图像描述 / VQA）
    receipt_fruit.png    第二张中文销售小票（测多图对比 / OCR）

也可以单独运行某个函数并传入 --scene-src 指定其他照片文件作为场景图。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
WALLPAPER_CANDIDATES = [
    r"C:\Windows\Web\Wallpaper\Windows\img0.jpg",
    r"C:\Windows\Web\Wallpaper\Windows\img01.jpg",
    r"C:\Windows\Web\Wallpaper\Spotlight\img14.jpg",
]

_font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def F(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """按需加载微软雅黑字体。"""
    key = (size, bold)
    if key not in _font_cache:
        path = FONT_BOLD if bold else FONT_REG
        if not Path(path).exists():
            path = FONT_REG
        _font_cache[key] = ImageFont.truetype(path, size=size)
    return _font_cache[key]


def dashed(d: ImageDraw.ImageDraw, y: int, x0: int, x1: int,
           color: str = "#9A9284", dash: int = 12, gap: int = 7, width: int = 2) -> None:
    x = x0
    while x < x1:
        d.line([(x, y), (min(x + dash, x1), y)], fill=color, width=width)
        x += dash + gap


def draw_receipt(path: Path, *, title: str, subtitle: str, meta: list[str],
                 headers: list[str], rows: list[tuple[str, str, str, str]],
                 total_label: str, total_amount: str,
                 pay_lines: list[str], store_lines: list[str],
                 footer_lines: list[str], accent: str = "#B23A2E") -> Path:
    """绘制一张小票/收据风格的文字图。"""
    W, H = 900, 1100
    bg, ink, sub = "#FFFDF7", "#1F1F1F", "#5A564F"
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([22, 22, W - 22, H - 22], radius=20, outline="#D8D0BF", width=3)
    cx = W // 2

    d.text((cx, 64), title, font=F(50, True), fill=ink, anchor="ma")
    d.text((cx, 136), subtitle, font=F(24), fill=sub, anchor="ma")
    dashed(d, 186, 70, W - 70)

    y = 206
    for line in meta:
        d.text((78, y), line, font=F(25), fill=ink, anchor="la")
        y += 40
    y += 8
    dashed(d, y, 70, W - 70)
    y += 26

    # 表头：商品左对齐；数量 / 单价 / 金额右对齐
    d.text((80, y), headers[0], font=F(23, True), fill=sub, anchor="la")
    d.text((520, y), headers[1], font=F(23, True), fill=sub, anchor="ra")
    d.text((690, y), headers[2], font=F(23, True), fill=sub, anchor="ra")
    d.text((832, y), headers[3], font=F(23, True), fill=sub, anchor="ra")
    y += 42
    d.line([(70, y), (W - 70, y)], fill="#BDB5A6", width=2)
    y += 18

    for name, qty, price, amount in rows:
        d.text((80, y), name, font=F(26), fill=ink, anchor="la")
        d.text((520, y + 2), qty, font=F(25), fill=ink, anchor="ra")
        d.text((690, y + 2), price, font=F(25), fill=ink, anchor="ra")
        d.text((832, y + 2), amount, font=F(25), fill=ink, anchor="ra")
        y += 52
    y += 6
    dashed(d, y, 70, W - 70)
    y += 24

    d.text((80, y + 4), total_label, font=F(34, True), fill=ink, anchor="la")
    d.text((832, y), total_amount, font=F(46, True), fill=accent, anchor="ra")
    y += 78
    for line in pay_lines:
        d.text((78, y), line, font=F(25), fill=ink, anchor="la")
        y += 40
    y += 6
    dashed(d, y, 70, W - 70)
    y += 22
    for line in store_lines:
        d.text((78, y), line, font=F(24), fill=sub, anchor="la")
        y += 38

    fy = max(y + 24, H - 128)
    for i, line in enumerate(footer_lines):
        bold = i == 0
        d.text((cx, fy + i * 36), line, font=F(23 if bold else 21, bold),
               fill=ink if bold else sub, anchor="ma")

    img.save(path)
    return path


def make_receipts() -> list[Path]:
    out = []
    out.append(draw_receipt(
        OUT / "receipt_coffee.png",
        title="校园咖啡店",
        subtitle="消费收据 · RECEIPT",
        meta=[
            "单号：NO.20261221-0387",
            "日期：2026-12-21 14:35",
            "收银员：王小明",
        ],
        headers=["商品", "数量", "单价", "金额"],
        rows=[
            ("美式咖啡（中杯）", "2", "￥18.00", "￥36.00"),
            ("抹茶拿铁", "1", "￥28.00", "￥28.00"),
            ("芝士蛋糕", "1", "￥22.00", "￥22.00"),
        ],
        total_label="合计 Total",
        total_amount="￥86.00",
        pay_lines=["支付方式：微信支付", "交易状态：支付成功"],
        store_lines=[
            "门店：校园咖啡店（中关村店）",
            "地址：北京市海淀区中关村大街1号",
            "电话：010-88886666",
        ],
        footer_lines=["感谢惠顾，欢迎再次光临！", "Thank you for your visit!"],
    ))

    out.append(draw_receipt(
        OUT / "receipt_fruit.png",
        title="鲜果时光",
        subtitle="水果店销售小票 · SALES SLIP",
        meta=[
            "单号：NO.20261221-0152",
            "日期：2026-12-21 16:20",
            "会员卡号：8812 3456 7890",
        ],
        headers=["商品", "数量(kg)", "单价(元/kg)", "金额(元)"],
        rows=[
            ("赣南脐橙", "2.5", "12.80", "32.00"),
            ("红富士苹果", "1.5", "15.00", "22.50"),
            ("香蕉", "1.0", "9.00", "9.00"),
        ],
        total_label="合计 Total",
        total_amount="￥63.50",
        pay_lines=["支付方式：支付宝", "优惠金额：￥0.00"],
        store_lines=[
            "门店：鲜果时光水果店（海淀店）",
            "地址：北京市海淀区中关村南大街5号",
            "电话：010-66668888",
        ],
        footer_lines=["新鲜每一天 · Fresh Every Day!", "请保留小票作为退换货凭证"],
        accent="#1E7B4F",
    ))
    return out


def make_chart() -> Path:
    """用 matplotlib 画柱状图 + 折线图（双 Y 轴）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    fm.fontManager.addfont(FONT_REG)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT_REG).get_name()
    plt.rcParams["axes.unicode_minus"] = False

    years = ["2021", "2022", "2023", "2024", "2025"]
    revenue = [12.0, 15.0, 19.0, 24.0, 31.0]          # 营业收入（亿元）
    growth = [None, 25.0, 26.7, 26.3, 29.2]           # 同比增长率（%）

    fig, ax1 = plt.subplots(figsize=(12, 7.5), dpi=100)
    bars = ax1.bar(years, revenue, width=0.55, color="#4C78A8",
                   label="营业收入（亿元）", zorder=2)
    for b, v in zip(bars, revenue):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=13, fontweight="bold",
                 color="#1F3B5C")
    ax1.set_xlabel("年份", fontsize=14)
    ax1.set_ylabel("营业收入（亿元）", fontsize=14)
    ax1.set_ylim(0, 38)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)

    ax2 = ax1.twinx()
    gx = [i for i, g in enumerate(growth) if g is not None]
    gy = [g for g in growth if g is not None]
    ax2.plot(gx, gy, color="#E45756", marker="o", markersize=7, linewidth=2.8,
             label="同比增长率（%）", zorder=3)
    for x, v in zip(gx, gy):
        ax2.annotate(f"{v:.1f}%", (x, v), textcoords="offset points", xytext=(0, 14),
                     ha="center", fontsize=13, fontweight="bold", color="#A32A2A",
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))
    ax2.set_ylabel("同比增长率（%）", fontsize=14)
    ax2.set_ylim(0, 48)
    ax2.set_yticks([0, 10, 20, 30, 40])

    ax1.set_title("星辰科技 2021–2025 年营业收入与同比增长率",
                  fontsize=19, fontweight="bold", pad=16)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=13, frameon=True)

    fig.tight_layout()
    path = OUT / "chart_revenue.png"
    fig.savefig(path, dpi=100, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return path


def make_scene(scene_src: str | None = None) -> Path:
    """复制系统壁纸并缩放压缩为场景图（长边 1024，JPEG q86）。"""
    if scene_src:
        src = Path(scene_src)
        if not src.exists():
            raise FileNotFoundError(f"指定的场景图不存在: {src}")
    else:
        src = next((Path(p) for p in WALLPAPER_CANDIDATES if Path(p).exists()), None)
        if src is None:
            raise FileNotFoundError(
                "未找到系统壁纸，请用 --scene-src 指定一张照片文件")
    img = Image.open(src).convert("RGB")
    img.thumbnail((1024, 1024), Image.LANCZOS)
    path = OUT / "scene_wallpaper.jpg"
    img.save(path, "JPEG", quality=86, optimize=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 4 张多模态测试样例图")
    ap.add_argument("--scene-src", default=None,
                    help="场景图源文件（默认取 Windows 系统壁纸）")
    args = ap.parse_args()

    if not Path(FONT_REG).exists():
        print(f"[警告] 未找到字体 {FONT_REG}，中文可能显示为方块", file=sys.stderr)

    paths = []
    paths += make_receipts()
    paths.append(make_chart())
    paths.append(make_scene(args.scene_src))

    print(f"输出目录: {OUT}")
    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        print(f"  {p.name:<22} {w}x{h}  {p.stat().st_size/1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
