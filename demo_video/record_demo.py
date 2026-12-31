# -*- coding: utf-8 -*-
"""用 Playwright（系统 Chrome，headless 无弹窗）真实操作三个 Gradio 应用并录屏（webm 1600x900）。

输出：raw/videos/{name}.webm + raw/record_log.json
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
RAW = Path(__file__).resolve().parent / "raw"
VID = RAW / "videos"
VP = {"width": 1600, "height": 900}
LOG = []


def run_clip(browser, name, fn):
    vdir = VID / name
    if vdir.exists():
        shutil.rmtree(vdir, ignore_errors=True)
    vdir.mkdir(parents=True, exist_ok=True)
    ctx = browser.new_context(viewport=VP, locale="zh-CN", record_video_dir=str(vdir), record_video_size=VP)
    page = ctx.new_page()
    t0 = time.time()
    ok, info = False, {}
    try:
        info = fn(page) or {}
        ok = True
    except Exception as e:  # noqa: BLE001
        info = {"error": repr(e)[:300]}
        print(f"[{name}] ERROR: {e!r}")
    dt = time.time() - t0
    video = page.video
    try:
        page.close()
    except Exception:
        pass
    vp = None
    try:
        vp = video.path()
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] video.path error: {e!r}")
    try:
        ctx.close()
    except Exception:
        pass
    dst = VID / (f"{name}.webm" if ok else f"{name}_failed.webm")
    if vp and Path(vp).exists():
        if dst.exists():
            dst.unlink()
        shutil.move(str(vp), str(dst))
    rec = {"name": name, "ok": ok, "wall_s": round(dt, 2), **info}
    LOG.append(rec)
    print(f"[clip] {name}: ok={ok} wall={dt:.1f}s -> {dst.name if dst.exists() else 'NO VIDEO'}")
    return rec


# --------------------------------------------------------------------------- #
# 作业 2：7860 本地 LLM 聊天窗
# --------------------------------------------------------------------------- #
def clip_a2_qwen(page):
    page.goto("http://127.0.0.1:7860/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("#send-btn", timeout=20000)
    page.wait_for_timeout(4500)
    ta = page.locator("#msg-box textarea").first
    ta.click()
    ta.type("用一句话说明什么是 Transformer。", delay=55)
    page.wait_for_timeout(700)
    page.click("#send-btn")
    t0 = time.time()
    done = False
    while time.time() - t0 < 75:
        page.wait_for_timeout(400)
        st = page.locator("#stats-box").inner_text()
        if "总耗时" in st:
            done = True
            break
    gen = time.time() - t0
    page.wait_for_timeout(3800)
    st = page.locator("#stats-box").inner_text().replace("\n", " ")
    chat = page.locator("#chatbot").inner_text().replace("\n", " ")
    return {"done": done, "gen_s": round(gen, 2), "stats": st[:220], "chat_tail": chat[-160:]}


def clip_a2_r1(page):
    page.goto("http://127.0.0.1:7860/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("#send-btn", timeout=20000)
    page.wait_for_timeout(4500)
    # 切换模型到 DeepSeek-R1-14B
    page.locator("#model-dd input").first.click()
    page.wait_for_timeout(700)
    opts = page.get_by_role("option")
    labels = opts.all_inner_texts()
    idx = next((i for i, t in enumerate(labels) if "DeepSeek" in t), None)
    print("  a2 model options:", [l.replace("\n", " ")[:46] for l in labels], "-> pick", idx)
    if idx is None:
        raise RuntimeError("DeepSeek option not found")
    opts.nth(idx).click()
    page.wait_for_timeout(1500)
    ta = page.locator("#msg-box textarea").first
    ta.click()
    ta.type("鸡兔同笼：35 个头，94 只脚，鸡和兔各有多少只？", delay=50)
    page.wait_for_timeout(700)
    page.click("#send-btn")
    t0 = time.time()
    done = False
    while time.time() - t0 < 150:
        page.wait_for_timeout(400)
        st = page.locator("#stats-box").inner_text()
        if "总耗时" in st:
            done = True
            break
    gen = time.time() - t0
    # 展开思考过程面板（瑞士风格重构后标题为「思考过程」）
    try:
        page.locator("#thinking-acc button.label-wrap").first.click()
    except Exception as e:  # noqa: BLE001
        print("  expand thinking err:", e)
    page.wait_for_timeout(4500)
    st = page.locator("#stats-box").inner_text().replace("\n", " ")
    think = page.locator("#thinking-md").inner_text().replace("\n", " ")
    chat = page.locator("#chatbot").inner_text().replace("\n", " ")
    return {"done": done, "gen_s": round(gen, 2), "stats": st[:220], "thinking_head": think[:120], "chat_tail": chat[-200:]}


# --------------------------------------------------------------------------- #
# 作业 3：7861 多模态 Qwen3-VL
# --------------------------------------------------------------------------- #
def _a3_pick_sample(page, text):
    page.locator("#sample-dd input").first.click()
    page.wait_for_timeout(600)
    page.get_by_role("option").filter(has_text=text).first.click()
    page.wait_for_timeout(1800)
    try:
        page.wait_for_selector("#img1 img", timeout=6000)
    except Exception:  # noqa: BLE001
        pass
    page.wait_for_timeout(600)


def _a3_pick_task(page, text):
    page.locator("#task-radio label", has_text=text).first.click()
    page.wait_for_timeout(700)


def _a3_wait_done(page, t0, limit=90):
    while time.time() - t0 < limit:
        page.wait_for_timeout(400)
        st = page.locator("#stats-box").inner_text()
        if "总耗时" in st:
            return True, time.time() - t0, st
    return False, time.time() - t0, page.locator("#stats-box").inner_text()


def clip_a3(page):
    page.goto("http://127.0.0.1:7861/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_selector("#send-btn", timeout=25000)
    page.wait_for_timeout(5500)
    # --- 任务一：OCR 文字提取 ---
    _a3_pick_sample(page, "校园咖啡店")
    _a3_pick_task(page, "OCR 文字提取")
    page.wait_for_timeout(500)
    page.click("#send-btn")
    t0 = time.time()
    ok1, dt1, st1 = _a3_wait_done(page, t0)
    page.wait_for_timeout(3500)
    chat1 = page.locator("#chatbot").inner_text().replace("\n", " ")
    # --- 任务二：图表解读 ---
    page.click("#clear-btn")
    page.wait_for_timeout(1300)
    _a3_pick_sample(page, "星辰科技")
    _a3_pick_task(page, "图表/表格解读")
    page.wait_for_timeout(500)
    page.click("#send-btn")
    t0 = time.time()
    ok2, dt2, st2 = _a3_wait_done(page, t0)
    page.wait_for_timeout(4000)
    # 触发一次重绘（移动鼠标 + 轻微样式变化），确保最终结果帧（数据条 + 完整回答）被录进视频
    page.mouse.move(900, 880)
    page.wait_for_timeout(150)
    page.mouse.move(1100, 840)
    page.evaluate("() => { const e = document.querySelector('#stats-box'); if (e) { e.style.opacity = '0.999'; } }")
    page.wait_for_timeout(200)
    page.evaluate("() => { const e = document.querySelector('#stats-box'); if (e) { e.style.opacity = ''; } }")
    page.wait_for_timeout(700)
    chat2 = page.locator("#chatbot").inner_text().replace("\n", " ")
    s1 = st1.replace("\n", " ")[:200]
    return {"ocr_done": ok1, "ocr_s": round(dt1, 2), "ocr_stats": s1, "ocr_tail": chat1[-200:],
            "chart_done": ok2, "chart_s": round(dt2, 2), "chart_stats": st2.replace("\n", " ")[:200], "chart_tail": chat2[-240:]}


# --------------------------------------------------------------------------- #
# 作业 4：7862 本地文档 RAG 问答 Agent
# --------------------------------------------------------------------------- #
def _a4_ask(page, btn_label, key, limit=75):
    page.get_by_role("button", name=btn_label, exact=True).first.click()
    for _ in range(30):
        page.wait_for_timeout(150)
        try:
            if key in page.locator("textarea").first.input_value():
                break
        except Exception:  # noqa: BLE001
            pass
    page.wait_for_timeout(500)
    page.get_by_role("button", name="发送", exact=True).click()
    t0 = time.time()
    ok = False
    tr, sd = "", ""
    while time.time() - t0 < limit:
        page.wait_for_timeout(400)
        tr = page.locator("#trace-md").inner_text()
        sd = page.locator("#stats-md").inner_text()
        running = ("推理中" in tr) or ("正在" in tr) or ("执行中" in tr)
        if key in tr and ("完成" in tr) and ("最终答案" in tr) and (not running) and ("总耗时" in sd):
            ok = True
            break
    return ok, time.time() - t0, tr.replace("\n", " "), sd.replace("\n", " ")


def clip_a4(page):
    page.goto("http://127.0.0.1:7862/", wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(5200)
    res = {}
    ok1, dt1, tr1, sd1 = _a4_ask(page, "单跳事实", "作业4 占总评")
    page.wait_for_timeout(3200)
    ok2, dt2, tr2, sd2 = _a4_ask(page, "需要计算", "22 机时")
    page.wait_for_timeout(3200)
    # 切到「引用来源」标签页展示引用
    try:
        page.get_by_role("tab", name="引用来源").first.click()
        page.wait_for_timeout(3200)
    except Exception as e:  # noqa: BLE001
        print("  tab err:", e)
    try:
        page.get_by_role("tab", name="执行轨迹").first.click()
    except Exception:
        pass
    ok3, dt3, tr3, sd3 = _a4_ask(page, "无关问题", "自由泳")
    page.wait_for_timeout(3200)
    res.update({
        "q1_done": ok1, "q1_s": round(dt1, 2), "q1_stats": sd1[:200],
        "q2_done": ok2, "q2_s": round(dt2, 2), "q2_stats": sd2[:200],
        "q3_done": ok3, "q3_s": round(dt3, 2), "q3_stats": sd3[:200],
        "q2_trace_head": tr2[:200],
    })
    return res


def main():
    VID.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["a2_qwen", "a2_r1", "a3", "a4"]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        if "a2_qwen" in which:
            run_clip(browser, "a2_qwen", clip_a2_qwen)
        if "a2_r1" in which:
            run_clip(browser, "a2_r1", clip_a2_r1)
        if "a3" in which:
            run_clip(browser, "a3", clip_a3)
        if "a4" in which:
            run_clip(browser, "a4", clip_a4)
        browser.close()
    # 合并到已有 record_log.json（按镜头名覆盖，便于分镜头预热模型后逐段录制）
    logp = RAW / "record_log.json"
    merged = {}
    if logp.exists():
        try:
            for rec in json.loads(logp.read_text(encoding="utf-8")):
                if isinstance(rec, dict) and rec.get("name"):
                    merged[rec["name"]] = rec
        except Exception:  # noqa: BLE001
            merged = {}
    for rec in LOG:
        merged[rec["name"]] = rec
    order = ["a2_qwen", "a2_r1", "a3", "a4"]
    out = [merged[k] for k in order if k in merged] + [v for k, v in merged.items() if k not in order]
    logp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE")


if __name__ == "__main__":
    main()
