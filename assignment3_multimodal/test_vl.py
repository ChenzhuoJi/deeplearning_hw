# -*- coding: utf-8 -*-
"""作业3 多模态大模型实测脚本：真实调用 qwen3-vl:8b 跑完整测试集并保存证据。

用法（服务器）：
    cd /data/deeplearning_hw/projects/assignment3_multimodal
    /data/deeplearning_hw/venv/bin/python test_vl.py

输出：
    results/raw_results.json   全部测试的结构化结果（输出文本、思考内容、耗时、统计）
    results/test_outputs.md    便于附进实验报告的真实测试记录
    results/model_info.json    模型与运行环境信息
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import ollama_vl

BASE = Path(__file__).resolve().parent
SAMPLES = BASE / "samples"
RESULTS = BASE / "results"
HOST = ollama_vl.DEFAULT_HOST
MODEL = os.environ.get("VL_MODEL", "qwen3-vl:8b")

RECEIPT_COFFEE = str(SAMPLES / "receipt_coffee.png")
RECEIPT_FRUIT = str(SAMPLES / "receipt_fruit.png")
CHART = str(SAMPLES / "chart_revenue.png")
SCENE = str(SAMPLES / "scene_wallpaper.jpg")

SYSTEM_PROMPT = ollama_vl.DEFAULT_SYSTEM_PROMPT

# 每个测试：id、标题、图片、问题、think、temperature、max_tokens、followups
TESTS: List[Dict[str, Any]] = [
    {
        "id": "T1_ocr_coffee",
        "title": "OCR 文字提取：校园咖啡店收据",
        "images": [RECEIPT_COFFEE],
        "prompt": "请提取图片中的全部文字（包括标题、表头、字段和数字），按原始结构整理输出；单据或表格请用 Markdown 表格或列表呈现，保持数字与单位准确。",
        "think": False,
        "temperature": 0.1,
        "max_tokens": 3000,
    },
    {
        "id": "T2_ocr_fruit",
        "title": "OCR 文字提取：鲜果时光水果店小票",
        "images": [RECEIPT_FRUIT],
        "prompt": "请提取图片中的全部文字（包括标题、表头、字段和数字），按原始结构整理输出；单据或表格请用 Markdown 表格或列表呈现，保持数字与单位准确。",
        "think": False,
        "temperature": 0.1,
        "max_tokens": 3000,
    },
    {
        "id": "T3_scene_description",
        "title": "图像描述：抽象蓝色 3D 壁纸场景",
        "images": [SCENE],
        "prompt": "请详细描述这张图片：主体是什么、场景/背景如何、有哪些颜色与构图特点，以及整体氛围或风格。",
        "think": False,
        "temperature": 0.3,
        "max_tokens": 1800,
    },
    {
        "id": "T4_chart_understanding",
        "title": "图表解读：星辰科技 2021–2025 年营业收入与同比增长率",
        "images": [CHART],
        "prompt": "请解读这张图表：给出标题、横轴和纵轴的含义、每个年份的营业收入与同比增长率，并总结主要趋势。请直接给出最终答案。",
        "think": False,
        "temperature": 0.1,
        "max_tokens": 2600,
    },
    {
        "id": "T5_multi_image_compare",
        "title": "多图对比：两张小票的异同",
        "images": [RECEIPT_COFFEE, RECEIPT_FRUIT],
        "prompt": "请对比这两张图片的异同：先分别说明每张图片的店铺、单号、日期、合计金额和支付方式，再逐项指出它们的相同点与不同点，并算出两张小票合计共消费多少元。",
        "think": False,
        "temperature": 0.1,
        "max_tokens": 3000,
    },
    {
        "id": "T6_multi_turn",
        "title": "多轮图文追问：识别小票后基于历史图片追问",
        "images": [RECEIPT_COFFEE],
        "prompt": "请识别这张消费收据，列出店铺名称、单号和全部商品明细。",
        "followups": ["（追问 1，不再重新上传图片）这张小票里购买数量最多的商品是哪一种？买了多少杯？", "（追问 2）把所有商品金额相加，验证是否等于小票上的合计 Total 金额。"],
        "think": False,
        "temperature": 0.1,
        "max_tokens": 2000,
    },
    {
        "id": "T7_thinking_mode",
        "title": "思考模式（think=True）：收据关键信息提取",
        "images": [RECEIPT_COFFEE],
        "prompt": "请读出这张小票上的店铺名称、单号、日期与合计金额，并说明你从图片哪些位置得到这些信息。",
        "think": True,
        "temperature": 0.2,
        "max_tokens": 2500,
    },
]


def run_test(t: Dict[str, Any]) -> Dict[str, Any]:
    images: List[str] = t["images"]
    questions: List[str] = [t["prompt"]] + list(t.get("followups") or [])
    history: List[Dict[str, Any]] = [{"role": "user", "content": t["prompt"], "images": images}]
    options = {
        "temperature": t.get("temperature", 0.1),
        "num_predict": t.get("max_tokens", 1024),
        "num_ctx": 8192,
    }
    turns: List[Dict[str, Any]] = []
    for qi, q in enumerate(questions):
        if qi > 0:
            history.append({"role": "user", "content": q, "images": images})
        msgs, metas = ollama_vl.make_ollama_messages(history, system_prompt=SYSTEM_PROMPT)
        wall0 = time.perf_counter()
        res = ollama_vl.chat(msgs, model=MODEL, think=bool(t.get("think", False)), options=options, host=HOST)
        wall = time.perf_counter() - wall0
        history.append({"role": "assistant", "content": res["content"]})
        turns.append(
            {
                "turn": qi + 1,
                "question": q,
                "thinking": res["thinking"],
                "content": res["content"],
                "stats": res["stats"].as_dict(),
                "wall_s": round(wall, 3),
                "image_metas": metas if qi == 0 else [],
            }
        )
    return {
        "id": t["id"],
        "title": t["title"],
        "model": MODEL,
        "think": bool(t.get("think", False)),
        "temperature": options["temperature"],
        "max_tokens": t.get("max_tokens", 1024),
        "images": [Path(p).name for p in images],
        "turns": turns,
    }


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    info: Dict[str, Any] = {
        "time": started,
        "host": HOST,
        "model": MODEL,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    conn = ollama_vl.check_connection(HOST)
    info["ollama_version"] = conn.get("version")
    try:
        info["tags"] = [
            {"name": m.get("name"), "size_gb": round((m.get("size") or 0) / 1e9, 2)}
            for m in ollama_vl.list_models(HOST)
        ]
        detail = ollama_vl.show_model(MODEL, HOST, use_cache=False)
        info["show"] = {
            "capabilities": detail.get("capabilities"),
            "details": detail.get("details"),
            "parameters": detail.get("parameters"),
            "modified_at": detail.get("modified_at"),
        }
    except ollama_vl.OllamaError as exc:
        print("[错误] 无法获取模型信息：", exc)
        return 1
    with open(RESULTS / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print("[model]", json.dumps(info.get("show", {}), ensure_ascii=False)[:500])

    results: List[Dict[str, Any]] = []
    for i, t in enumerate(TESTS, 1):
        print(f"\n[{i}/{len(TESTS)}] {t['id']} - {t['title']} ...", flush=True)
        try:
            r = run_test(t)
        except ollama_vl.OllamaError as exc:
            print("  [FAILED]", exc)
            results.append({"id": t["id"], "title": t["title"], "error": str(exc)})
            continue
        results.append(r)
        last = r["turns"][-1]
        st = last["stats"]
        for tr in r["turns"]:
            print(
                f"  turn{tr['turn']}: wall={tr['wall_s']}s total={tr['stats']['total_s']}s ttft={tr['stats']['ttft_s']}s "
                f"tps={tr['stats']['tokens_per_s']} prompt_tok={tr['stats']['prompt_eval_count']} "
                f"gen_tok={tr['stats']['eval_count']} think_chars={tr['stats']['thinking_chars']} "
                f"content_chars={tr['stats']['content_chars']}"
            )
        print("  content head:", (last.get("content") or "").replace("\n", " ")[:180])

    # 记录 /api/ps（已加载模型与显存占用）
    info["ps"] = [
        {"name": m.get("name"), "size_gb": round((m.get("size") or 0) / 1e9, 2),
         "size_vram_gb": round((m.get("size_vram") or 0) / 1e9, 2), "context_length": m.get("context_length")}
        for m in ollama_vl.running_models(HOST)
    ]
    with open(RESULTS / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    with open(RESULTS / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump({"started": started, "model": MODEL, "results": results, "model_info": info}, f, ensure_ascii=False, indent=2)

    # 生成 Markdown 版测试记录
    md: List[str] = []
    md.append("# 作业3 多模态模型实测记录（自动生成）\n")
    md.append(f"- 实测时间：{started}")
    md.append(f"- 模型：`{MODEL}`，能力：{info.get('show', {}).get('capabilities')}，量化：{info.get('show', {}).get('details', {}).get('quantization_level')}")
    md.append(f"- Ollama：{info.get('ollama_version')}，服务地址：{HOST}")
    md.append(f"- 已加载显存（/api/ps）：{json.dumps(info.get('ps', []), ensure_ascii=False)}\n")
    for r in results:
        md.append(f"\n## {r['id']}：{r['title']}\n")
        if "error" in r:
            md.append(f"**失败**：{r['error']}\n")
            continue
        md.append(f"- 图片：{', '.join(r['images'])} ｜ think={r['think']} ｜ temperature={r['temperature']} ｜ max_tokens={r['max_tokens']}")
        for tr in r["turns"]:
            st = tr["stats"]
            md.append(f"\n### Turn {tr['turn']}\n")
            md.append(f"**问题**：{tr['question']}\n")
            if tr["thinking"]:
                md.append(f"**思考过程**（{st['thinking_chars']} 字）：\n\n```\n{tr['thinking'][:1500]}\n```\n")
            md.append(f"**模型回答**（{st['content_chars']} 字）：\n\n{tr['content']}\n")
            md.append(
                f"**性能**：墙钟 {tr['wall_s']} s ｜ 首 token {st['ttft_s']} s ｜ 首正文 {st['ttft_content_s']} s ｜ "
                f"解码 {st['tokens_per_s']} tok/s ｜ prompt tokens {st['prompt_eval_count']} ｜ 生成 tokens {st['eval_count']} ｜ "
                f"服务端耗时 {st['server_total_s']} s ｜ done_reason={st['done_reason']}\n"
            )
    with open(RESULTS / "test_outputs.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n[done] results/raw_results.json, results/test_outputs.md, results/model_info.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
