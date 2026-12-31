# -*- coding: utf-8 -*-
"""ingest.py —— 构建本地文档向量 + BM25 混合索引

用法示例：
    python ingest.py                                  # 默认用 bge-m3（不可用时回退 nomic-embed-text）
    python ingest.py --embed-model nomic-embed-text   # 指定向量模型
    python ingest.py --list                           # 仅查看当前索引中的文档
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

# 保证脚本在任意目录运行时都能 import 到同目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_DOCS_DIR, DEFAULT_EMBED_FALLBACK,
    DEFAULT_EMBED_MODEL, DEFAULT_STORAGE_DIR, RAGIndex,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="构建本地文档 RAG 索引（向量 + BM25）")
    ap.add_argument("--embed-model", default=None, help=f"向量模型（默认 {DEFAULT_EMBED_MODEL}，失败回退 {DEFAULT_EMBED_FALLBACK}）")
    ap.add_argument("--fallback-model", default=None, help="回退向量模型")
    ap.add_argument("--docs-dir", default=None, help=f"文档目录（默认 {DEFAULT_DOCS_DIR}）")
    ap.add_argument("--storage-dir", default=None, help=f"索引目录（默认 {DEFAULT_STORAGE_DIR}）")
    ap.add_argument("--chunk-size", type=int, default=None, help=f"块大小（默认 {DEFAULT_CHUNK_SIZE} 字符）")
    ap.add_argument("--chunk-overlap", type=int, default=None, help=f"块重叠（默认 {DEFAULT_CHUNK_OVERLAP} 字符）")
    ap.add_argument("--list", action="store_true", help="只列出当前已索引文档，不重建")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    ap.add_argument("--quiet", action="store_true", help="减少日志输出")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stderr)

    idx = RAGIndex(
        docs_dir=args.docs_dir, storage_dir=args.storage_dir,
        embed_model=args.embed_model, embed_fallback=args.fallback_model,
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        auto_load=args.list,
    )

    if args.list:
        if not idx.is_ready():
            try:
                idx.load()
            except Exception as exc:  # noqa: BLE001
                print(f"索引不可用：{exc}")
                return 1
        docs = idx.list_docs()
        if args.json:
            print(json.dumps({"summary": idx.summary(), "documents": docs}, ensure_ascii=False, indent=2))
        else:
            print(f"索引目录：{idx.storage_dir}")
            s = idx.summary()
            print(f"向量模型：{s['embed_model']} | 维度：{s['dim']} | 文档：{s['docs_count']} | 块：{s['chunks']} | 构建于 {s['built_at']}")
            print(f"{'文件名':<34}{'类型':<10}{'块数':>6}{'字符数':>8}  标题")
            for d in docs:
                print(f"{d['source']:<34}{d['type']:<10}{d['chunks']:>6}{d['chars']:>8}  {d['title'][:30]}")
        return 0

    t0 = time.time()
    try:
        stats = idx.build_index(embed_model=args.embed_model, verbose=not args.quiet)
    except Exception as exc:  # noqa: BLE001
        print(f"❌ 构建索引失败：{exc}")
        return 1

    if args.json:
        out = {"stats": stats, "documents": idx.list_docs(), "summary": idx.summary()}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    print("=" * 72)
    print("✅ 索引构建完成")
    print("=" * 72)
    print(f"文档数      : {stats['docs_count']}")
    print(f"块数        : {stats['chunks_count']}")
    print(f"向量维度    : {stats['dim']}")
    print(f"向量模型    : {stats['embed_model']}（请求 {stats['embed_model_requested']}）")
    print(f"块大小参数  : target={idx.chunk_size} 字符, overlap={idx.chunk_overlap} 字符")
    cc = stats["chunk_chars"]
    print(f"实际块长度  : min={cc['min']} / avg={cc['avg']} / max={cc['max']} 字符")
    print(f"向量化耗时  : {stats['embed_seconds']} s")
    print(f"总耗时      : {stats['total_seconds']} s")
    print(f"向量文件    : {idx.vectors_path}（{stats['vector_file_bytes']} bytes）")
    print(f"索引文件    : {idx.index_json_path}")
    print("-" * 72)
    print(f"{'文件名':<34}{'类型':<10}{'块数':>6}{'字符数':>8}  标题")
    for d in idx.list_docs():
        print(f"{d['source']:<34}{d['type']:<10}{d['chunks']:>6}{d['chars']:>8}  {d['title'][:30]}")
    if stats.get("warnings"):
        print("-" * 72)
        for w in stats["warnings"]:
            print(f"⚠️  {w}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
