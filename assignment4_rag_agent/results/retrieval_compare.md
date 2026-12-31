# 对比实验 A：检索层 vector vs bm25 vs hybrid（真实结果）

- 生成时间：2026-12-21 20:43:15 ｜ 索引：7 文档 / 57 块 / 1024 维 / 向量模型 `bge-m3` ｜ top_k=4
- 查询数：11；评价指标：Top-1 来源命中率、Hit@4（前 4 个片段中是否包含期望来源文档）、MRR（首个期望来源名次的倒数均值）、关键词完整覆盖率（top4 文本是否包含全部期望关键词）

| 检索模式 | Top-1 命中率 | Hit@4 | MRR | 关键词完整覆盖率 | 关键词全命中数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vector | 90.9% | 100.0% | 0.955 | 90.0% | 9/10 |
| bm25 | 81.8% | 100.0% | 0.909 | 90.0% | 9/10 |
| hybrid | 90.9% | 100.0% | 0.955 | 100.0% | 10/10 |

## 逐条查询结果

| # | 查询 | 期望来源 | vector | bm25 | hybrid | 关键词 |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | 作业4 占总评成绩的百分比 | 课程作业说明.md | ⭕ rank=2 | ⭕ rank=2 | ⭕ rank=2 | - |
| 2 | 提交截止时间 迟交 扣分 | 课程作业说明.md | ✅ rank=1 | ⭕ rank=2 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 3 | qwen3:8b 模型文件大小 | 本地模型选型与显存估算.md, Ollama本地部署手册.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:1/1 / bm25:0/1 / hybrid:1/1 |
| 4 | KV Cache 估算 8192 上下文 qwen3:8b | 本地模型选型与显存估算.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 5 | 夜间时段 机时 折算 超额 单价 | 实验室服务器使用规范.docx | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 6 | RRF 融合公式 k 取多少 | RAG与向量检索笔记.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 7 | Ollama 版本号 服务端口 日志路径 | Ollama本地部署手册.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 8 | 实验报告正文 字数 截图 对比实验要求 | 课程补充通知.pdf | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 9 | Transformer base 注意力头数 隐藏维度 d_ff | Transformer原理笔记.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:1/2 / bm25:2/2 / hybrid:2/2 |
| 10 | GPU0 不能占用 GPU1 40GB | 实验室服务器使用规范.docx, Ollama本地部署手册.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |
| 11 | bge-m3 向量维度 与 nomic-embed-text 回退 | Ollama本地部署手册.md, RAG与向量检索笔记.md | ✅ rank=1 | ✅ rank=1 | ✅ rank=1 | vector:2/2 / bm25:2/2 / hybrid:2/2 |

> 说明：rank 为排名最靠前的期望来源文档在 top4 中的名次（rank=1 表示第一名即命中）；“/”未命中表示前 4 个片段均来自非期望文档。
