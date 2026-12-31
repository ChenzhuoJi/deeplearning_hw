# LocalDocsAgent · 本地文档问答 Agent

> 深度学习上机作业4（自选项目：自己做一个项目，Agent 本地）
> 一个**完全本地运行**的文档 RAG 问答 Agent：把本地 PDF / TXT / Markdown / DOCX 文档建成「向量 + BM25」混合索引，由本地 Ollama 模型 `qwen3:8b` **自主决定调用工具**（检索文档、列文档、读原文、计算器），最终给出**带 `[来源: 文件名#块号]` 引用**的中文回答，并提供 Gradio 6 Web 界面、CLI 与完整可复现的实测记录。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Gradio](https://img.shields.io/badge/Gradio-6.34-orange) ![Ollama](https://img.shields.io/badge/Ollama-0.40.25-green) ![License](https://img.shields.io/badge/用途-课程作业-lightgrey)

> **界面风格**：Web 界面（及演示视频）采用统一的**瑞士国际主义（Swiss International Style）**设计——纸色底 `#F1EEE7`、黑字、单一红色 `#E1251B` 强调、直角无圆角、发丝线分隔、大字号编号标题；去掉装饰性徽章/渐变/阴影与说明小字，统计信息以大字数据条呈现。

---

## 一、项目亮点

| 能力 | 实现 |
| --- | --- |
| 多格式文档加载 | `.md` / `.txt` / `.pdf`（pypdf）/ `.docx`（python-docx，含表格） |
| 标题感知切块 | 按 Markdown 标题分节 → 递归切成句子级片段 → 跨节贪心打包；目标 420 字符、重叠 80 字符，保留 `source` / `chunk_id` / `title` / `heading` / `doc_type` 元数据 |
| 本地向量化 | Ollama `/api/embed`，主选 `bge-m3`（1024 维），失败自动回退 `nomic-embed-text`（768 维）；L2 归一化后存 `storage/vectors.npy` + `storage/index.json` |
| 混合检索 | 余弦相似度向量检索 + 纯 Python BM25（中文 bigram + 英文/数字词，无 jieba 依赖）+ **RRF（k=60）融合**；支持 `hybrid` / `vector` / `bm25` 三种模式与按文件名、类型过滤 |
| Agent 工具调用 | Ollama `/api/chat` 原生 tool calling（`think: false`），`qwen3:8b` 自主决定调用 `search_documents` / `list_documents` / `read_document` / `calculator` / `get_current_time`，最多 6 轮循环 |
| 兜底与健壮性 | ① 模型前两轮未检索（或直接作答）→ 程序强制做一次混合检索并把结果注入上下文重新作答；② 回答里出现算式却从未调用 `calculator` → 自动提醒模型先调用计算器再重新作答；③ 工具参数 JSON 容错解析（dict / JSON 字符串 / 花括号片段 / key=value）；④ 达到最大轮数强制收敛；⑤ 回答内 `[来源: …#n]` 引用自动校验是否来自真实检索结果；⑥ 模型返回空内容自动重试 |
| Gradio 6 中文界面 | 多轮对话、**逐步**执行轨迹、引用来源面板、文档管理（上传 + 重建索引 + 文档列表）、设置（模型 / 检索模式 / top_k / RAG 开关）、耗时与 tokens/s 统计、5 个示例问题按钮 |
| 可复现实测 | `cli_agent.py` + `scripts/run_tests.py`（7 个测试问题）+ `scripts/run_compare.py`（检索层三模式对比 + RAG 开/关对比），所有结果落盘在 `results/` 并写入实验报告 |

---

## 二、系统架构

```mermaid
flowchart LR
    subgraph OFFLINE["离线索引（ingest.py）"]
        D["docs/<br/>5×md + 1×docx + 1×pdf"] --> L["加载器<br/>pypdf / python-docx / text"]
        L --> C["标题感知切块<br/>420 字符 / 重叠 80"]
        C --> E["Ollama /api/embed<br/>bge-m3（回退 nomic-embed-text）"]
        E --> V["storage/vectors.npy<br/>L2 归一化 float32"]
        C --> B["BM25 索引<br/>中文 bigram + 英文词"]
        C --> IJ["storage/index.json<br/>chunks + 元数据 + 统计"]
    end

    subgraph ONLINE["在线问答（app.py / cli_agent.py → agent.py）"]
        Q["用户问题"] --> A["RAGAgent 循环<br/>system prompt + 历史"]
        A -->|"tool_calls"| T{"工具执行器<br/>tools.py"}
        T --> S["search_documents<br/>混合检索 RRF"]
        T --> LD["list_documents"]
        T --> RD["read_document"]
        T --> CA["calculator<br/>安全 AST 求值"]
        T --> CT["get_current_time"]
        V --> S
        B --> S
        S -->|"role=tool 观察结果"| A
        T -->|"role=tool 观察结果"| A
        A -->|"不再调用工具"| ANS["最终答案<br/>[来源: 文件名#块号]"]
        A -.->|"未检索 / 直接作答"| FB["兜底：自动混合检索<br/>注入上下文后重新作答"]
        FB --> A
    end
```

**一次问答的完整流程（以计算题为例）**

1. 用户提问 → `RAGAgent` 把系统提示词、最近对话历史和问题发给 `qwen3:8b`（带 5 个工具 Schema，`think: false`）；
2. 模型返回 `search_documents(query="夜间时段 机时 折算 超额 单价")` → 执行 RRF 混合检索 → 命中块作为 `role="tool"` 消息回填；
3. 模型看到规则后可能再次检索（如再查“每周免费机时 24”），或调用 `calculator(expression="22+6*0.5")` → 返回 `25`，再调用 `calculator(expression="(25-24)*4")` → 返回 `4`；
4. 模型不再调用工具，输出带 `[来源: 实验室服务器使用规范.docx#3]` 等引用的最终答案；
5. 程序整理执行轨迹、引用来源（chunk_id、综合分 / 余弦 / BM25、原文片段）、统计（耗时、LLM 调用次数、工具调用次数、命中片段数、tokens、tok/s、引用校验）。

---

## 三、目录结构

```
assignment4_rag_agent/
├── app.py                      # Gradio 6 中文界面（端口 7862）
├── agent.py                    # RAGAgent：tool-calling 循环、兜底、轨迹、引用、统计
├── rag.py                      # 文档加载、切块、OllamaEmbedder、BM25、RRF 混合检索、索引持久化
├── tools.py                    # 工具 JSON Schema + 实现（含安全 AST calculator）
├── cli_agent.py                # 命令行版 Agent（打印轨迹/答案/引用/统计；--json 输出）
├── ingest.py                   # 构建索引 / 查看已索引文档
├── run.sh                      # 服务器启动脚本（tmux 会话 a4，127.0.0.1:7862）
├── README.md
├── 实验报告.md                  # 中文实验报告（可直接提交）
├── docs/                       # 自建示例文档（7 份）
│   ├── 课程作业说明.md
│   ├── Transformer原理笔记.md
│   ├── Ollama本地部署手册.md
│   ├── RAG与向量检索笔记.md
│   ├── 本地模型选型与显存估算.md
│   ├── 实验室服务器使用规范.docx   # python-docx 生成（含表格）
│   └── 课程补充通知.pdf           # PyMuPDF 生成
├── scripts/
│   ├── connect.ps1             # Windows 建立 SSH 隧道（11434/7860/7861/7862）
│   ├── gen_pdf.py              # 生成 课程补充通知.pdf
│   ├── gen_docx.py             # 生成 实验室服务器使用规范.docx
│   ├── run_tests.py            # 调 cli_agent.py 实测 7 个测试问题，生成 test_cases.json/md
│   └── run_compare.py          # 检索模式 & RAG 开/关对比实验
├── storage/                    # 索引产物（ingest.py 生成）
│   ├── index.json              #   块文本、元数据、构建统计
│   └── vectors.npy             #   57 × 1024 float32 归一化向量（数据 233,472 字节 / 文件 233,600 字节）
└── results/                    # 实测证据
    ├── build_index.log
    ├── test_cases.json / test_cases.md
    ├── retrieval_compare.json / retrieval_compare.md
    ├── no_rag_results.json
    ├── compare.md
    ├── cases/                  #   每个测试问题的完整 JSON、stdout、stderr
    ├── no_rag_cases/           #   RAG 关对比的完整 JSON
    └── app.log                 #   Gradio 界面日志尾部
```

---

## 四、部署与启动

### 4.1 服务器环境（已就绪）

| 项目 | 值 |
| --- | --- |
| 服务器 | `ubuntu@10.40.13.232`（Windows 侧已配置 SSH 免密） |
| 项目目录 | `/data/deeplearning_hw/projects/assignment4_rag_agent` |
| Python 环境 | `/data/deeplearning_hw/venv/bin/python`（gradio 6.34.0、requests、pypdf、python-docx、numpy、matplotlib） |
| Ollama | 0.40.25，`http://127.0.0.1:11434`，固定绑定 GPU1（A100 40GB），GPU0 不碰 |
| 对话模型 | `qwen3:8b`（约 5.2GB，Q4_K_M，支持工具调用，请求带 `"think": false`） |
| 向量模型 | `bge-m3`（1024 维，约 1.16GB）；回退 `nomic-embed-text`（768 维，约 0.27GB） |
| Gradio 端口 | `127.0.0.1:7862`，tmux 会话 `a4`，日志 `/data/deeplearning_hw/logs/a4.log` |

> 所有文件、缓存、日志都放在 `/data/...`，不写系统盘 `/`（仅剩约 4GB）。

### 4.2 Windows 侧：建立 SSH 隧道

```powershell
# 方式一：直接命令（推荐用 Git Bash / PowerShell 均可）
ssh -N -L 11434:127.0.0.1:11434 -L 7862:127.0.0.1:7862 ubuntu@10.40.13.232

# 方式二：项目自带脚本（同时映射 7860/7861/7862/11434）
powershell -ExecutionPolicy Bypass -File scripts\connect.ps1
```

隧道建立后：

- 浏览器打开 `http://127.0.0.1:7862/` 使用 Web 界面；
- `curl.exe http://127.0.0.1:11434/api/tags` 查看模型；
- 本项目的 Ollama 地址默认为 `http://127.0.0.1:11434`。

> 若隧道由其他程序（如 orchestrator 的 `ssh -N`）已在后台维持，则无需重复建立；验证：`curl.exe -s -o NUL -w "%{http_code}" http://127.0.0.1:7862/` 返回 `200`。

### 4.3 同步代码、构建索引、启动服务

```bash
# 本地（PowerShell）同步到服务器
scp -o BatchMode=yes -r D:\Desktop\Research\deeplearning_hw\assignment4_rag_agent\* ubuntu@10.40.13.232:/data/deeplearning_hw/projects/assignment4_rag_agent/

# 服务器上：构建索引（bge-m3 不可用时自动回退 nomic-embed-text）
cd /data/deeplearning_hw/projects/assignment4_rag_agent
/data/deeplearning_hw/venv/bin/python ingest.py | tee results/build_index.log

# 启动 Gradio（脚本会重启 tmux 会话 a4 并等待 HTTP 200）
bash run.sh                 # 或 bash run.sh --rebuild-index

# 查看日志与状态
tail -f /data/deeplearning_hw/logs/a4.log
tmux ls
```

`run.sh` 等价于：

```bash
tmux new-session -d -s a4 'cd /data/deeplearning_hw/projects/assignment4_rag_agent && /data/deeplearning_hw/venv/bin/python app.py --host 127.0.0.1 --port 7862 > /data/deeplearning_hw/logs/a4.log 2>&1'
```

启动后本机验证（Windows）：

```powershell
curl.exe -s -o NUL -w "%{http_code}" http://127.0.0.1:7862/   # 期望 200
```

---

## 五、Web 界面（Gradio 6）

| 区域 | 功能 |
| --- | --- |
| 左侧对话区 | 多轮 `gr.Chatbot`（messages 格式，用户黑底白字 / 回答白底黑字）；输入框 + 发送 / 清空按钮；5 个示例按钮（单跳事实、跨文档多跳、需要计算、列举文档、无关问题）点击填入输入框 |
| 右侧「执行轨迹」 | 顶部大字数据条（总耗时、工具调用次数、命中片段数、LLM 调用次数、回答内引用数）；下方按 01、02… 编号逐步显示 决策 → 工具调用(参数) → 观察(摘要) → 兜底检索 → 最终答案（运行中每完成一步刷新一次；右侧为空闲/推理中/完成状态行） |
| 右侧「引用来源」 | 每个命中块显示：序号 + `chunk_id`、综合分（混合模式为 RRF 分）、余弦相似度、BM25 分、来源方式（search_documents / 兜底检索 / read_document）、小标题、原文片段 |
| 右侧「文档管理」 | 索引表（文档数 / 块数 / 向量维度 / 向量模型 / 构建时间）；已索引文档表（文件 / 块 / 字符 / 标题）；`gr.File` 多选上传（.md/.txt/.pdf/.docx，保存至 `docs/` 后自动重建索引）；「上传并建索引」「重建索引」按钮 |
| 右侧「设置」 | 对话模型（`qwen3:8b` / `deepseek-r1:14b`）、检索模式（`hybrid` / `vector` / `bm25`）、Top K（2~8）、RAG 与工具调用开关（关闭即直接让模型回答，便于 UI 内做对比） |

> 界面为瑞士国际主义风格：纸色底、黑字、单一红色强调、直角无圆角、大字号编号标题；页面不显示说明小字与装饰图标。

界面截图占位（可提交前用浏览器截取）：`docs/screenshots/main.png`、`trace.png`、`citations.png`、`manage.png`。

---

## 六、HTTP API 说明

### 6.1 Ollama 本地 API（本项目使用）

| 接口 | 用途 | 示例 |
| --- | --- | --- |
| `GET /api/tags` | 查看已拉取模型 | `curl -s http://127.0.0.1:11434/api/tags` |
| `POST /api/embed` | 批量向量化 | `curl -s http://127.0.0.1:11434/api/embed -d '{"model":"bge-m3","input":["本地文档问答"]}'` → `embeddings` 为 1024 维向量 |
| `POST /api/chat` | 对话 + 工具调用 | 见下 |

```bash
curl -s http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen3:8b",
  "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
  "stream": false,
  "think": false,
  "options": {"temperature": 0.1, "num_ctx": 8192}
}'
```

`agent.py` 中带工具的请求体还包含 `"tools": [...TOOL_SCHEMAS...]`；非流式响应中：

- `message.content`：最终文本；
- `message.tool_calls[].function.name / .arguments`：模型决定调用的工具名与参数字典；
- `prompt_eval_count` / `eval_count` / `eval_duration`（纳秒）：用于统计 tokens 与生成速度 `eval_count ÷ eval_duration × 10⁹`。  
  工具结果通过 `{"role": "tool", "tool_name": "...", "content": "<JSON 字符串>"}` 回填，assistant 消息原样带回 `tool_calls`。

### 6.2 Gradio HTTP API（端口 7862）

界面事件已命名：`ask`（问答，生成器/SSE 流式返回）、`upload_docs`（上传并重建索引）、`rebuild_index`（重建索引）。服务启动后可查看签名：

```powershell
curl.exe -s http://127.0.0.1:7862/gradio_api/info
```

调用 `ask` 示例（两步：先 POST 取 `event_id`，再 GET 订阅 SSE 事件流）：

```powershell
curl.exe -s -X POST http://127.0.0.1:7862/gradio_api/call/ask -H "Content-Type: application/json" `
  -d '{\"data\": [\"作业4 占总评成绩的百分之多少？\", \"qwen3:8b\", \"hybrid\", 4, true]}'
# => {"event_id": "..."}

curl.exe -N http://127.0.0.1:7862/gradio_api/call/ask/<EVENT_ID>
```

> 注意：Gradio 6 的 HTTP 调用要求请求体为 `{"data": [按组件顺序排列的参数]}`（`gr.State` 不参与传参）。返回的 SSE 帧为 `event: generating` / `event: complete`，`data` 是 JSON 数组，依次为：输入框、Chatbot 历史（messages 格式）、`null`（State 槽位）、执行轨迹 Markdown、引用来源 Markdown、统计 Markdown。真实请求示例与返回摘录见 `results/ui_api_test.log`。

文档管理 API 的调用流程（详见 `results/ui_manage_test.log`）：先用 `POST /gradio_api/upload`（multipart `files=@本地文件`）上传，拿到服务器缓存路径后构造 `FileData`（`{"path": ..., "meta": {"_type": "gradio.FileData"}, "orig_name": ...}`）作为 `{"data": [[FileData]]}` 调 `upload_docs`；`rebuild_index` 无需参数：`{"data": []}`。实测上传「上传测试文档.md」后索引从 7 份 / 57 块变为 8 份 / 58 块，检索可命中新文档（`上传测试文档.md#1`），删除后重建恢复为 7 份 / 57 块。

> 若只需脚本化调用，推荐直接用 `cli_agent.py --json`（见下节），它返回与界面同源的结构化结果（steps / citations / stats）。

---

## 七、CLI 用法

```bash
cd /data/deeplearning_hw/projects/assignment4_rag_agent
PY=/data/deeplearning_hw/venv/bin/python

# 1) 构建索引 / 查看已索引文档
$PY ingest.py
$PY ingest.py --list
$PY ingest.py --embed-model bge-m3            # 显式指定向量模型（失败自动回退）

# 2) 单题问答（漂亮打印轨迹、答案、引用、统计）
$PY cli_agent.py "作业4 占总评成绩的百分之多少？"

# 3) 指定模型 / 检索模式 / top_k
$PY cli_agent.py "qwen3:8b 在 8192 上下文下 KV Cache 多大？" --mode vector --top-k 4
$PY cli_agent.py "..." --mode bm25
$PY cli_agent.py "..." --model deepseek-r1:14b

# 4) 关闭 RAG（对比实验）：不提供工具与文档，直接让模型回答
$PY cli_agent.py "作业4 占总评成绩的百分之多少？" --no-rag

# 5) JSON 输出并落盘（实测脚本即用此方式）
$PY cli_agent.py "作业4 占总评成绩的百分之多少？" --json --json-out results/cases/manual.json

# 6) 仅检索自测（不调用 LLM）
$PY rag.py "夜间时段 机时 折算" --mode hybrid --top-k 4
```

`cli_agent.py --json` 输出结构：

```json
{
  "question": "...",
  "answer": "最终回答（含 [来源: 文件名#块号]）",
  "steps": [
    {"index": 1, "type": "decision", "label": "🤔 决策", "round": 1, "summary": "...", "elapsed": 1.23},
    {"index": 2, "type": "tool_call", "tool": "search_documents", "args": {"query": "..."}, "elapsed": 0},
    {"index": 3, "type": "observation", "tool": "search_documents", "summary": "检索（hybrid）命中 4 个片段：...", "elapsed": 0.05, "detail": "..."}
  ],
  "citations": [
    {"chunk_id": "课程作业说明.md#2", "source": "课程作业说明.md", "title": "...", "heading": "...",
     "score": 0.0325, "vector_score": 0.71, "bm25_score": 12.3, "text": "原文片段", "origin": "search_documents"}
  ],
  "stats": {
    "elapsed": 12.34, "llm_calls": 3, "tool_calls": 2, "retrieval_tool_calls": 1, "retrieval_hits": 4,
    "fallback_used": false, "prompt_tokens": 5000, "completion_tokens": 300, "tokens_per_second": 40.5,
    "citation_check": {"cited": ["课程作业说明.md#2"], "unmatched": [], "count": 1, "all_grounded": true}
  },
  "final": true, "status": "done"
}
```

---

## 八、示例文档（`docs/`，共 7 份）

| 文件 | 格式 | 主题与可考查事实 |
| --- | --- | --- |
| `课程作业说明.md` | Markdown | 4 次作业权重（40/20/20/20%）、作业4 要求、截止时间 2026-01-15 23:59、评分标准（功能完整性 40 分最高） |
| `Transformer原理笔记.md` | Markdown | base 6 层 / d_model 512 / 8 头 / d_ff 2048 / 65M 参数、缩放点积注意力、位置编码、训练配置 |
| `Ollama本地部署手册.md` | Markdown | 服务器 10.40.13.232、GPU1 A100 40GB、Ollama 0.40.25、端口 11434、模型清单与大小、SSH 隧道命令、路径规范 |
| `RAG与向量检索笔记.md` | Markdown | 切块策略（420/80）、bge-m3 1024 维、余弦相似度算例、BM25 公式与 bigram、RRF 公式（k=60）与算例 |
| `本地模型选型与显存估算.md` | Markdown | 量化位宽表、模型大小表、KV Cache 公式与算例（qwen3:8b 8192 → 1.125 GiB；总 6.83 GB）、GPU1 规划算例 |
| `实验室服务器使用规范.docx` | DOCX（含表格） | 每周免费 24 机时、超出 4 元/GPU·小时、夜间 50% 折算、报表/违规/扩容规则、附表速查 |
| `课程补充通知.pdf` | PDF | 作业4 报告 1500～3000 字、≥5 个测试问题、≥2 组对比实验、≥4 张截图、演示预约时间、技术深度评分细分 |

生成脚本：`scripts/gen_pdf.py`（PyMuPDF，本地运行）、`scripts/gen_docx.py`（python-docx，服务器运行）。

---

## 九、测试与复现

### 9.1 构建索引

```bash
$PY ingest.py 2>&1 | tee results/build_index.log
```

真实输出（2026-12-21 20:42:55，`results/build_index.log`）：7 份文档、57 个块、1024 维、`bge-m3`、块长 min 166 / avg 356.0 / max 420、向量化 1.30 s、总耗时 5.49 s、向量数据 233,472 字节（`vectors.npy` 文件 233,600 字节）。各文档块数：Ollama本地部署手册 11、RAG与向量检索笔记 9、Transformer原理笔记 9、实验室服务器使用规范.docx 7、本地模型选型与显存估算 11、课程作业说明 6、课程补充通知.pdf 4。随后在 20:44 通过界面 API 上传测试文档再删除并重建（见 `results/ui_manage_test.log`），最终索引仍为 7 份 / 57 块 / 1024 维 / `bge-m3`（构建于 20:44:03，统计完全一致）。

> 模型拉取阶段还实测了回退机制：`bge-m3` 尚未就绪时 `ingest.py` 自动回退 `nomic-embed-text`（768 维），日志出现“向量模型 bge-m3 不可用，回退到 nomic-embed-text”；`bge-m3` 就绪后重建为 1024 维。

### 9.2 全量测试问题（7 个）

```bash
$PY scripts/run_tests.py --model qwen3:8b --mode hybrid --top-k 4
```

脚本逐个以独立进程调用 `cli_agent.py "<问题>" --json --json-out results/cases/<id>.json`，再生成：
- `results/test_cases.json`：完整结果（答案、轨迹、引用、统计、核对项）；
- `results/test_cases.md`：人类可读的测试记录；
- `results/cases/<id>.{json,stdout.log,stderr.log}`：原始输出。

覆盖：单跳事实、跨文档多跳、需要 calculator 的计算题、列举文档、PDF 单跳、加权计算、文档外无关问题（应拒答不编造）。

### 9.3 对比实验（2 组）

```bash
$PY scripts/run_compare.py --model qwen3:8b
```

- **实验 A（检索层）**：11 条查询 × `vector` / `bm25` / `hybrid`，统计 Top-1 命中率、Hit@4、MRR、关键词完整覆盖率 → `results/retrieval_compare.{json,md}`；
- **实验 B（RAG 开/关）**：对 4 个代表问题（单跳、多跳、计算、无关问题）用 `cli_agent.py --no-rag` 实测（无工具、无文档），与 RAG 开启结果对比答案事实核对、工具调用、引用数 → `results/no_rag_results.json`、`results/compare.md`。
- **补充（模型对比）**：用 `deepseek-r1:14b` 跑同一单跳题（`results/deepseek_cases/case1_deepseek.json`）：模型未主动检索，触发系统兜底检索后给出答案（42.51 s，24.26 tok/s），且编造了不存在的引用 `评分标准细则.md#5`，被引用校验记为 unmatched；说明小模型/不同模型的工具调用稳定性差异与引用校验的必要性。

### 9.4 实测结果摘要

**① 全量测试（2026-12-21 20:43，`results/test_cases.md` / `test_cases.json`）**：`qwen3:8b` + `hybrid` + top_k=4 + 7 份 / 57 块 `bge-m3` 索引，**7 个用例全部完成，32/32 项核对通过**，单题耗时 0.46～4.09 s，生成速度 124～145 tok/s，回答内引用全部能在检索结果中找到（unmatched = 0）。

| 用例 | 类别 | 耗时(s) | 工具调用（模型自主决定） | 答案要点 |
| --- | --- | ---: | --- | --- |
| 1 | 单跳事实 | 1.84 | `search_documents` ×1 | 20%；2026-01-15 23:59；功能完整性 40 分（最高） |
| 2 | 跨文档多跳 | 2.64 | `search_documents` ×1 | 文件 5.2 GB；KV Cache 1.125 GiB；总显存约 6.83 GB |
| 3 | 需要计算器 | 2.10 | `search_documents` → `calculator("22 + (6 * 0.5)")=25` | 25 机时；超出 1 机时；支付 4 元 |
| 4 | 列举文档 | 2.37 | `list_documents` ×1 | 正确列出全部 7 份文档与主题 |
| 5 | 无关问题 | 0.46 | 未调用 → **触发兜底检索** → 再作答 | 「文档中未找到相关信息。」（拒绝编造） |
| 6 | PDF 单跳 | 2.06 | `search_documents` ×1 | 1500～3000 字；5 类场景；2 组对比；4 张截图 |
| 7 | 加权计算 | 4.09 | `search_documents` → `calculator("9 / 0.2")=45` | 至少 45 分 |

**② 对比实验 A：检索层（`results/retrieval_compare.md`，11 条查询 × 3 种模式）**

| 模式 | Top-1 命中率 | Hit@4 | MRR | 关键词完整覆盖率 |
| --- | ---: | ---: | ---: | ---: |
| vector | 90.9% | 100.0% | 0.955 | 90.0%（9/10） |
| bm25 | 81.8% | 100.0% | 0.909 | 90.0%（9/10） |
| hybrid | 90.9% | 100.0% | 0.955 | **100.0%（10/10）** |

**③ 对比实验 B：RAG 开 vs 关（`results/compare.md`、`results/no_rag_results.json`）**：关闭 RAG 后 `qwen3:8b` 的 4 个用例事实核对全部失败（0/3、0/3、0/2、0/2）：case2 把 qwen3:8b 说成“约 40GB、KV Cache 约 16GB、总显存约 56GB”；case3 假设“免费配额 20 机时、忽略夜间折扣”算出 28 机时/8 元；case5 编造“意大利选手马尔科·波波维奇（Marco Polo）”；case1 则要求用户提供课程信息。开启 RAG 后全部正确并带引用。

**④ 补充：模型对比（`results/deepseek_cases/case1_deepseek.json`）**：同一单跳题改用 `deepseek-r1:14b`，模型第 1 轮未调用工具直接作答 → 触发系统兜底检索 → 给出大部分正确的答案，耗时 42.51 s、24.26 tok/s，但引用了不存在的 `[来源: 评分标准细则.md#5]`，被引用校验标记为 `unmatched`。

**⑤ Web 界面与 API（`results/ui_api_test.log`、`results/ui_manage_test.log`、`results/app.log`）**：Gradio API `/ask` 两次测试 1.71 s 与 2.39 s；上传「上传测试文档.md」后索引 7→8 份 / 57→58 块并能检索到 `上传测试文档.md#1`，删除后重建恢复 7 份 / 57 块。tmux `a4` 运行中，`http://127.0.0.1:7862/` 返回 200，`a4.log` 中 Traceback 数为 0。

**⑥ 说明**：服务器 GPU1 为课程多人共享。在 20:35 的一次重跑中，因 GPU1 被其他课程作业占满，单题耗时一度升至 24.7～276.7 s，且出现一次查询向量加载超时导致兜底检索失败；随后已将查询向量超时提高到 300 s、取消查询阶段的跨模型回退，并在 `hybrid` 模式中增加“向量不可用时自动降级为 BM25”的容错。上述汇总采用 20:43 GPU 空闲窗口的完整实测结果。

---

## 十、配置项（环境变量，均可选）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama 服务地址 |
| `RAG_LLM_MODEL` | `qwen3:8b` | 对话/Agent 模型 |
| `RAG_EMBED_MODEL` | `bge-m3` | 向量模型（HTTP/UI/ingest 默认） |
| `RAG_EMBED_FALLBACK` | `nomic-embed-text` | 回退向量模型（维度不同时必须重建索引） |
| `RAG_DOCS_DIR` | `<项目>/docs` | 文档目录 |
| `RAG_STORAGE_DIR` | `<项目>/storage` | 索引目录 |
| `RAG_CHUNK_SIZE` | `420` | 目标块大小（字符） |
| `RAG_CHUNK_OVERLAP` | `80` | 块重叠（字符） |
| `RAG_TOP_K` | `4` | 默认检索 top_k |
| `RAG_RRF_K` | `60` | RRF 平滑常数 |
| `RAG_RETRIEVAL_MODE` | `hybrid` | 默认检索模式（`hybrid` / `vector` / `bm25`） |
| `RAG_BM25_K1` / `RAG_BM25_B` | `1.5` / `0.75` | BM25 参数 |

`RAGAgent` 构造参数：`model`、`retrieval_mode`、`top_k`、`max_steps=6`、`think=False`、`temperature=0.1`、`num_ctx=8192`、`rag_enabled=True`、`timeout=300`、`max_retries=2`、`verbose`。

---

## 十一、已知限制

1. **运行依赖**：需先启动 Ollama 并拉取 `qwen3:8b` 与 `bge-m3`；若 `bge-m3` 缺失会自动回退 `nomic-embed-text`（768 维），切换模型后必须重建索引（`ingest.py` 或界面「重建索引」）。
2. **PDF 仅支持文本层**：`pypdf` 无法提取扫描版 PDF（无 OCR）；示例 PDF 由 PyMuPDF 生成，文本可正常提取。
3. **8B 模型能力有限**：`qwen3:8b` 在复杂多跳和长表格上偶尔会遗漏引用或需要多次检索；系统提示词、兜底检索与引用校验用于降低风险，但不能 100% 消除模型幻觉。
4. **BM25 分词**：中文采用 bigram + 短串切分，不依赖 jieba；召回对极短查询（单字）和同义改写弱于向量检索，因此默认用混合检索。
5. **索引规模**：全量向量矩阵用 numpy 精确检索，适合数千～数万块；更大规模需要引入 FAISS 等近似最近邻索引。
6. **多轮上下文**：界面向 Agent 传入最近 4 条历史消息（每条截断 1500 字符），引用来源面板只显示当前轮检索到的块。
7. **上传接口**：界面与 Gradio API 上传的文件保存在服务器 `docs/` 下（同名覆盖）；单文件限制 20MB，仅接受 `.md/.markdown/.txt/.pdf/.docx`。
8. **系统盘限制**：服务器 `/` 仅剩约 4GB，本项目所有产物（storage/results/docs/日志）都在 `/data/...` 下，复现时请勿写入 `/tmp` 或 home 大文件。
