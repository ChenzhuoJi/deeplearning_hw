# 作业 2：本地部署大语言模型 + 聊天窗

> 深度学习上机作业 2 —— 在远程 GPU 服务器上用 **Ollama** 本地部署 **Qwen3-8B** 与 **DeepSeek-R1-14B**（GGUF 量化），
> 并用 **Gradio 6** 实现一个支持流式输出、多轮对话、思考过程展示与性能统计的中文聊天窗；同时提供命令行聊天客户端 `cli_chat.py`。
>
> **界面风格**：Web 界面（及演示视频）采用统一的**瑞士国际主义（Swiss International Style）**设计——纸色底 `#F1EEE7`、黑字、单一红色 `#E1251B` 强调、直角无圆角、发丝线分隔、大字号编号标题；去掉装饰性徽章/渐变/阴影与说明小字，统计信息以大字数据条呈现。

---

## 1. 项目简介

- **模型本地部署**：模型权重与推理全部运行在实验服务器（`10.40.13.232`，2×A100 40GB）的 **GPU1** 上，由 Ollama 0.40.25 提供 REST 接口（`127.0.0.1:11434`），不依赖任何外部云端 API。
- **聊天窗**：Gradio 6 中文界面，监听服务器 `127.0.0.1:7860`，通过 SSH 隧道映射到本机浏览器访问。
- **核心能力**：
  - 模型下拉框动态读取 `/api/tags`（Qwen3-8B / DeepSeek-R1-14B，带中文备注）
  - 流式输出（逐 token 追加到聊天气泡）
  - 多轮上下文（保留完整对话历史，`num_ctx=8192`）
  - 思考过程与最终答案分离展示（`gr.Accordion` + Markdown，流式更新）
  - 可调参数：系统提示词、temperature（0~1.5）、最大生成长度、思考模式开关（Qwen3 生效）
  - 性能统计区：总耗时、首 token 延迟（TTFT）、生成速度 tokens/s、prompt/completion tokens、模型加载耗时
  - 清空对话、示例问题按钮、模型列表刷新
  - 健壮性：Ollama 未连接 / 模型不存在 / 请求异常时给出友好中文提示，不崩溃
- **命令行客户端**：`cli_chat.py` 支持 `/model`、`/models`、`/think on|off`、`/temp`、`/system`、`/stats`、`/clear`、`/exit` 等命令，也支持 `-p/--prompt` 单次提问与 `--json` 输出，便于脚本化测试。

---

## 2. 目录结构

```
assignment2_llm_chat/
├── app.py                  # Gradio 6 聊天窗（界面 + 流式生成器 respond + 统计渲染）
├── ollama_client.py        # 轻量 Ollama REST 客户端（/api/tags /api/show /api/ps /api/chat 流式）
├── cli_chat.py             # 命令行聊天客户端（交互式 + 单次提问 --json）
├── run.sh                  # 服务器启动脚本（tmux 会话 a2，Gradio 127.0.0.1:7860）
├── README.md               # 本文件
├── 实验报告.md              # 中文实验报告（含真实测试记录与性能数据）
├── requirements.txt        # Python 依赖（requests、gradio）
├── results/                # 实测证据
│   ├── benchmark.json      # 两模型基准测试（问题、回答、思考过程、完整统计字段）
│   ├── verify_output.json  # 后端验证脚本输出（ollama_client + app.respond）
│   ├── gradio_api_test.json# Gradio HTTP/SSE 端到端测试输出
│   ├── test_transcript.md  # 可读版真实问答记录 + 性能数据
│   ├── cli_interactive_demo.txt # cli_chat.py 交互命令（/model、/think、/clear 等）演示输出
│   ├── final_smoke.txt     # 最终重启后经 Gradio API 的冒烟验证输出
│   └── a2.log              # Gradio 应用日志（无 Traceback）
└── tests/
    ├── test_fake_server.py # 假 Ollama 服务单元测试（无需 GPU/模型）
    ├── verify_backend.py   # 后端验证（元信息接口、错误处理、app.respond 流式、多轮、CLI）
    ├── benchmark.py        # 性能与效果基准测试（生成 results/benchmark.json）
    ├── test_gradio_api.py  # 通过 gradio_client 走 HTTP/SSE 调用正在运行的应用
    └── make_transcript.py  # 把 results/*.json 汇总成 results/test_transcript.md
```

本机工作区（`D:\Desktop\Research\deeplearning_hw`）还提供 `scripts/connect.ps1`，可一键建立 SSH 隧道。

---

## 3. 系统架构

```mermaid
flowchart LR
    subgraph Client["本机 Windows"]
        B["浏览器<br/>http://127.0.0.1:7860"]
        T["SSH 隧道<br/>ssh -N -L 11434/7860<br/>ubuntu@10.40.13.232"]
        CLI["cli_chat.py<br/>(可选)"]
    end

    subgraph Server["服务器 ubuntu@10.40.13.232"]
        subgraph App["Gradio 6 应用 (app.py, 127.0.0.1:7860)"]
            UI["聊天窗 UI<br/>Chatbot / Accordion / 统计区"]
            GEN["respond() 流式生成器"]
            CL["OllamaClient<br/>(ollama_client.py)"]
        end
        OLL["Ollama 0.40.25<br/>127.0.0.1:11434<br/>CUDA_VISIBLE_DEVICES=1"]
        M1["qwen3:8b<br/>GGUF Q4_K_M ≈5.2GB"]
        M2["deepseek-r1:14b<br/>GGUF Q4_K_M ≈9.0GB"]
    end

    B -- "HTTP / SSE" --> T
    T --> UI
    CLI -- "REST (经隧道)" --> OLL
    UI --> GEN --> CL
    CL -- "POST /api/chat (stream=true, NDJSON)" --> OLL
    OLL --> M1
    OLL --> M2
```

请求链路：

1. 用户在聊天窗输入问题 → 触发 Gradio 事件 `respond()`（生成器）。
2. `respond()` 把 `system_prompt + 历史多轮 + 当前问题` 组装成 `messages`，连同 `think`、`options(temperature/num_predict/num_ctx)` 交给 `OllamaClient.chat_stream()`。
3. `OllamaClient` 以 `stream=true` 调用 `POST http://127.0.0.1:11434/api/chat`，逐行解析 NDJSON：
   - `message.thinking` → 思考过程；`message.content` → 正文；若服务端把 `<think>...</think>` 写在正文里，则由 `ThinkTagSplitter` 流式拆分。
   - 最后一个 chunk 的 `eval_count / eval_duration / prompt_eval_count / load_duration / total_duration` 用于计算 tokens/s、服务端耗时；客户端同时用墙钟时间统计总耗时与首 token 延迟。
4. `respond()` 节流地 yield `(chatbot, thinking_md, stats_html, state_messages, msg_box)`，界面实时刷新；结束后把本轮问答写入 `gr.State` 供下一轮使用。

---

## 4. 运行环境

| 项目 | 配置 |
|---|---|
| 服务器 | `ubuntu@10.40.13.232`（SSH 免密），代码目录 `/data/deeplearning_hw/projects/assignment2_llm_chat` |
| GPU | 2× NVIDIA A100 40GB；GPU0 被其它训练任务占用，**Ollama 仅绑定 GPU1**（`CUDA_VISIBLE_DEVICES=1`） |
| 推理框架 | Ollama 0.40.25，服务地址 `http://127.0.0.1:11434`，模型目录 `/data/deeplearning_hw/ollama_models`，日志 `/data/deeplearning_hw/logs/ollama.log` |
| 模型 | `qwen3:8b`（通义千问3 8B，支持思考模式）、`deepseek-r1:14b`（DeepSeek-R1 蒸馏 Qwen-14B 推理模型） |
| Python | `/data/deeplearning_hw/venv/bin/python`（gradio 6.34.0、requests） |
| 应用端口 | Gradio `127.0.0.1:7860`（仅本机回环，经 SSH 隧道访问） |

> Ollama 由实验环境统一启动（`/data/deeplearning_hw/scripts/start_ollama.sh`），本项目不停止、不重启 Ollama，也不重复 `ollama pull`。

---

## 5. 连接服务器与访问聊天窗

### 5.1 一键开隧道（推荐）

在本机工作区根目录 `D:\Desktop\Research\deeplearning_hw` 执行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\connect.ps1
```

脚本会建立 SSH 隧道并保持窗口；按 `Ctrl+C` 关闭。后台模式：`scripts\connect.ps1 -Background`。

### 5.2 手动开隧道

```bash
ssh -N -L 11434:127.0.0.1:11434 -L 7860:127.0.0.1:7860 ubuntu@10.40.13.232
```

（如还需要作业 3/4 的端口：`-L 7861:127.0.0.1:7861 -L 7862:127.0.0.1:7862`）

隧道建立后，在本机浏览器打开：**http://127.0.0.1:7860**

验证：

```powershell
curl.exe -s -o NUL -w "%{http_code}" http://127.0.0.1:7860/      # 应输出 200
curl.exe -s http://127.0.0.1:11434/api/tags                       # 应列出 qwen3:8b、deepseek-r1:14b
```

---

## 6. 启动方法

### 6.1 服务器上启动 / 停止 Gradio 聊天窗

代码从本机同步到服务器：

```powershell
scp -o BatchMode=yes -r D:\Desktop\Research\deeplearning_hw\assignment2_llm_chat\* ubuntu@10.40.13.232:/data/deeplearning_hw/projects/assignment2_llm_chat/
```

```bash
ssh ubuntu@10.40.13.232
cd /data/deeplearning_hw/projects/assignment2_llm_chat
./run.sh start      # 在 tmux 会话 a2 中后台启动，等待 HTTP 200 后返回
./run.sh status     # 查看 tmux 会话 / HTTP 状态 / Ollama 状态 / 最近日志
./run.sh logs       # 查看日志尾部
./run.sh restart    # 重启
./run.sh stop       # 停止
./run.sh fg         # 前台运行（调试）
```

`run.sh` 等价的核心命令：

```bash
tmux new-session -d -s a2 \
  'cd /data/deeplearning_hw/projects/assignment2_llm_chat && \
   OLLAMA_HOST=http://127.0.0.1:11434 GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT=7860 \
   /data/deeplearning_hw/venv/bin/python app.py >> /data/deeplearning_hw/logs/a2.log 2>&1'
```

> 缓存 / 临时文件统一写到 `/data/deeplearning_hw/tmp` 与 `/data/deeplearning_hw/cache`（服务器 `/` 盘空间紧张）。

### 6.2 本机直接运行（可选）

如果本机装了 `gradio>=6` 与 `requests`，且 SSH 隧道已把服务器 11434 映射到本机 11434，也可以直接：

```powershell
pip install -r requirements.txt
$env:OLLAMA_HOST="http://127.0.0.1:11434"
python app.py
```

### 6.3 命令行客户端

```bash
# 交互式聊天（默认 qwen3:8b）
python cli_chat.py
# 指定模型 / 开启思考
python cli_chat.py --model deepseek-r1:14b
python cli_chat.py --model qwen3:8b --think
# 单次提问（脚本 / 测试）
python cli_chat.py -m qwen3:8b --no-think -p "用一句话解释什么是大语言模型。"
python cli_chat.py -m deepseek-r1:14b -p "鸡兔同笼：35 个头 94 只脚" --json
```

交互模式命令：`/model <name>` 切换模型、`/models` 列出模型、`/think on|off` 思考开关（Qwen3 生效；DeepSeek-R1 始终思考）、`/temp <float>`、`/system <text>`、`/stats`、`/clear` 清空上下文、`/help`、`/exit`。

---

## 7. 界面与参数说明

| 控件 | 说明 | 默认值 |
|---|---|---|
| 模型下拉框 | 动态读取 `/api/tags` 中已安装的对话模型（过滤纯 embedding 模型），带中文备注；点「刷新模型列表」可重新读取 | `qwen3:8b` |
| 思考模式（Qwen3 生效） | 勾选后对 Qwen3 发送 `"think": true`，思考过程流式显示在「思考过程」折叠面板；关闭则发送 `"think": false` 直接回答。DeepSeek-R1 为推理模型，始终以 `think: true` 运行（若服务端不支持该参数则自动回退到解析 `<think>` 标签） | 关闭 |
| Temperature | 采样温度，0~1.5，越低越稳定、越高越发散 | 0.7 |
| 最大生成长度 | `num_predict`，单次回答最多生成的 token 数（含思考过程） | 2048（范围 128~8192） |
| 系统提示词 | 每轮请求都会放在 messages 首位，可随时修改并立即生效 | 中文助手提示词 |
| 清空对话 | 清空聊天区、思考区、统计区与多轮上下文 | — |
| 示例问题 | 4 个中文示例，点击后填入输入框，再点「发送」或按 Enter | — |

**统计区字段**

| 字段 | 含义 |
|---|---|
| 总耗时 | 客户端墙钟时间：从发出 `/api/chat` 请求到收到 `done` chunk |
| 首 token 延迟（TTFT） | 从发出请求到收到第一个非空 `thinking` 或 `content` 增量的墙钟时间 |
| 生成速度（tokens/s） | 服务端 `eval_count / (eval_duration / 1e9)`，即解码阶段速度 |
| 生成 tokens | 服务端 `eval_count`（含思考过程与正文） |
| prompt tokens | 服务端 `prompt_eval_count` |
| 模型加载 | 服务端 `load_duration`（首次加载模型时较大，模型驻留后为 0） |

Ollama 请求固定参数：`num_ctx=8192`、`stream=true`；`think` 按模型能力发送；`options` 仅传 `temperature`、`num_predict`、`num_ctx`。

**健壮性处理**

- Ollama 不可达（未启动 / 隧道断开）：抛出 `OllamaConnectionError`，聊天区显示 `⚠️ 无法连接 Ollama 服务…` 中文提示，侧边栏状态变为「● Ollama 未连接」。
- 模型不存在 / 尚未下载完成：`OllamaModelNotFoundError`，提示执行 `ollama pull` 并列出当前已安装模型。
- 生成中途出错：保留已生成的部分内容并追加错误说明；任何未知异常同样被捕获为中文提示，应用不会崩溃。
- 回答被最大生成长度截断（`done_reason=length`）：在回答末尾追加提醒。

---

## 8. 测试方法

所有测试均在服务器上、通过真实 Ollama 模型运行，输出保存到 `results/`。

```bash
cd /data/deeplearning_hw/projects/assignment2_llm_chat
PY=/data/deeplearning_hw/venv/bin/python

# 1) 客户端自检：版本 + 已安装模型
$PY ollama_client.py

# 1.5) 单元测试：假 Ollama 服务（无需真实模型，覆盖 NDJSON 解析、<think> 拆分、错误处理、app.respond）
$PY tests/test_fake_server.py

# 2) 后端验证：REST 元信息、错误处理、app.respond 流式/思考开关/多轮、CLI
$PY tests/verify_backend.py --out results/verify_output.json

# 3) 基准测试：两模型 × 知识问答/数学推理/多轮对话（生成 results/benchmark.json）
$PY tests/benchmark.py --out results/benchmark.json

# 4) Gradio 端到端：通过 gradio_client 走 HTTP/SSE 调用正在运行的应用
$PY tests/test_gradio_api.py --out results/gradio_api_test.json

# 5) 汇总可读版实测记录
$PY tests/make_transcript.py --results results --out results/test_transcript.md
```

---

## 9. 实测结果摘要

> 完整问答原文与逐项统计见 `results/test_transcript.md`、`results/benchmark.json` 与 `实验报告.md`。

> 完整问答原文与逐项统计见 `results/test_transcript.md`、`results/benchmark.json` 与 `实验报告.md`。
> 以下数字全部来自 2026-12-21 晚在服务器上对真实模型的实测（Ollama 0.40.25，GPU1 A100-PCIE-40GB，Ollama 与其它作业共享 GPU1 时会有一定波动）。

**模型信息（`/api/tags` + `/api/show`）**

| 模型 | 大小 | 参数规模 | 量化 | 上下文长度 | capabilities |
|---|---:|---|---|---:|---|
| `qwen3:8b` | 5.23 GB | 8.2B | Q4_K_M | 40960 | completion, tools, thinking |
| `deepseek-r1:14b` | 8.99 GB | 14.8B | Q4_K_M | 131072 | tools, thinking, completion |

**冷加载耗时**（首次请求把模型加载进显存，`load_duration`）：`qwen3:8b` 约 20 s；`deepseek-r1:14b` 约 133～183 s（与其它作业争抢显存/磁盘时会重新加载）。模型驻留显存后请求的 `load_duration` 约 0.002 s。

**基准测试**（temperature=0.7，num_predict=4096，num_ctx=8192，默认中文系统提示词；模型已驻留显存）

| 用例 | 模型 | think | 轮次 | 总耗时 (s) | 首 token (s) | 生成速度 (tokens/s) | prompt tokens | completion tokens | 结束原因 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 中文知识（Transformer 三句话） | qwen3:8b | False | 1 | 2.44 | 0.15 | 35.35 | 68 | 81 | stop |
| 数学推理（鸡兔同笼） | qwen3:8b | False | 1 | 12.51 | 0.10 | 40.36 | 82 | 501 | stop |
| 多轮对话 | qwen3:8b | False | 1 | 2.35 | 1.50 | 37.87 | 72 | 32 | stop |
| 多轮对话 | qwen3:8b | False | 2 | 2.45 | 2.12 | 39.63 | 128 | 13 | stop |
| 数学推理（鸡兔同笼） | qwen3:8b | True | 1 | 29.55 | 0.14 | 35.40 | 76 | 1043 | stop |
| 中文知识（TCP 三次握手） | deepseek-r1:14b | True | 1 | 21.44 | 0.25 | 27.97 | 45 | 595 | stop |
| 数学推理（鸡兔同笼） | deepseek-r1:14b | True | 1 | 25.19 | 0.36 | 20.54 | 64 | 512 | stop |
| 多轮对话 | deepseek-r1:14b | True | 1 | 13.32 | 0.22 | 20.28 | 46 | 267 | stop |
| 多轮对话 | deepseek-r1:14b | True | 2 | 16.20 | 0.34 | 17.00 | 93 | 272 | stop |

**结论要点**

- 两个模型都正确解出了「鸡兔同笼」（鸡 23 只、兔 12 只），多轮对话都能记住用户信息（小明/Python、小红/深度学习）。
- Qwen3-8B 关闭思考时速度约 35～40 tokens/s，回答简洁；开启思考后思考过程 908 字、总生成 1043 tokens，耗时 29.55 s（约为关闭时的 2.4 倍），答案更详细。
- DeepSeek-R1-14B 为推理模型，每次回答都先输出思考过程（本次 260～942 字），生成速度约 17～28 tokens/s，最终答案简洁准确；首次加载耗时明显高于 8B 模型。
- 应用层验证：`tests/test_fake_server.py` 17/17 通过（假 Ollama 服务，含 `app.respond` 全链路）、`tests/verify_backend.py` 15/15 通过（真实模型 + 错误处理 + 多轮 + CLI）、`tests/test_gradio_api.py` 6/6 通过（HTTP 200、Gradio `/chat` 公开 API 流式、State 多轮、think=True、DeepSeek-R1）。
- 应用日志 `/data/deeplearning_hw/logs/a2.log` 无 Traceback；Windows 本机经隧道访问 `http://127.0.0.1:7860/` 返回 HTTP 200。

---

## 10. 常见问题

| 现象 | 原因与处理 |
|---|---|
| 本机 `curl http://127.0.0.1:7860/` 连接失败 | SSH 隧道未建立或已断开，重新运行 `scripts\connect.ps1` |
| 页面提示「无法连接 Ollama 服务」 | 服务器 Ollama 未运行（由环境统一启动，见 `/data/deeplearning_hw/scripts/start_ollama.sh`）或 11434 隧道断开 |
| 下拉框为空 | 模型仍在下载（`ollama pull`）或仅安装了 embedding 模型；下载完成后点「刷新模型列表」 |
| 首次回答很慢 | 首次请求需要把模型加载进 GPU 显存（`load_duration` 较大），之后 30 分钟内模型驻留显存，速度恢复正常 |
| 回答末尾提示被截断 | 生成长度达到「最大生成长度」，调大滑块（最多 8192）后重试；DeepSeek-R1 的思考过程会占用生成长度 |
| 页面样式与旧版 Gradio 教程不一致 | 本项目使用 Gradio 6.34：`gr.Chatbot` 只支持 messages 格式（无 `type` 参数），`theme/css` 需传给 `launch()` |
