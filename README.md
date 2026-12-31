# 深度学习上机 · 四个作业（服务器 A100 本地部署）

四个作业全部完成：代码、README、中文实验报告与真实运行证据都在本目录中。
**模型训练与推理全部运行在实验室服务器（`ubuntu@10.40.13.232`，GPU1：NVIDIA A100-PCIE-40GB）上**，本机 Windows 通过 SSH 隧道访问 Web 界面。

三个 Web 界面与演示视频统一采用**瑞士国际主义（Swiss International Style）**视觉：纸色底（`#F1EEE7`）、黑字、单一红色强调（`#E1251B`）、直角无圆角、发丝线网格、醒目的编号与大字号排版，去掉装饰性徽章、渐变、阴影与说明小字；界面数据区（耗时 / 速度 / tokens 等）以大字数据条展示。

## 1. 作业总览

| # | 作业要求 | 实现内容 | 技术栈 / 模型 | 入口（本机浏览器） | 文档 |
| --- | --- | --- | --- | --- | --- |
| 1 | 复现 transformer | 纯 PyTorch 从零实现 Encoder-Decoder Transformer（多头注意力、位置编码、Post-LN、权重绑定、Noam 调度、标签平滑、束搜索、BLEU、注意力/表示分析），在 Multi30k en→de 上训练 60 epochs，测试集 **BLEU 25.27**（beam=4；贪心 24.68），最佳验证 BLEU 25.05 | PyTorch 2.6.0+cu124（不用 `nn.MultiheadAttention` / `transformers`） | CLI：`translate.py` / `run_train.sh` | [assignment1 README](assignment1_transformer/README.md) · [实验报告](assignment1_transformer/实验报告.md) |
| 2 | 本地部署大语言模型（deepseek、qwen 等），组成一个聊天窗 | Ollama 本地部署 `qwen3:8b` 与 `deepseek-r1:14b`，Gradio 聊天窗：模型切换、思考过程展示、流式输出、多轮对话、参数调节、首 token 延迟与 tokens/s 统计 | Ollama 0.40.25 + Gradio 6.34 + Qwen3-8B / DeepSeek-R1-14B（Q4_K_M） | **http://127.0.0.1:7860** | [assignment2 README](assignment2_llm_chat/README.md) · [实验报告](assignment2_llm_chat/实验报告.md) |
| 3 | 多模态大模型，最好本地部署 | Ollama 本地部署 `qwen3-vl:8b`（6.19GB），Gradio 多模态界面：图片上传、OCR、图像描述、视觉问答、图表解读、多图对比、多轮图文对话、思考过程与性能统计；4 张样例图 7 组 9 轮实测全部正确，平均 7.78 s/轮、约 124 tokens/s、显存 6.74GB | Ollama 0.40.25 + Gradio 6.34 + Qwen3-VL-8B（Q4_K_M） | **http://127.0.0.1:7861** | [assignment3 README](assignment3_multimodal/README.md) · [实验报告](assignment3_multimodal/实验报告.md) |
| 4 | 自己做一个项目，agent 本地 | **LocalDocsAgent 本地文档 RAG 问答 Agent**：7 份示例文档（md/pdf/docx）→ 分块 → bge-m3 向量 + BM25 混合检索（RRF）→ Qwen3-8B tool-calling 智能体循环（search_documents / list_documents / read_document / calculator）→ 带引用回答；Gradio 界面展示执行轨迹、引用来源，支持上传文档重建索引 | Ollama + Qwen3-8B + bge-m3 + Gradio 6.34 | **http://127.0.0.1:7862** | [assignment4 README](assignment4_rag_agent/README.md) · [实验报告](assignment4_rag_agent/实验报告.md) |

## 2. 目录结构

```
deeplearning_hw/
├── README.md                    # 本文件（总览）
├── scripts/connect.ps1          # 一键建立 SSH 隧道（映射 11434 / 7860 / 7861 / 7862）
├── remote/                      # 服务器部署说明与 Ollama 启动脚本（start_ollama.sh、README.md）
├── assignment1_transformer/     # 作业1：从零复现 Transformer
├── assignment2_llm_chat/        # 作业2：本地 LLM 聊天窗（端口 7860）
├── assignment3_multimodal/      # 作业3：多模态大模型 Qwen3-VL（端口 7861）
├── assignment4_rag_agent/       # 作业4：本地文档 RAG 问答 Agent（端口 7862）
└── demo_video/                  # 四个作业合集演示视频（真实操作录屏 + 实测结果 + AI 配音 + 字幕）
    ├── 四个作业演示.mp4          # 成品视频：1920×1080 · 3 分 11 秒 · 瑞士风格画面 + MiniMax Speech 中文配音 + 同步字幕（10.6 MB）
    ├── README.md / 讲稿与分镜.md # 视频说明、逐镜头旁白
    └── build_demo_video.py 等    # 可复现的合成/录屏脚本（含服务器 PTY 真实终端录制与 asciinema 回放）
```

> 演示视频：`demo_video/四个作业演示.mp4` —— 用无头 Chrome 真实操作三个（瑞士风格重构后的）Web 应用录屏（作业2 Qwen3-8B / DeepSeek-R1、作业3 多模态 OCR 与图表解读、作业4 RAG Agent 三轮提问）；作业1 为**服务器伪终端里的真实 bash 会话录屏**（真实执行 `translate.py --beam 4` 与 `grep summary.json`，asciinema-player 原速回放）+ 训练曲线/注意力图；配音为 **MiniMax Speech**（音色 `Chinese (Mandarin)_Radio_Host` 电台男主播，经 MiniMax Code 的 `matrix` 连接器合成；备用 edge-tts）+ 同步字幕；详见 [demo_video/README.md](demo_video/README.md)。

服务器侧代码位于 `/data/deeplearning_hw/projects/assignment{1..4}_*`，与本机内容一致；部署过程见 [remote/README.md](remote/README.md)。

## 3. 快速开始（本机 Windows）

服务已在服务器上运行（Ollama 127.0.0.1:11434，三个 Gradio 应用分别监听 127.0.0.1:7860/7861/7862；tmux 会话 `a2/a3/a4`）。

```powershell
# 1) 在 PowerShell 中进入本目录，建立 SSH 隧道（后台运行）
powershell -ExecutionPolicy Bypass -File .\scripts\connect.ps1 -Background

# 2) 打开浏览器访问三个作业的界面
#    作业2 大语言模型聊天窗   http://127.0.0.1:7860
#    作业3 多模态大模型       http://127.0.0.1:7861
#    作业4 本地文档 RAG Agent http://127.0.0.1:7862

# 3) 关闭隧道
powershell -ExecutionPolicy Bypass -File .\scripts\connect.ps1 -Stop
```

> 说明：
> - 模型推理在服务器 GPU1（A100 40GB）上，Ollama 设置 `OLLAMA_KEEP_ALIVE=30m`；若 30 分钟无人调用，模型会从显存卸载，**下次首次提问需要重新加载（约 10~45 秒）**，属正常现象。
> - 也可以手动建立隧道：`ssh -N -L 11434:127.0.0.1:11434 -L 7860:127.0.0.1:7860 -L 7861:127.0.0.1:7861 -L 7862:127.0.0.1:7862 ubuntu@10.40.13.232`。
> - 作业 1 无需 Web 界面：服务器上 `cd /data/deeplearning_hw/projects/assignment1_transformer && ./run_train.sh --epochs 60` 可复现训练；本机 `assignment1_transformer/` 内含 `checkpoints/best.pt`，`python translate.py --ckpt checkpoints/best.pt --text "..." --beam 2` 可用 CPU 直接翻译。

## 4. 服务器环境摘要

| 项目 | 内容 |
| --- | --- |
| 服务器 | `ubuntu@10.40.13.232`，Ubuntu 22.04.5，80 线程，30GB 内存，/data 约 176GB 可用 |
| GPU | 2 × A100 40GB；GPU0 长期被其他任务占用，**本项目统一使用 GPU1：A100-PCIE-40GB** |
| 推理服务 | Ollama 0.40.25（`/data/deeplearning_hw/ollama/dist/bin/ollama`，启动脚本 `/data/deeplearning_hw/scripts/start_ollama.sh`，日志 `/data/deeplearning_hw/logs/ollama.log`） |
| 已安装模型 | `qwen3:8b`（5.23GB）、`deepseek-r1:14b`（8.99GB）、`qwen3-vl:8b`（6.19GB）、`bge-m3`（1.16GB）、`nomic-embed-text`（0.27GB） |
| Python 环境 | `/data/deeplearning_hw/venv/bin/python`（Python 3.12.9，torch 2.6.0+cu124，transformers 4.52.4，gradio 6.34.0，requests，pypdf，python-docx） |
| 代码目录 | `/data/deeplearning_hw/projects/assignment{1_transformer,2_llm_chat,3_multimodal,4_rag_agent}` |

## 5. 验证结果速览

- **作业 1**：`results/summary.json` —— 测试集 BLEU greedy **24.68** / beam4 **25.27**，最佳验证 BLEU **25.05**（epoch 56）；训练曲线、注意力/over-smoothing 分析图、6 句翻译示例与 BLEU 交叉校验见 `assignment1_transformer/results/`。
- **作业 2**：`results/test_transcript.md`、`results/benchmark.json`、`results/final_smoke.txt` —— 两模型真实问答与性能对比；应用 `http://127.0.0.1:7860/` 返回 HTTP 200，日志无 Traceback。
- **作业 3**：`results/test_outputs.md`、`results/raw_results.json`、`results/prompt_ablation.md` —— 7 组 9 轮真实测试全部通过，平均 7.78 s/轮、tokens/s 123.9、显存 6.74GB；应用 `http://127.0.0.1:7861/` 返回 HTTP 200，日志无 Traceback。
- **作业 4**：`results/test_cases.md`、`results/compare.md`、`results/retrieval_compare.md`、`results/build_index.log` —— 7 份文档 / 57 块 / 1024 维索引，7 个测试用例 32/32 核对通过（含计算器调用、多跳、拒答），RAG 开/关与向量/BM25/混合检索对比；应用 `http://127.0.0.1:7862/` 返回 HTTP 200，日志无 Traceback。

## 6. 备注

- 三个 Web 界面截图未包含在报告中（报告均留有「运行截图」说明/占位）；按第 3 节建立隧道后打开对应端口即可截图补充。界面现为统一的瑞士国际主义风格（2026-12-22 重构），`demo_video/四个作业演示.mp4` 中保留了三个界面的真实操作录屏。
- 各作业的详细原理、实现、实测数据与局限性分析见各自目录的 `实验报告.md`；启动/接口说明见各自 `README.md`。
