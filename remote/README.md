# 远程计算资源与部署说明（remote/）

四个作业的全部模型推理与训练都在实验室服务器上完成，本机 Windows 只负责写代码、通过 SSH 隧道访问 Web 界面。

## 1. 服务器信息

| 项目 | 内容 |
| --- | --- |
| 主机 | `ubuntu@10.40.13.232`（内网，SSH 免密） |
| GPU | 2 × NVIDIA A100 40GB（GPU0 常被其他训练占用，本项目统一使用 **GPU1：A100-PCIE-40GB**） |
| CPU / 内存 | 80 线程 / 30GB RAM |
| 数据盘 | `/data`（约 200GB 可用）；根分区 `/` 仅剩约 4GB，所有文件放 `/data` |
| 系统 | Ubuntu 22.04.5 LTS，glibc 2.35 |
| 外网 | 可访问 hf-mirror / ModelScope / Ollama Registry / PyPI 清华源 / download.pytorch.org；GitHub 被阻断 |

## 2. 服务器目录结构（`/data/deeplearning_hw/`）

```
/data/deeplearning_hw/
├── ollama/
│   ├── dist/                  # Ollama 0.40.25 解压目录（bin/ollama + lib/ollama）
│   └── ollama-linux-amd64.tar.zst
├── ollama_models/             # OLLAMA_MODELS：qwen3:8b / deepseek-r1:14b / qwen3-vl:8b / bge-m3 / nomic-embed-text
├── venv/                      # 独立 Python 虚拟环境（python 3.12，torch 2.6.0+cu124、transformers、gradio 6.34 等）
├── scripts/start_ollama.sh    # 启动 Ollama 服务（绑定 GPU1、127.0.0.1:11434）
├── logs/                      # ollama.log、a2.log、a3.log、a4.log、模型拉取日志
└── projects/
    ├── assignment1_transformer/   # 作业1：从零复现 Transformer（训练 + 评估 + 可视化）
    ├── assignment2_llm_chat/      # 作业2：本地 LLM 聊天窗（Gradio，端口 7860）
    ├── assignment3_multimodal/    # 作业3：多模态大模型 Qwen3-VL（Gradio，端口 7861）
    └── assignment4_rag_agent/     # 作业4：本地文档 RAG 问答 Agent（Gradio，端口 7862）
```

## 3. 部署过程（可复现步骤）

1. **Ollama 安装**（服务器无法访问 GitHub，改为在本机通过代理下载官方 release，再 scp 上传）：
   ```bash
   # 本机下载（Clash 代理 127.0.0.1:7897）：
   curl.exe -x http://127.0.0.1:7897 -sL -o ollama-linux-amd64.tar.zst \
     https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-linux-amd64.tar.zst
   scp ollama-linux-amd64.tar.zst ubuntu@10.40.13.232:/data/deeplearning_hw/ollama/
   # 服务器解压：
   tar --use-compress-program=zstd -xf ollama-linux-amd64.tar.zst -C /data/deeplearning_hw/ollama/dist
   ```
2. **启动服务**：`/data/deeplearning_hw/scripts/start_ollama.sh`（即 `remote/start_ollama.sh`），
   环境变量：`OLLAMA_MODELS=/data/deeplearning_hw/ollama_models`、`CUDA_VISIBLE_DEVICES=1`、`OLLAMA_HOST=127.0.0.1:11434`。
   日志显示识别到 `CUDA0: NVIDIA A100-PCIE-40GB total=39.4GiB`。
3. **拉取模型**：`ollama pull qwen3:8b`、`deepseek-r1:14b`、`qwen3-vl:8b`、`bge-m3`、`nomic-embed-text`。
4. **Python 环境**：服务器已有 conda 环境 `vllm`（python 3.12.9 + torch 2.6.0+cu124 + transformers 4.52.4），
   在其之上建立隔离虚拟环境：
   ```bash
   ~/anaconda3/envs/vllm/bin/python -m venv --system-site-packages /data/deeplearning_hw/venv
   /data/deeplearning_hw/venv/bin/pip install gradio requests pypdf python-docx
   ```
5. **本机访问方式**：服务器端口只监听 `127.0.0.1`，在本机运行
   `powershell -ExecutionPolicy Bypass -File scripts\connect.ps1`（或 `-Background`）建立 SSH 隧道，
   随后浏览器访问 `http://127.0.0.1:7860`（作业2）、`7861`（作业3）、`7862`（作业4）。

## 4. 本机→服务器同步约定

- 交付源码保存在本机工作区 `D:\Desktop\Research\deeplearning_hw\assignmentX_*`；
  上传：`scp -o BatchMode=yes -r <本地目录>\* ubuntu@10.40.13.232:/data/deeplearning_hw/projects/<目录>/`。
- 服务器运行结果（日志、图表、测试记录）再拷贝回本机 `results/`。
