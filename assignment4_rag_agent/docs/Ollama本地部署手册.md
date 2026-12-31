# Ollama 本地部署手册（实验室服务器 10.40.13.232）

> 本手册记录深度学习上机课程共享推理服务器的 Ollama 部署信息与常用命令，供作业2、作业3、作业4 共用。

## 一、服务器与硬件信息

- 主机名：ubuntu-Super-Server，内网地址 **10.40.13.232**，登录用户 `ubuntu`（已配置 SSH 免密）；
- GPU：2 块 NVIDIA A100 40GB。其中 **GPU0 由管理员保留并被其他任务占用，任何同学不得使用或干扰 GPU0**；Ollama 固定绑定在 **GPU1（A100-PCIE-40GB，显存 40GB）** 上；
- GPU1 当前空闲显存约 40GB，一次性可同时驻留一个对话模型（qwen3:8b）和一个向量模型（bge-m3）；
- 系统盘 `/` 仅剩约 4GB，**所有模型、项目、日志、缓存都必须放在 `/data/deeplearning_hw/` 下**，禁止向 `/tmp` 或 home 目录写入大文件；
- 数据盘 `/data` 剩余约 190GB，模型目录为 `/data/deeplearning_hw/ollama_models`。

## 二、Ollama 服务信息

- 版本：Ollama **0.40.25**；
- 服务地址：服务器本机 `http://127.0.0.1:11434`；
- 日志文件：`/data/deeplearning_hw/logs/ollama.log`；
- **服务由管理员统一维护，请勿停止或重启 Ollama 进程**；拉取模型请使用 `tmux` 会话 `pulls` 中的统一任务，不要重复 `ollama pull`。

### 已准备的模型

| 模型 | 用途 | 磁盘占用 | 说明 |
| --- | --- | --- | --- |
| `qwen3:8b` | 对话 / Agent 主模型 | 约 5.2 GB（实测 5.23 GB） | 8.2B 参数，Q4_K_M 量化，支持工具调用；请求时建议带 `"think": false` 关闭思考模式 |
| `deepseek-r1:14b` | 推理对比模型 | 约 9.0 GB（实测 8.99 GB） | 14.8B 参数，Q4_K_M 量化，擅长数学与推理，速度较慢 |
| `qwen3-vl:8b` | 视觉语言模型 | 约 6.2 GB（实测 6.19 GB） | 8.2B 参数，Q4_K_M 量化，支持图片理解，用于作业3 |
| `bge-m3` | 中文向量模型（首选） | 约 1.16 GB | 566.70M 参数，F16，1024 维，多语言，通过 `/api/embed` 调用 |
| `nomic-embed-text` | 英文/备用向量模型 | 约 0.27 GB（274 MB） | 137M 参数，F16，768 维，速度很快，当 bge-m3 尚未就绪或加载失败时作为回退 |

> 注意：不同模型的向量维度不同（bge-m3 为 1024 维，nomic-embed-text 为 768 维），切换向量模型后必须重建索引。

## 三、端口分配与 SSH 隧道

| 端口 | 用途 | 绑定地址 |
| --- | --- | --- |
| 11434 | Ollama HTTP API | 127.0.0.1 |
| 7860 | 作业2 Gradio 聊天界面 | 127.0.0.1 |
| 7861 | 作业3 多模态界面 | 127.0.0.1 |
| 7862 | 作业4 本地文档问答 Agent 界面 | 127.0.0.1 |

Gradio 服务必须设置 `server_name="127.0.0.1"`，不允许直接监听 0.0.0.0。在 Windows 本机通过 SSH 隧道访问：

```powershell
ssh -N -L 11434:127.0.0.1:11434 -L 7862:127.0.0.1:7862 ubuntu@10.40.13.232
```

隧道建立后，在 Windows 浏览器打开 `http://127.0.0.1:7862/` 即可，同时可直接请求 `http://127.0.0.1:11434/api/tags`。

## 四、常用命令

```bash
# 查看模型列表与运行状态
curl -s http://127.0.0.1:11434/api/tags
curl -s http://127.0.0.1:11434/api/ps

# 对话（qwen3:8b 关闭思考模式，适合 Agent 工具调用）
curl -s http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen3:8b",
  "messages": [{"role": "user", "content": "你好"}],
  "stream": false,
  "think": false
}'

# 向量化（bge-m3 返回 1024 维向量）
curl -s http://127.0.0.1:11434/api/embed -d '{
  "model": "bge-m3",
  "input": ["本地文档问答", "向量检索"]
}'
```

返回结果中，`/api/chat` 的 `message.content` 为回答，`message.tool_calls` 为工具调用列表，`eval_count` 与 `eval_duration` 可用于计算生成速度（tokens/s = eval_count ÷ eval_duration × 10⁹）。`/api/embed` 的 `embeddings` 字段是与输入顺序对应的向量列表。

## 五、项目与日志目录规范

- 课程项目目录：`/data/deeplearning_hw/projects/assignment4_rag_agent/`（作业4），作业2、作业3 分别使用 `assignment2_llm_chat` 与 `assignment3_multimodal`；
- Python 环境：`/data/deeplearning_hw/venv/bin/python`（已安装 gradio、requests、pypdf、python-docx、numpy、matplotlib）；
- 后台常驻使用 tmux：每个作业独占一个会话（作业2 为 `a2`、作业3 为 `a3`、作业4 为 `a4`），不要操作他人的 tmux 会话；
- 启动示例：`tmux new-session -d -s a4 'cd /data/deeplearning_hw/projects/assignment4_rag_agent && /data/deeplearning_hw/venv/bin/python app.py > /data/deeplearning_hw/logs/a4.log 2>&1'`。

## 六、排错提示

1. 接口返回 `model ... not found`：说明模型尚未拉取完成，用 `/api/tags` 确认；
2. 首次请求某个模型耗时较长，是 Ollama 正在把权重加载进 GPU1 显存，属正常现象；后续请求会复用已加载模型；
3. 若 qwen3:8b 返回内容为空但 `thinking` 字段很长，请检查请求体是否包含 `"think": false`；
4. 端口 7862 无法访问时，先检查服务器上 tmux 会话 `a4` 与日志 `/data/deeplearning_hw/logs/a4.log`，再检查 Windows 侧 SSH 隧道是否存活。
