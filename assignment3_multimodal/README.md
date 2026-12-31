# 作业3：多模态大模型本地部署（Qwen3-VL-8B + Ollama + Gradio）

> 深度学习上机作业 3 ——「多模态大模型，最好本地部署」
>
> **界面风格**：Web 界面（及演示视频）采用统一的**瑞士国际主义（Swiss International Style）**设计——纸色底 `#F1EEE7`、黑字、单一红色 `#E1251B` 强调、直角无圆角、发丝线分隔、大字号编号标题；去掉装饰性徽章/渐变/阴影与说明小字，统计信息以大字数据条呈现。

## 1. 项目简介

本项目在实验室服务器（NVIDIA A100 40GB）上通过 **Ollama 本地部署** 多模态大模型 **Qwen3-VL-8B**（GGUF 量化版，约 6.2GB），
并实现一个中文 Gradio 多模态交互界面，支持：

- 🖼️ **图片上传**：主图 + 可选第二张图（多图对比）
- ⚡ **快捷任务**：图像描述 / OCR 文字提取 / 视觉问答 / 图表解读 / 多图对比（一键填入提示词，可再修改）
- 💬 **多轮图文对话**：流式输出；历史消息里出现过的图片在后续追问时会一并传入模型
- 🧠 **思考过程展示**：可开关 Qwen3-VL 的 Thinking 模式，思考内容单独显示在折叠面板中
- 📊 **性能统计**：总耗时、首 token 延迟、首正文 token 延迟、解码速度（tokens/s）、prompt/生成 tokens、思考/正文字数等
- 🗂️ **示例图片**：内置 4 张测试样例（两张中文小票、一张双轴图表、一张 3D 壁纸场景），一键加载

所有推理都在服务器本地完成（Ollama 服务 + 模型文件都在内网服务器上，不调用任何云端 API）；
本机 Windows 仅通过 SSH 隧道访问 Web 界面。

## 2. 为什么选 Qwen3-VL-8B

| 维度 | 说明 |
| --- | --- |
| 模型类型 | 视觉语言模型（VLM）：ViT 视觉编码器 + 视觉-语言投影层（projector）+ Qwen3 语言模型解码器 |
| 规模 | 8B 级别，Q4 量化后约 6.2GB（模型 5.0GB + 视觉投影层 1.16GB），单张 A100 40GB 轻松加载 |
| 中文能力 | 中文 OCR、图表理解、中文视觉问答表现好，支持长上下文与思考模式 |
| 部署方式 | Ollama 原生支持视觉输入：`/api/chat` 的 user 消息附带 `images: [base64, ...]` 字段 |
| 备选 | Qwen2.5-VL、Gemma 3 等多模态模型也可用同一套代码/接口切换（界面会自动列出带 `vision` 能力的模型） |

## 3. 系统架构

```
┌──────────────────────────── 本机 Windows ────────────────────────────┐
│  浏览器  http://127.0.0.1:7861                                       │
│     │  (SSH 隧道: ssh -N -L 11434:127.0.0.1:11434 -L 7861:... )      │
└─────┼────────────────────────────────────────────────────────────────┘
      ▼
┌──────────────────────── 服务器 10.40.13.232 (GPU1: A100 40GB) ────────────────────────┐
│  Gradio 应用 app.py (127.0.0.1:7861)                                                 │
│   ├─ 图片预处理：PIL 打开 → 转 RGB → 长边≤1280 等比缩放 → JPEG(q=88) → base64        │
│   ├─ 会话状态：state = [{role, content, images:[路径]}, ...]（多轮历史含历史图片路径） │
│   ├─ ollama_vl.py：POST http://127.0.0.1:11434/api/chat  {"stream": true, ...}      │
│   │      └ 逐行解析 NDJSON → 拆分 message.thinking / <think> 标签 → 累积 thinking/content │
│   └─ 渲染：Chatbot 消息（图片+文本）、思考过程 Markdown、性能数据条                  │
│                                                                                       │
│  Ollama 0.40.25 (127.0.0.1:11434, CUDA_VISIBLE_DEVICES=1)                             │
│   └─ qwen3-vl:8b  (model 5.0GB + projector 1.16GB, 推理引擎 llama.cpp CUDA)          │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

**多模态推理流程**：图片 →（PIL 预处理）→ base64 → Ollama `/api/chat` → 视觉编码器输出图像 token 嵌入，经 projector 映射到语言模型嵌入空间，与文字 prompt 一起送入 Qwen3 解码器 → 流式返回 token → 前端增量渲染。

## 4. 目录结构

```
assignment3_multimodal/
├── app.py               # Gradio 6 交互界面（端口 7861）
├── ollama_vl.py         # Ollama /api/chat 流式封装：图像编码、思考拆分、统计
├── cli_vl.py            # 命令行测试工具（支持多图、多轮追问、思考开关、JSON 输出）
├── test_vl.py           # 完整实测脚本（7 组测试，自动写出 results/）
├── run.sh               # 服务器启动管理脚本（start/stop/restart/status/logs/fg）
├── samples/             # 4 张测试样例图 + 生成脚本 make_samples.py
│   ├── receipt_coffee.png    # 校园咖啡店收据（中文+数字+英文）
│   ├── receipt_fruit.png     # 鲜果时光水果店小票
│   ├── chart_revenue.png     # 星辰科技 2021–2025 营收与同比增长率（柱状+折线双轴）
│   ├── scene_wallpaper.jpg   # 抽象蓝色 3D 壁纸场景
│   └── make_samples.py       # 样例图生成脚本
├── results/             # 实测结果（测试记录、原始 JSON、模型信息、运行截图）
├── README.md
└── 实验报告.md
```

## 5. 部署与运行

### 5.1 服务器端（已部署完成）

```bash
# 1) 确认 Ollama 服务运行（已由 remote/start_ollama.sh 启动，绑定 GPU1）
curl -s http://127.0.0.1:11434/api/version        # {"version":"0.40.25"}
# 2) 模型：qwen3-vl:8b（6.2GB）等见 /api/tags
# 3) 启动应用（tmux 会话 a3，监听 127.0.0.1:7861）
cd /data/deeplearning_hw/projects/assignment3_multimodal
./run.sh start          # 或前台运行：./run.sh fg
./run.sh status         # 查看 HTTP 状态
```

### 5.2 本机访问（SSH 隧道）

```powershell
# 任选其一：
powershell -ExecutionPolicy Bypass -File ..\scripts\connect.ps1 -Background
ssh -N -L 11434:127.0.0.1:11434 -L 7861:127.0.0.1:7861 ubuntu@10.40.13.232
```

然后浏览器打开 **http://127.0.0.1:7861**。

### 5.3 命令行用法（服务器上）

```bash
PY=/data/deeplearning_hw/venv/bin/python
# 单图 OCR
$PY cli_vl.py --image samples/receipt_coffee.png \
    --prompt "请提取图片中的全部文字，保持原有结构。" --think off
# 多轮追问（第二、三轮不重新上传图片，历史图片随上下文发送）
$PY cli_vl.py --image samples/receipt_coffee.png \
    --prompt "请识别这张消费收据。" --followup "其中购买数量最多的商品是什么？"
# 多图对比
$PY cli_vl.py --image samples/receipt_coffee.png --image samples/receipt_fruit.png \
    --prompt "请对比这两张小票的异同。" --json-out results/compare.json
# 一键跑完全部 7 组测试，生成 results/
$PY test_vl.py
```

## 6. 界面功能说明

| 区域 | 内容 |
| --- | --- |
| 左侧 · 图片 | 主图上传框（点击/拖入/粘贴）、第二张图（多图对比用）、示例图片下拉框 |
| 左侧 · 快捷任务 | 自由提问 / 图像描述 / OCR 文字提取 / 视觉问答 / 图表解读 / 多图对比，选择后自动填入提示词 |
| 左侧 · 高级设置 | 视觉模型下拉框（自动检测 `capabilities` 含 `vision` 的模型）、思考模式开关、Temperature、最大生成长度、系统提示词、刷新模型列表 |
| 右侧 · 对话区 | 流式回答、用户消息内嵌图片缩略图、多轮上下文 |
| 右侧 · 思考过程 | 折叠面板，展示 `message.thinking` 或 `<think>...</think>` 内容 |
| 右侧 · 性能统计 | 总耗时、首 token 延迟、首正文延迟、解码速度 tokens/s、生成/prompt tokens、思考/正文字数、模型加载耗时等 |

## 7. 测试样例说明

| 样例 | 尺寸 | 内容要点（可用于核对模型回答） |
| --- | --- | --- |
| `receipt_coffee.png` | 900×1100 | 校园咖啡店消费收据：单号 NO.20261221-0387，日期 2026-12-21 14:35，收银员王小明；美式咖啡（中杯）×2＝36.00，抹茶拿铁 ×1＝28.00，芝士蛋糕 ×1＝22.00，合计 ￥86.00，微信支付，地址北京市海淀区中关村大街1号，电话 010-88886666 |
| `receipt_fruit.png` | 900×1100 | 鲜果时光水果店小票：单号 NO.20261221-0152，日期 2026-12-21 16:20，会员卡号 8812 3456 7890；赣南脐橙 2.5kg×12.80＝32.00，红富士苹果 1.5kg×15.00＝22.50，香蕉 1.0kg×9.00＝9.00，合计 ￥63.50，支付宝 |
| `chart_revenue.png` | 约 1000×800 | 星辰科技 2021–2025 年营业收入与同比增长率：营收 12 / 15 / 19 / 24 / 31 亿元；同比增长率 —/25.0%/26.7%/26.3%/29.2%；2021→2025 营收增幅 (31-12)/12 ≈ 158.3% |
| `scene_wallpaper.jpg` | 1024×640 | Windows 11 风格抽象 3D 蓝色褶皱/花瓣状造型，浅蓝渐变背景，无文字 |

## 8. 复现测试与实验结果

见 [`实验报告.md`](./实验报告.md) 与 `results/` 目录：
- `results/raw_results.json`：全部测试的原始输出、思考文本、耗时、token 统计
- `results/test_outputs.md`：可读版真实测试记录
- `results/model_info.json`：模型能力、量化方式、显存占用（`/api/ps`）
- `results/screenshots/`：运行界面截图

## 9. 常见问题

| 现象 | 处理 |
| --- | --- |
| 页面打不开 | 确认 SSH 隧道已启动且端口 7861 已映射（`scripts/connect.ps1 -Background`） |
| 提示 Ollama 未连接 | 服务器上执行 `/data/deeplearning_hw/scripts/start_ollama.sh`；检查 `/data/deeplearning_hw/logs/ollama.log` |
| 下拉框里没有视觉模型 | 点击「🔄 刷新模型列表」；确认已完成 `ollama pull qwen3-vl:8b` |
| OCR 慢/超时 | 长边超过 1280 的图会自动缩放压缩；可适当减小 Temperature 到 0.1 并保持思考模式关闭 |
| 开启思考模式后回答为空/被截断 | 增大「最大生成长度」（思考过程也计入生成 tokens）或关闭思考模式 |
