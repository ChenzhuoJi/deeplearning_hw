# 四个作业演示视频（瑞士国际主义风格 · 真实运行录屏 + 实测结果）

## 成品

- **`四个作业演示.mp4`** —— 1920×1080 / 30fps / H.264 + AAC ｜时长 **3 分 11 秒**（191.0 s）｜ **MiniMax Speech 中文配音**（音色 `Chinese (Mandarin)_Radio_Host` 电台男主播）+ 同步中文字幕
- **`讲稿与分镜.md`** —— 9 个镜头的逐字旁白与素材说明（由 `build_demo_video.py` 自动生成）

## 画面风格（瑞士国际主义 / Swiss International Style）

- 纸色底 `#F1EEE7`、黑字 `#111111`、单一红色强调 `#E1251B`、白 `#FFFFFF`；**无渐变、无阴影、无圆角、无胶囊标签、无装饰 emoji**。
- 大字号排版：镜头顶栏为红色编号 `02…08` + 粗体大标题；字幕为**通栏黑带 + 顶部 4px 红线**，白字大字、左对齐（避免标点出现在行首）；片头/片尾为纸色底的超大标题 + 发丝线编号列表。
- 内容区为 1440×810 直角细黑框（16:9）：三个 Gradio 应用的真实录屏与作业 1 终端录屏直接铺满；训练曲线 / 注意力图居中留白。
- 三个 Web 应用（作业2/3/4）的界面本身也已用同一套设计重构：`app.py` 内嵌 CSS 定义统一变量与组件样式（直角、发丝线、黑底反白用户消息、大字数据条统计、无说明小字）。

## 视频内容（9 个镜头）

| # | 镜头 | 素材来源（全部真实） | 时长 |
| --- | --- | --- | --- |
| 01 | 片头 | 纸色底大字标题 + 01–04 编号列表 | 13.5 s |
| 02 | 作业 1 · 真实终端录屏 | **服务器伪终端（PTY）里的真实 bash 会话**：逐字符输入 `cd` → 两次 `python translate.py --beam 4` → `grep results/summary.json`，原样记录输出与真实时间戳（asciicast v2），用 asciinema-player 无头回放并录屏；不压缩等待、不重排 | 29.8 s |
| 03 | 作业 1 · 训练曲线 | `assignment1_transformer/results/training_curve.png`（真实输出） | 19.3 s |
| 04 | 作业 1 · 注意力与表示分析 | `assignment1_transformer/results/attention_heatmap.png`（真实输出） | 17.4 s |
| 05 | 作业 2 · Qwen3-8B 聊天 | 无头 Chrome 真实操作 `http://127.0.0.1:7860`：输入问题 → 流式回答 → 下方大字数据条显示耗时 / 首 token 延迟 / 生成速度等 | 19.1 s |
| 06 | 作业 2 · DeepSeek-R1-14B 鸡兔同笼 | 真实操作：切换模型 → 提问 → 完整方程解法 → 展开「思考过程」面板（录屏 1.5 倍速） | 19.7 s |
| 07 | 作业 3 · 多模态 Qwen3-VL | 真实操作 `http://127.0.0.1:7861`：加载咖啡店收据 → OCR 文字提取；换营收图表 → 图表解读（1.6 倍速，末尾定格 2 s 展示最终数据条） | 34.7 s |
| 08 | 作业 4 · 本地文档 RAG 问答 Agent | 真实操作 `http://127.0.0.1:7862`：单跳事实 → 需要计算（调用计算器）→ 切到「引用来源」→ 无关问题拒答（1.25 倍速） | 23.8 s |
| 09 | 片尾 | 交付目录与访问方式 | 13.7 s |

## 配音（TTS）

- **当前：MiniMax Speech**（MiniMax Code 的 `matrix` 连接器 `connector__matrix__batch_text_to_audio` / `get_asset_url`，用本机 MiniMax Code 登录态，无需单独 API key）。
  - 音色 `Chinese (Mandarin)_Radio_Host`（**电台男主播**）：接近真人播客/纪录片旁白的语气，比新闻播报更自然；语速 1.0、emotion=neutral。
  - 合成前需要 **MiniMax Code 桌面端处于打开并登录状态**（连接器通过它的本机 auth broker 取 token）；`build_demo_video.py` 会自动发现 broker 管道与能力文件。
- 备用：`TTS_ENGINE = "edge"` → Microsoft Edge 神经网络语音（`edge-tts`，`zh-CN-YunyangNeural`）；MiniMax 不可用时自动回退。
- 如需换音色：改 `build_demo_video.py` 顶部的 `MINIMAX_VOICE`（可选 327 个音色，如 `Chinese (Mandarin)_Gentleman` 温润男声、`Chinese (Mandarin)_News_Anchor` 新闻女声、`Chinese (Mandarin)_Reliable_Executive` 沉稳高管、`Chinese (Mandarin)_Gentle_Youth` 温润青年）与 `MINIMAX_SPEED` / `MINIMAX_EMOTION`，再执行 `python build_demo_video.py tts all` 重新配音合成即可。

## 制作方式（可复现）

```
demo_video/
├── 四个作业演示.mp4        # 成品视频（约 10.6 MB）
├── 讲稿与分镜.md           # 逐镜头旁白 / 字幕（与视频逐字一致）
├── build_demo_video.py     # 合成脚本：MiniMax Speech（备用 edge-tts）配音 → 瑞士风格模板 → ffmpeg 分段编码 + 拼接
├── capture_a1.py           # 服务器端真实终端会话录制：PTY 启动 bash 并记录输出/时间戳 → raw/a1_terminal.cast
├── record_a1.py            # 用 asciinema-player 在无头 Chrome 回放 cast 并录屏 → raw/videos/a1_terminal.webm
├── record_demo.py          # Playwright（系统 Chrome，headless 无弹窗）真实操作三个 Gradio 应用的录屏脚本
├── player/                 # asciinema-player 3.8.0（离线回放用，Apache-2.0）
└── raw/
    ├── a1_terminal.cast    # 作业1 真实终端会话录制（asciicast v2，130×36，约 25 s）
    ├── a1_terminal.json    # 每条命令的真实开始/结束时间与耗时
    └── record_log.json     # 三个 Web 应用录屏时页面的真实统计（耗时、tokens/s 等）
```

重新生成：

```powershell
cd D:\Desktop\Research\deeplearning_hw\demo_video
python capture_a1.py                       # 在服务器 PTY 里真实执行作业1 命令并录制会话（约 25 s，需 SSH 免密）
python record_a1.py                        # asciinema-player 回放并录屏 → raw/videos/a1_terminal.webm
# 录屏前按镜头预热所需模型（清空其余模型，避免显存争抢）：deepseek / vl / qwen3
python record_demo.py a2_qwen a4           # 需 qwen3:8b + bge-m3 已预热
python record_demo.py a2_r1                # 需 deepseek-r1:14b 已预热
python record_demo.py a3                   # 需 qwen3-vl:8b 已预热
python build_demo_video.py all             # 配音（首次、tts 或 audio 缺失时）+ 合成最终 mp4（并重写 讲稿与分镜.md）
```

> 说明：`record_demo.py` 会把每次录制的镜头记录合并写入 `raw/record_log.json`；分镜头录制是因为不同镜头需要预热不同模型（Ollama 30 分钟空闲会自动卸载模型）。`raw/videos/`、`audio/`、`templates/`、`segs2/` 为可再生的中间产物，已清理。

## 录屏时的真实运行数据（来自 record_log / 页面数据条）

- **作业1 终端会话**（`raw/a1_terminal.cast`，24.8 s）：真实 bash（提示符 `ubuntu@ubuntu-Super-Server`），两次 `translate.py --beam 4` 真实耗时 **7.2 s / 4.2 s**（随 GPU 状态波动；预热充分时约 4.1 s / 4.1 s），输出 `epoch=56 val_bleu=25.05 device=cuda beam=4`、两句德译（`ein mann reitet auf einem pferd am strand .` / `ein kleines mädchen klettert in ein spielhaus aus holz .`）与 `summary.json` 关键字段（`test_bleu_beam4: 25.27`、`num_params_M: 58.15`）。
- **作业2 Qwen3-8B**（录屏 18.7 s）：提问「用一句话说明什么是 Transformer。」→ 流式回答正确；**总耗时 7.33 s**（含首次加载 6.66 s）、首 token 延迟 6.88 s、**60.2 tokens/s**、生成 27 tokens。
- **作业2 DeepSeek-R1-14B**（录屏 29.2 s）：鸡兔同笼 → 思考过程 + 完整方程解法，最终答案 **鸡 23 只、兔 12 只**；**总耗时 14.58 s**（含冷加载 7.64 s）、首 token 延迟 7.78 s、**76.7 tokens/s**、生成 524 tokens；展开思考过程面板可见推理。
- **作业3 Qwen3-VL-8B**（录屏 51.6 s，默认最大生成长度 4096 以避免思考过程挤占正文）：
  - 收据 OCR（`receipt_coffee.png`）：**9.67 s**、首正文延迟 7.56 s、**125.9 tok/s**、思考 1291 字 + 正文 446 字，**单号 / 商品明细 / 合计 ¥86.00 / 支付方式 / 门店信息全部准确**；
  - 图表解读（`chart_revenue.png`）：**16.64 s**、**124.8 tok/s**、正文 946 字，标题、双纵轴、五年营收 12/15/19/24/31 亿元与增长率 25.0%/26.7%/26.3%/29.2% 读出正确并给出趋势结论（含「2021 年未标注故不编造」的说明）。
- **作业4 LocalDocsAgent**（录屏 29.7 s）：
  - 单跳事实：**4.63 s**、工具调用 1 次（`search_documents`）→ 回答 20%、2026-01-15 23:59、功能完整性 40 分，带 2 条引用；
  - 需要计算：**2.62 s**、工具调用 2 次（`search_documents` → `calculator`）→ 25 机时、超出 1 机时、应付 4 元，带 2 条引用；
  - 无关问题：**1.07 s**、工具调用 0 次 → 触发兜底混合检索 → 回答「文档中未找到相关信息。」。

> 为了让演示视频节奏流畅，作业2 的 R1 镜头为 1.5 倍速、作业3 为 1.6 倍速、作业4 为 1.25 倍速（画面上方标题已注明）；作业1 终端录屏为**真实时间**原速播放（约 24.8 s 的会话 + 尾部停顿，共 29.8 s）。
