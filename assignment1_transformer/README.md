# 作业1：从零复现 Transformer（Attention Is All You Need）

> 深度学习上机作业 1 ——「复现 transformer」
> 纯 PyTorch 手写 Encoder-Decoder Transformer（**不使用** `torch.nn.MultiheadAttention` / `torch.nn.Transformer*`），
> 在 Multi30k en-de 翻译任务上完成训练、评估（BLEU）、束搜索解码、注意力可视化与错误分析。

## 1. 复现内容与论文对应关系

| 论文组件 / 公式 | 本文实现位置 |
| --- | --- |
| Scaled Dot-Product Attention：`softmax(QK^T/√d_k)V` | `model.py` → `MultiHeadAttention.forward` |
| Multi-Head Attention（h=8，`d_k=d_v=d_model/h=64`） | `model.py` → `MultiHeadAttention` |
| Position-wise FFN：`max(0, xW1+b1)W2+b2`（d_ff=2048） | `model.py` → `PositionwiseFeedForward` |
| 正弦位置编码 `PE(pos,2i)=sin(pos/10000^(2i/d))` 等 | `model.py` → `PositionalEncoding` |
| Encoder / Decoder（N=6 层，Post-LN：`LayerNorm(x+Dropout(Sublayer(x)))`） | `model.py` → `EncoderLayer` / `DecoderLayer` / `Encoder` / `Decoder` |
| 源端 padding mask、目标端 causal mask + padding mask、交叉注意力 mask | `model.py` → `encode/decode`、`make_src_mask`、`make_tgt_mask` |
| 词嵌入乘 `√d_model`、源/目标共享词表、输出层与目标词嵌入权重绑定（Section 3.4） | `model.py` → `Transformer.__init__/encode/decode` |
| 标签平滑 `ε_ls=0.1` | `train.py` → `CrossEntropyLoss(label_smoothing=0.1)` |
| Adam(`β1=0.9, β2=0.98, ε=1e-9`) + Noam 学习率调度 `lr=d_model^-0.5·min(step^-0.5, step·warmup^-1.5)`，warmup=4000 | `train.py` → `NoamOpt` |
| 贪心解码 / 束搜索（beam=4，长度惩罚 `lp=((5+len)/6)^α, α=0.6`） | `decode.py` → `greedy_decode_batch`、`beam_search_decode_single` |
| 语料级 BLEU（修正 n-gram 精确率 + 简短惩罚，无平滑） | `bleu.py` → `corpus_bleu`（与 sacrebleu 交叉校验一致） |

## 2. 目录结构

```
assignment1_transformer/
├── model.py               # Transformer 全部模块（从零手写）
├── data.py                # Multi30k en-de 下载（hf-mirror）、分词、共享词表、batching
├── decode.py              # 批量贪心解码 + 束搜索（长度惩罚）
├── bleu.py                # 从零实现的语料级 BLEU
├── train.py               # 训练主程序（Noam 调度、标签平滑、bf16 AMP、验证/测试评估、断点续训）
├── translate.py           # 英→德翻译 CLI（贪心/束搜索，支持交互式）
├── visualize_attention.py # 注意力热力图 + 编码器逐层表示相似度分析
├── plot_curves.py         # 训练曲线（loss / BLEU / lr）
├── run_train.sh           # 服务器训练启动脚本（固定 GPU1）
├── requirements.txt
├── checkpoints/best.pt    # 最佳模型（按验证集 BLEU 选择，epoch 56，约 243MB）
├── results/
│   ├── training_curve.png     # 训练曲线
│   ├── attention_heatmap.png  # 注意力可视化 + over-smoothing 分析
│   ├── collapse_stats.txt     # 注意力熵、逐层余弦相似度数值
│   ├── train_log.csv / train.log / train_stdout.log
│   ├── test_examples.json     # 测试集前 20 句：原文/参考/贪心/束搜索译文
│   ├── translate_demo.txt     # 6 句翻译示例（beam=4）
│   ├── bleu_check.txt         # 与 sacrebleu 的交叉校验
│   └── summary.json           # 最终指标汇总
├── README.md
└── 实验报告.md
```

## 3. 快速开始

### 3.1 环境

- 服务器（训练）：`10.40.13.232`，GPU1（A100-PCIE-40GB），`/data/deeplearning_hw/venv/bin/python`（Python 3.12 + PyTorch 2.6.0+cu124）。
- 本机（可选 CPU 推理）：Python + `pip install -r requirements.txt`（只需 `torch`、`numpy`、`matplotlib`，可选 `sacrebleu`；`transformers` 库**不需要**）。

```bash
pip install -r requirements.txt
```

### 3.2 训练（服务器）

```bash
# 上传代码到服务器
scp -o BatchMode=yes -r assignment1_transformer\* ubuntu@10.40.13.232:/data/deeplearning_hw/projects/assignment1_transformer/
# 在服务器上运行（tmux 常驻；脚本默认 CUDA_VISIBLE_DEVICES=1）
cd /data/deeplearning_hw/projects/assignment1_transformer
./run_train.sh --epochs 60
# 断点续训：./run_train.sh --epochs 60 --resume checkpoints/last.pt
```

默认超参（论文 base 配置）：`--batch_size 128 --d_model 512 --n_layers 6 --n_heads 8 --d_ff 2048 --dropout 0.1 --label_smoothing 0.1 --warmup 4000 --epochs 60`。
数据集首次运行自动从 hf-mirror 下载 `bentrevett/multi30k`（train/val/test.jsonl，约 4.8MB）并缓存编码结果到 `data/cache.pkl`。

### 3.3 评估、翻译与可视化

```bash
# 训练结束会自动在测试集上评估最佳模型（贪心 + beam=4）
# 单句翻译（beam=4）：
python translate.py --ckpt checkpoints/best.pt --text "A man is riding a horse on the beach." --beam 4
# 交互式翻译：
python translate.py --ckpt checkpoints/best.pt
# 可视化（训练曲线 / 注意力 + 表示分析）：
python plot_curves.py
python visualize_attention.py --ckpt checkpoints/best.pt --text "A man is riding a horse on the beach."
```

本机没有 GPU 也可以运行 `translate.py`（自动使用 CPU，`--beam 2` 单句约 20 秒）。

## 4. 复现结果摘要

| 指标 | 数值 |
| --- | --- |
| 数据集 | Multi30k en→de：train 28,998 / val 1,014 / test 1,000 句，共享词表 13,668（min_freq=2），平均长度 15.08 / 14.59 tokens |
| 模型参数量 | 58.15M（`d_model=512, N=6, h=8, d_ff=2048`，目标词嵌入与输出层权重绑定） |
| 训练 | 60 epochs，13,620 步，约 37 分钟（A100-PCIE-40GB，bf16 混合精度），batch=128 句 |
| 最佳验证 BLEU（贪心） | **25.05**（epoch 56） |
| 测试集 BLEU（贪心 / beam=4, α=0.6） | **24.68 / 25.27** |
| 测试集 loss（label smoothing 0.1） | 3.4661 |
| BLEU 实现校验 | 与 sacrebleu（`tokenize='none', smooth_method='none'`）在构造样例上完全一致（61.8755 vs 61.8755）；前 20 条测试样本均为 0.0 |

> 详细分析见 [`实验报告.md`](./实验报告.md)：训练曲线、翻译样例、注意力可视化，以及两个重要发现——
> ① 初始化时误将 LayerNorm 的 weight 置零导致模型坍缩到 unigram（已修复，修复前 loss 停在 6.20、BLEU=0）；
> ② 训练后的编码器存在明显的 over-smoothing（token 表示逐层趋同，第 4 层后两两余弦相似度 >0.998），
> 导致解码器交叉注意力接近均匀分布（熵 = ln Ls），模型主要依赖句级汇总向量 + 目标端语言模型，这也是 BLEU 停留在 ~25 的原因与后续改进方向。

## 5. 与原始论文的差异

| 项目 | 原论文（base） | 本复现 |
| --- | --- | --- |
| 数据 | WMT14 en-de（约 450 万句对） | Multi30k en-de（约 2.9 万句对，小规模、单卡可复现） |
| 分词 | BPE 约 37k 共享词表（源/目标共享） | 规则词级分词 + 共享词表 13,668（min_freq=2） |
| 批大小 | 约 25,000 源/目标 token × 8 GPU | 128 句/批（约 1,900 token/批），单卡 |
| 训练步数 | 100,000 步 | 60 epochs = 13,620 步（warmup 4000 步仍按论文公式） |
| 精度 | fp32 | bf16 自动混合精度（A100） |
| 权重共享 | 源/目标嵌入 + 输出层三者共享 | 目标词嵌入与输出层共享（src 嵌入独立，词表相同） |
| 测试 BLEU | 27.3（WMT14 newstest2014） | **25.27**（Multi30k test，beam=4；不同数据集，不可直接比较数值） |

## 6. 常见问题

- **没有 GPU**：代码自动回退 CPU（`translate.py` 可用，`train.py` 也能跑但很慢）。
- **下载数据失败**：可设置 `HF_ENDPOINT=https://hf-mirror.com`（默认）或手动放置 `data/multi30k/{train,val,test}.jsonl`。
- **续训报 KeyError**：`last.pt` 不保存优化器状态，`train.py` 已在缺少 `optimizer` 时用全新 Adam 状态从 `step_num` 继续 Noam 调度。
- **复现随机性**：已固定 `--seed 42`，但 GPU 浮点运算非确定性可能造成小幅波动。
