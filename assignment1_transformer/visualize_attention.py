"""可视化注意力权重与编码器表示分析。

生成 results/attention_heatmap.png（三个子图）：
  1) 编码器自注意力（自动挑选最"尖锐"的层/头）：可以看到局部关注模式；
  2) 解码器交叉注意力（最后一层，8 头平均）：本模型训练后接近均匀分布（约 1/Ls）；
  3) 编码器逐层 token 表示的两两余弦相似度：展示层数加深后 token 表示趋同（over-smoothing），
     这正是交叉注意力接近均匀、BLEU 受限的原因（详见实验报告"问题分析"）。
同时把数值统计保存到 results/collapse_stats.txt。
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import PAD_IDX, tokenize
from translate import load_checkpoint, translate


def _mean_pairwise_cos(t: torch.Tensor) -> float:
    """t: (L, D) -> 不同位置两两余弦相似度均值。"""
    v = t.detach().float().cpu()
    cos = F.cosine_similarity(v[:, None, :], v[None, :, :], dim=-1)
    L = v.size(0)
    mask = ~torch.eye(L, dtype=torch.bool)
    return float(cos[mask].mean().item())


def _entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--text", type=str, default="A man is riding a horse on the beach.")
    ap.add_argument("--out", type=str, default="results/attention_heatmap.png")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, _ = load_checkpoint(args.ckpt, device)

    src_tokens = ["<bos>"] + tokenize(args.text) + ["<eos>"]
    src_ids = vocab.encode(tokenize(args.text))
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_pad = src == PAD_IDX

    translation, _ = translate(model, vocab, args.text, device, beam=4)
    tgt_tokens = ["<bos>"] + translation.split()
    tgt_in = torch.tensor([[vocab.stoi.get(t, 0) for t in tgt_tokens]], dtype=torch.long, device=device)

    # 用 hook 收集编码器每一层的输出（用于表示相似度分析）
    layer_outputs = []
    hooks = [layer.register_forward_hook(lambda m, i, o: layer_outputs.append(o[0].detach())) for layer in model.encoder.layers]

    model.eval()
    with torch.no_grad():
        mem, enc_attns = model.encode(src, src_pad, return_attn=True)
        _, dec_attns = model.decode(tgt_in, mem, tgt_key_padding_mask=None, src_key_padding_mask=src_pad, return_attn=True)
    for h in hooks:
        h.remove()

    # ---------- 1) 选编码器中最尖锐的注意力头（层 0~2 中平均熵最小） ----------
    best = None
    for li in range(min(3, len(enc_attns))):
        a = enc_attns[li][0].float().cpu().numpy()  # (h, L, L)
        for hi in range(a.shape[0]):
            ent = _entropy(a[hi])
            if best is None or ent < best[0]:
                best = (ent, li, hi, a[hi])
    enc_ent, enc_li, enc_hi, enc_map = best

    # ---------- 2) 解码器交叉注意力（最后一层，头平均） ----------
    cross_all = dec_attns["cross"][-1][0].float().cpu().numpy()  # (h, Lt, Ls)
    cross_mean = cross_all.mean(axis=0)
    cross_entropy = _entropy(cross_all)

    # ---------- 3) 编码器逐层表示的 token 间平均余弦相似度 ----------
    with torch.no_grad():
        x_in = model.pos_encoder(model.src_embed(src) * model.scale)  # eval 模式下 pos_encoder 的 dropout 为恒等
    sims = [_mean_pairwise_cos(x_in[0])]
    for out in layer_outputs:
        sims.append(_mean_pairwise_cos(out[0]))
    sims.append(_mean_pairwise_cos(mem[0]))
    layer_labels = ["input"] + [f"L{i + 1}" for i in range(len(layer_outputs))] + ["final"]

    # ---------- 绘图 ----------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig = plt.figure(figsize=(19, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(enc_map, cmap="viridis", aspect="auto", vmin=0)
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(src_tokens)))
    ax.set_yticklabels(src_tokens, fontsize=9)
    ax.set_title(f"Encoder self-attention (layer {enc_li + 1}, head {enc_hi + 1}, entropy={enc_ent:.2f})", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = fig.add_subplot(gs[0, 1])
    labels = ["<bos>"] + translation.split()
    im = ax.imshow(cross_mean, cmap="magma", aspect="auto", vmin=0, vmax=max(0.2, float(cross_mean.max())))
    ax.set_xticks(range(len(src_tokens)))
    ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_title(
        f"Decoder cross-attention (last layer, avg 8 heads)\nnear-uniform: max={cross_mean.max():.3f}, 1/Ls={1 / len(src_tokens):.3f}, entropy={cross_entropy:.2f}",
        fontsize=10.5,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(range(len(sims)), sims, marker="o", linewidth=2, color="#1d4ed8")
    for i, s in enumerate(sims):
        ax.annotate(f"{s:.3f}", (i, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xticks(range(len(layer_labels)))
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("mean pairwise cosine similarity")
    ax.set_title("Encoder over-smoothing across layers\n(token representations converge)", fontsize=11)
    ax.grid(alpha=0.3)

    fig.suptitle(f'"{args.text}"  ->  "{translation}"', fontsize=11.5)
    fig.savefig(args.out, dpi=180)
    print(f"[saved] {args.out}")

    stats_path = os.path.join(os.path.dirname(args.out) or ".", "collapse_stats.txt")
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(f"source: {args.text}\n")
        f.write(f"translation: {translation}\n")
        f.write(f"encoder self-attn selected: layer {enc_li + 1} head {enc_hi + 1}, entropy={enc_ent:.4f}, max weight={float(enc_map.max()):.4f}\n")
        f.write(f"decoder cross-attn last layer: entropy={cross_entropy:.4f} (uniform={np.log(len(src_tokens)):.4f}), max={float(cross_mean.max()):.4f}, 1/Ls={1 / len(src_tokens):.4f}\n")
        f.write("encoder mean pairwise cosine by layer:\n")
        for lab, s in zip(layer_labels, sims):
            f.write(f"  {lab:>6s}: {s:.4f}\n")
    print(f"[saved] {stats_path}")
    print("pairwise cosine:", dict(zip(layer_labels, [round(s, 4) for s in sims])))
    print("cross entropy:", round(cross_entropy, 4), "uniform:", round(float(np.log(len(src_tokens))), 4), "max:", round(float(cross_mean.max()), 4))
    print("EN:", args.text)
    print("DE:", translation)


if __name__ == "__main__":
    main()
