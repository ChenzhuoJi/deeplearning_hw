"""根据 results/train_log.csv 绘制训练曲线：loss、学习率、验证集 BLEU。"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results/train_log.csv")
    ap.add_argument("--out", type=str, default="results/training_curve.png")
    args = ap.parse_args()

    epochs, train_loss, val_loss, val_bleu, lrs = [], [], [], [], []
    with open(args.csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            lrs.append(float(row["lr"]))
            val_loss.append(float(row["val_loss"]) if row["val_loss"] else float("nan"))
            val_bleu.append(float(row["val_bleu"]) if row["val_bleu"] else float("nan"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    axes[0].plot(epochs, train_loss, marker="o", ms=3, label="train loss")
    vx = [e for e, v in zip(epochs, val_loss) if v == v]
    vy = [v for v in val_loss if v == v]
    if vx:
        axes[0].plot(vx, vy, marker="s", ms=3, label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss (label smoothing 0.1)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, val_bleu, color="tab:green", marker="o", ms=3)
    best = max((b, e) for b, e in zip(val_bleu, epochs) if b == b)
    axes[1].scatter([best[1]], [best[0]], color="red", zorder=5)
    axes[1].annotate(f"best {best[0]:.2f} @ ep{best[1]}", (best[1], best[0]), xytext=(5, -15),
                     textcoords="offset points", fontsize=9)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("BLEU (greedy, val)")
    axes[1].set_title("Validation BLEU")
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, lrs, color="tab:orange")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("learning rate")
    axes[2].set_title("Noam warmup schedule")
    axes[2].grid(alpha=0.3)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
