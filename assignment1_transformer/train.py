"""训练 Transformer（Vaswani et al., 2017）复现实验：Multi30k en-de 翻译。

核心训练配置（Base 模型，对应论文 Table 3 的 base 行）：
  d_model=512, N=6, h=8, d_ff=2048, dropout=0.1, label smoothing=0.1,
  Adam(betas=(0.9, 0.98), eps=1e-9), Noam 学习率调度:
      lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5)), warmup=4000

用法（服务器）：
  CUDA_VISIBLE_DEVICES=1 /data/deeplearning_hw/venv/bin/python train.py --epochs 40
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from bleu import corpus_bleu
from data import PAD_IDX, build_data, make_loader
from decode import greedy_decode_batch, strip_after_eos
from model import BOS_IDX, EOS_IDX, Transformer, build_model_from_config


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NoamOpt:
    """论文公式 (3) 的 Noam 学习率调度：lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)。"""

    def __init__(self, d_model: int, warmup: int, optimizer: torch.optim.Optimizer):
        self.d_model = d_model
        self.warmup = warmup
        self.optimizer = optimizer
        self.step_num = 0

    def step(self):
        self.step_num += 1
        lr = self.d_model ** -0.5 * min(self.step_num ** -0.5, self.step_num * self.warmup ** -1.5)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr


def compute_loss(model: Transformer, batch: Dict[str, torch.Tensor], loss_fn, device, amp_dtype):
    src = batch["src"].to(device, non_blocking=True)
    tgt_in = batch["tgt_in"].to(device, non_blocking=True)
    tgt_out = batch["tgt_out"].to(device, non_blocking=True)
    src_pad = batch["src_key_padding_mask"].to(device, non_blocking=True)
    tgt_pad = batch["tgt_key_padding_mask"].to(device, non_blocking=True)

    if amp_dtype is not None:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(src, tgt_in, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
    else:
        logits = model(src, tgt_in, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
    return loss, logits


@torch.no_grad()
def evaluate(model, loader, vocab, loss_fn, device, pad_idx=PAD_IDX, max_decode_len=80, amp_dtype=None):
    """返回 (平均 val loss, 贪心解码 BLEU)。"""
    model.eval()
    total_loss, n_tokens = 0.0, 0
    for batch in loader:
        src = batch["src"].to(device, non_blocking=True)
        tgt_in = batch["tgt_in"].to(device, non_blocking=True)
        tgt_out = batch["tgt_out"].to(device, non_blocking=True)
        src_pad = batch["src_key_padding_mask"].to(device, non_blocking=True)
        tgt_pad = batch["tgt_key_padding_mask"].to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(src, tgt_in, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
                loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        else:
            logits = model(src, tgt_in, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        n = int((tgt_out != pad_idx).sum().item())
        total_loss += float(loss.item()) * n
        n_tokens += n

    hyps: List[List[str]] = []
    refs: List[List[str]] = []
    for batch in loader:
        src = batch["src"].to(device)
        src_pad = batch["src_key_padding_mask"].to(device)
        ys = greedy_decode_batch(model, src, src_pad, max_len=max_decode_len, pad_idx=pad_idx)
        tgt_out = batch["tgt_out"]
        for i in range(ys.size(0)):
            hyp_ids = ys[i, 1:].tolist()  # 去掉 <bos>
            hyp_tokens = strip_after_eos([vocab.itos[j] for j in hyp_ids])
            ref_tokens = [vocab.itos[j] for j in tgt_out[i].tolist() if j != pad_idx]
            ref_tokens = strip_after_eos(ref_tokens)
            hyps.append(hyp_tokens)
            refs.append(ref_tokens)
    bleu = corpus_bleu(hyps, refs)
    return total_loss / max(1, n_tokens), bleu, hyps, refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--min_freq", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=100)
    ap.add_argument("--max_decode_len", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str, default="results")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints")
    ap.add_argument("--data_dir", type=str, default="data/multi30k")
    ap.add_argument("--cache_path", type=str, default="data/cache.pkl")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--eval_every", type=int, default=1)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[env] device={device} name={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} "
          f"torch={torch.__version__} amp={amp_dtype}")

    train_ds, val_ds, test_ds, vocab, raw_test, info = build_data(
        data_dir=args.data_dir, min_freq=args.min_freq, max_len=args.max_len, cache_path=args.cache_path
    )
    print("[data]", json.dumps(info, ensure_ascii=False))

    train_loader = make_loader(train_ds, batch_size=args.batch_size, shuffle=True, pad_idx=PAD_IDX)
    val_loader = make_loader(val_ds, batch_size=256, shuffle=False, pad_idx=PAD_IDX)
    test_loader = make_loader(test_ds, batch_size=256, shuffle=False, pad_idx=PAD_IDX)

    cfg = {
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "d_ff": args.d_ff,
        "dropout": args.dropout,
        "max_len": 5000,
        "pad_idx": PAD_IDX,
        "tie_embeddings": True,
    }
    model = build_model_from_config(len(vocab), len(vocab), cfg).to(device)
    print(f"[model] params={model.num_parameters()/1e6:.2f}M vocab={len(vocab)}")

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    opt = NoamOpt(args.d_model, args.warmup, optimizer)

    start_epoch = 1
    best_bleu = -1.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:  # last.pt 不保存优化器状态时，用全新的 Adam 动量继续训练
            optimizer.load_state_dict(ckpt["optimizer"])
        opt.step_num = ckpt["step_num"]
        start_epoch = ckpt["epoch"] + 1
        best_bleu = ckpt.get("best_bleu", -1.0)
        print(f"[resume] from {args.resume} @ epoch {ckpt['epoch']} step {opt.step_num} best_bleu={best_bleu:.2f}")

    log_path = os.path.join(args.out_dir, "train_log.csv")
    if start_epoch == 1 or not os.path.exists(log_path):
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["epoch", "step", "train_loss", "lr", "val_loss", "val_bleu", "train_sec", "eval_sec", "total_sec"]
            )

    log_f = open(os.path.join(args.out_dir, "train.log"), "a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"=== start training: {json.dumps(vars(args), ensure_ascii=False)} ===")
    t_start = time.time()
    steps_per_epoch = len(train_loader)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        running_loss, n_tok = 0.0, 0
        for batch in train_loader:
            loss, _ = compute_loss(model, batch, loss_fn, device, amp_dtype)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = opt.step()
            optimizer.step()
            n = int((batch["tgt_out"] != PAD_IDX).sum().item())
            running_loss += float(loss.item()) * n
            n_tok += n
        train_loss = running_loss / max(1, n_tok)
        train_sec = time.time() - t_ep

        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        val_loss, val_bleu, val_sec = float("nan"), float("nan"), 0.0
        if do_eval:
            t_ev = time.time()
            val_loss, val_bleu, _, _ = evaluate(
                model, val_loader, vocab, loss_fn, device, pad_idx=PAD_IDX, max_decode_len=args.max_decode_len, amp_dtype=amp_dtype
            )
            val_sec = time.time() - t_ev
            if val_bleu > best_bleu:
                best_bleu = val_bleu
                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "vocab": vocab.to_dict(),
                        "epoch": epoch,
                        "step_num": opt.step_num,
                        "best_bleu": best_bleu,
                        "val_bleu": val_bleu,
                        "val_loss": val_loss,
                        "args": vars(args),
                    },
                    os.path.join(args.ckpt_dir, "best.pt"),
                )

        total_sec = time.time() - t_start
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, opt.step_num, round(train_loss, 4), round(lr, 8), round(val_loss, 4) if do_eval else "",
                 round(val_bleu, 4) if do_eval else "", round(train_sec, 2), round(val_sec, 2), round(total_sec, 2)]
            )
        log(
            f"epoch {epoch:3d}/{args.epochs} | step {opt.step_num:6d} | train_loss {train_loss:.4f} | "
            f"lr {lr:.2e} | val_loss {val_loss:.4f} | val_bleu(greedy) {val_bleu:.2f} | "
            f"train {train_sec:.1f}s eval {val_sec:.1f}s | total {total_sec/60:.1f}min | best {best_bleu:.2f}"
        )
        torch.save(
            {
                "model": model.state_dict(),
                "cfg": cfg,
                "vocab": vocab.to_dict(),
                "epoch": epoch,
                "step_num": opt.step_num,
                "best_bleu": best_bleu,
                "args": vars(args),
            },
            os.path.join(args.ckpt_dir, "last.pt"),
        )

    # ===== 在测试集上评估最佳模型（贪心 vs 束搜索）=====
    log("=== evaluating best checkpoint on test set ===")
    ckpt = torch.load(os.path.join(args.ckpt_dir, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    best_epoch = ckpt["epoch"]

    test_loss, test_bleu_greedy, hyps_greedy, refs = evaluate(
        model, test_loader, vocab, loss_fn, device, pad_idx=PAD_IDX, max_decode_len=args.max_decode_len, amp_dtype=amp_dtype
    )
    log(f"[test] best_epoch={best_epoch} val_bleu={ckpt['val_bleu']:.2f} test_loss={test_loss:.4f} "
        f"test_bleu_greedy={test_bleu_greedy:.2f}")

    # 束搜索评估（beam=4, alpha=0.6）
    from decode import beam_search_decode_batch
    t_b = time.time()
    hyps_beam: List[List[str]] = []
    for batch in test_loader:
        src = batch["src"].to(device)
        src_pad = batch["src_key_padding_mask"].to(device)
        beam_tokens = beam_search_decode_batch(
            model, src, src_pad, beam_size=4, max_len=args.max_decode_len, length_penalty_alpha=0.6
        )
        for toks in beam_tokens:
            hyps_beam.append(strip_after_eos([vocab.itos[j] for j in toks[1:]]))
    beam_sec = time.time() - t_b
    test_bleu_beam = corpus_bleu(hyps_beam, refs)
    log(f"[test] beam=4 alpha=0.6 test_bleu_beam={test_bleu_beam:.2f} beam_time={beam_sec:.1f}s")

    # 保存测试集翻译样例
    sample_examples = []
    for i in range(min(20, len(raw_test))):
        sample_examples.append(
            {
                "src": raw_test[i][0],
                "ref": raw_test[i][1],
                "hyp_greedy": " ".join(hyps_greedy[i]),
                "hyp_beam": " ".join(hyps_beam[i]),
            }
        )
    with open(os.path.join(args.out_dir, "test_examples.json"), "w", encoding="utf-8") as f:
        json.dump(sample_examples, f, ensure_ascii=False, indent=2)

    summary = {
        "dataset": info,
        "config": vars(args),
        "model_cfg": cfg,
        "num_params_M": round(model.num_parameters() / 1e6, 2),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp": str(amp_dtype),
        "total_train_min": round((time.time() - t_start) / 60, 2),
        "best_epoch": best_epoch,
        "best_val_bleu_greedy": round(float(ckpt["val_bleu"]), 2),
        "test_loss": round(float(test_loss), 4),
        "test_bleu_greedy": round(float(test_bleu_greedy), 2),
        "test_bleu_beam4": round(float(test_bleu_beam), 2),
        "beam_time_sec": round(float(beam_sec), 1),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("=== summary ===")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log_f.close()


if __name__ == "__main__":
    main()
