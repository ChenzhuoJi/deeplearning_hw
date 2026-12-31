"""用训练好的 Transformer 做英→德翻译（贪心 / 束搜索）。

示例：
  python translate.py --ckpt checkpoints/best.pt --text "A man is riding a horse on the beach." --beam 4
  python translate.py --ckpt checkpoints/best.pt            # 交互式输入
"""
from __future__ import annotations

import argparse

import torch

from data import PAD_IDX, Vocab, tokenize
from decode import beam_search_decode_single, greedy_decode_batch, strip_after_eos
from model import build_model_from_config


def load_checkpoint(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    vocab = Vocab.from_dict(ckpt["vocab"])
    model = build_model_from_config(len(vocab), len(vocab), ckpt["cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, ckpt


@torch.no_grad()
def translate(model, vocab: Vocab, text: str, device: torch.device, beam: int = 4, max_len: int = 80):
    tokens = tokenize(text)
    src_ids = vocab.encode(tokens)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_pad = src == PAD_IDX
    if beam and beam > 1:
        ids, score = beam_search_decode_single(
            model, src, src_pad, beam_size=beam, max_len=max_len, bos_idx=2, eos_idx=3, pad_idx=PAD_IDX
        )
        out_tokens = strip_after_eos([vocab.itos[j] for j in ids[1:]])
        return " ".join(out_tokens), score
    ys = greedy_decode_batch(model, src, src_pad, max_len=max_len)
    out_tokens = strip_after_eos([vocab.itos[j] for j in ys[0, 1:].tolist()])
    return " ".join(out_tokens), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--text", type=str, default="")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=80)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model, vocab, ckpt = load_checkpoint(args.ckpt, device)
    print(f"[ckpt] epoch={ckpt.get('epoch')} val_bleu={ckpt.get('val_bleu', '?')} device={device} beam={args.beam}")

    if args.text:
        out, score = translate(model, vocab, args.text, device, beam=args.beam, max_len=args.max_len)
        print("EN:", args.text)
        print("DE:", out)
        if score is not None:
            print(f"(score={score:.4f})")
        return

    print("交互式翻译（输入英文句子，空行或 Ctrl+C 退出）：")
    while True:
        try:
            text = input("\nEN> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        out, score = translate(model, vocab, text, device, beam=args.beam, max_len=args.max_len)
        print("DE>", out)


if __name__ == "__main__":
    main()
