"""解码策略：批量贪心解码 + 束搜索（beam search, 长度惩罚同论文）。"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

from model import BOS_IDX, EOS_IDX, PAD_IDX, Transformer, make_src_mask


@torch.no_grad()
def greedy_decode_batch(
    model: Transformer,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    max_len: int = 80,
    bos_idx: int = BOS_IDX,
    eos_idx: int = EOS_IDX,
    pad_idx: int = PAD_IDX,
) -> torch.Tensor:
    """批量贪心解码。src: (B, Ls)，src_key_padding_mask: (B, Ls) True=pad。返回 (B, T) token id（含 <bos> 前缀）。"""
    model.eval()
    B = src.size(0)
    device = src.device
    ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        tgt_pad_mask = ys == pad_idx
        logits = model(src, ys, src_key_padding_mask=src_key_padding_mask, tgt_key_padding_mask=tgt_pad_mask)
        next_tok = logits[:, -1, :].argmax(dim=-1)
        next_tok = torch.where(done, torch.full_like(next_tok, eos_idx), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        done = done | (next_tok == eos_idx)
        if bool(done.all()):
            break
    return ys


def _length_penalty(length: int, alpha: float = 0.6) -> float:
    """论文 Section 6.2 的长度惩罚：lp = ((5 + len) / 6)^alpha，得分 = logP / lp。"""
    return ((5.0 + length) / 6.0) ** alpha


@torch.no_grad()
def beam_search_decode_single(
    model: Transformer,
    src_1: torch.Tensor,
    src_key_padding_mask_1: torch.Tensor,
    beam_size: int = 4,
    max_len: int = 80,
    length_penalty_alpha: float = 0.6,
    bos_idx: int = BOS_IDX,
    eos_idx: int = EOS_IDX,
    pad_idx: int = PAD_IDX,
) -> Tuple[List[int], float]:
    """单句束搜索。src_1: (1, Ls)。返回 (最优 token id 序列, 归一化 log 概率)。"""
    model.eval()
    device = src_1.device
    # 每束: (tokens, logprob_sum)
    beams: List[Tuple[List[int], float]] = [([bos_idx], 0.0)]
    finished: List[Tuple[List[int], float]] = []

    for _step in range(1, max_len):
        ys = torch.tensor([b[0] for b in beams], dtype=torch.long, device=device)  # (A, t)
        A = ys.size(0)
        src_b = src_1.expand(A, -1)
        pad_b = src_key_padding_mask_1.expand(A, -1)
        logits = model(src_b, ys, src_key_padding_mask=pad_b, tgt_key_padding_mask=(ys == pad_idx))
        log_probs = F.log_softmax(logits[:, -1, :].float(), dim=-1)  # (A, V)

        candidates: List[Tuple[List[int], float]] = []
        for i, (toks, lp) in enumerate(beams):
            topk_vals, topk_idx = torch.topk(log_probs[i], beam_size)
            for v, idx in zip(topk_vals.tolist(), topk_idx.tolist()):
                ntoks = toks + [idx]
                nlp = lp + v
                if idx == eos_idx:
                    finished.append((ntoks, nlp))
                else:
                    candidates.append((ntoks, nlp))

        if not candidates:
            beams = []
            break
        candidates.sort(key=lambda x: x[1] / _length_penalty(len(x[0]), length_penalty_alpha), reverse=True)
        beams = candidates[:beam_size]

        # 所有已完成候选都不差于当前最好未完成束时提前结束
        if len(finished) >= beam_size:
            best_fin = max(f[1] / _length_penalty(len(f[0]), length_penalty_alpha) for f in finished)
            best_alive = beams[0][1] / _length_penalty(len(beams[0][0]), length_penalty_alpha)
            if best_fin >= best_alive:
                break

    all_hyps = finished + beams
    best_tokens, best_lp = max(
        all_hyps, key=lambda x: x[1] / _length_penalty(len(x[0]), length_penalty_alpha)
    )
    return best_tokens, best_lp / _length_penalty(len(best_tokens), length_penalty_alpha)


@torch.no_grad()
def beam_search_decode_batch(
    model: Transformer,
    src: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    beam_size: int = 4,
    max_len: int = 80,
    length_penalty_alpha: float = 0.6,
) -> List[List[int]]:
    """对一批样本逐句做束搜索（以 batch=beam_size 并行各束）。"""
    results = []
    for i in range(src.size(0)):
        tokens, _ = beam_search_decode_single(
            model,
            src[i : i + 1],
            src_key_padding_mask[i : i + 1],
            beam_size=beam_size,
            max_len=max_len,
            length_penalty_alpha=length_penalty_alpha,
        )
        results.append(tokens)
    return results


def ids_to_tokens(ids: Sequence[int], itos: Sequence[str], strip_specials: bool = True) -> List[str]:
    special = {BOS_IDX, EOS_IDX, PAD_IDX}
    out = []
    for i in ids:
        if strip_specials and i in special:
            if i == EOS_IDX and not strip_specials:
                out.append(itos[i])
            continue
        out.append(itos[i])
    return out


def strip_after_eos(tokens: Sequence[str], eos_token: str = "<eos>") -> List[str]:
    out = []
    for t in tokens:
        if t == eos_token:
            break
        if t in ("<pad>", "<bos>"):
            continue
        out.append(t)
    return out
