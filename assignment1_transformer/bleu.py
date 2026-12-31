"""语料级 BLEU（Papineni et al., 2002）从零实现，用于评价翻译质量。

BLEU = BP * exp( (1/N) * sum_{n=1..N} log p_n )
其中 p_n 为修正 n-gram 精确率（clip 到参考译文中该 n-gram 的最大出现次数），
BP 为简短惩罚：BP = 1 (c > r) else exp(1 - r/c)。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(
    hypotheses: Sequence[Sequence[str]],
    references: Sequence[Sequence[str]],
    max_n: int = 4,
    smooth: float = 0.0,
) -> float:
    """计算语料级 BLEU（0~100）。smooth=0 时若某阶精确率为 0 则 BLEU 为 0。

    smooth>0 时对分子加平滑（按 nltk 风格，仅在匹配数为 0 时加平滑）。
    """
    assert len(hypotheses) == len(references)
    clipped = [0] * (max_n + 1)
    totals = [0] * (max_n + 1)
    hyp_len = 0
    ref_len = 0
    for hyp, ref in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            h_ng = _ngrams(hyp, n)
            r_ng = _ngrams(ref, n)
            for g, c in h_ng.items():
                clipped[n] += min(c, r_ng.get(g, 0))
            totals[n] += max(len(hyp) - n + 1, 0)

    precisions = []
    for n in range(1, max_n + 1):
        num, den = clipped[n], totals[n]
        if num == 0 and smooth > 0:
            num, den = smooth, den + smooth
        precisions.append(num / den if den > 0 else 0.0)

    if any(p == 0.0 for p in precisions):
        return 0.0
    log_bleu = sum(math.log(p) for p in precisions) / max_n
    if hyp_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)
    return 100.0 * bp * math.exp(log_bleu)


if __name__ == "__main__":
    # 小自测
    hyps = [["the", "cat", "sat", "on", "the", "mat"], ["a", "man", "is", "running"]]
    refs = [["the", "cat", "is", "on", "the", "mat"], ["a", "man", "runs"]]
    print("BLEU:", round(corpus_bleu(hyps, refs), 4))
