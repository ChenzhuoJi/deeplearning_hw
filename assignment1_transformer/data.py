"""Multi30k en-de 数据集处理：下载、分词、构建共享词表、编码、批处理。

数据源：HuggingFace `bentrevett/multi30k`（jsonl 格式），通过 hf-mirror 镜像下载：
  https://hf-mirror.com/datasets/bentrevett/multi30k/resolve/main/{train,val,test}.jsonl
每行 JSON：{"translation": {"en": "...", "de": "..."}}（Multi30k 原始数据为德→英，这里做英→德翻译）
"""
from __future__ import annotations

import json
import os
import pickle
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "bentrevett/multi30k"
SPLITS = ("train", "val", "test")
SPECIALS = ["<unk>", "<pad>", "<bos>", "<eos>"]
UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX = 0, 1, 2, 3

TOKEN_RE = re.compile(r"[\w']+|[.,!?;:\-]")


def tokenize(text: str) -> List[str]:
    """简单规则分词：小写化，按单词（含撇号）和常见标点切分，支持 Unicode（德语变音字母）。"""
    return TOKEN_RE.findall(text.lower())


def _download(split: str, data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{split}.jsonl")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    url = f"{HF_ENDPOINT.rstrip('/')}/datasets/{REPO}/resolve/main/{split}.jsonl"
    print(f"[data] 下载 {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "dl-hw-transformer/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".tmp", "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    os.replace(path + ".tmp", path)
    print(f"[data] 已保存 {path} ({os.path.getsize(path)/1024:.1f} KB)")
    return path


def load_raw_pairs(split: str, data_dir: str) -> List[Tuple[str, str]]:
    path = _download(split, data_dir)
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # bentrevett/multi30k 的 jsonl 是扁平的 {"en": ..., "de": ...}；
            # 同时兼容 {"translation": {"en": ..., "de": ...}} 格式
            if "translation" in obj:
                en, de = obj["translation"]["en"], obj["translation"]["de"]
            else:
                en, de = obj["en"], obj["de"]
            pairs.append((en, de))
    return pairs


class Vocab:
    """词表：前 4 个位置固定为 <unk>, <pad>, <bos>, <eos>。"""

    def __init__(self, itos: Sequence[str]):
        self.itos: List[str] = list(itos)
        self.stoi: Dict[str, int] = {w: i for i, w in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, token_lists: Sequence[Sequence[str]], min_freq: int = 2) -> "Vocab":
        counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        words = sorted([w for w, c in counter.items() if c >= min_freq], key=lambda w: (-counter[w], w))
        return cls(SPECIALS + words)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [BOS_IDX] + [self.stoi.get(t, UNK_IDX) for t in tokens] + [EOS_IDX]

    def decode(self, ids: Sequence[int], strip_specials: bool = True) -> List[str]:
        out = []
        for i in ids:
            if strip_specials and i in (UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX):
                continue
            out.append(self.itos[i])
        return out

    def to_dict(self) -> Dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: Dict) -> "Vocab":
        return cls(d["itos"])


class TranslationDataset(Dataset):
    """每条样本：(src_ids, tgt_ids)，tgt_ids 已包含 <bos> ... <eos>。"""

    def __init__(self, pairs: Sequence[Tuple[List[int], List[int]]]):
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        src, tgt = self.pairs[idx]
        return torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


def collate_fn(batch, pad_idx: int = PAD_IDX) -> Dict[str, torch.Tensor]:
    srcs, tgts = zip(*batch)
    src_len = torch.tensor([len(s) for s in srcs], dtype=torch.long)
    tgt_len = torch.tensor([len(t) for t in tgts], dtype=torch.long)
    max_s = int(src_len.max())
    max_t = int(tgt_len.max())

    src = torch.full((len(srcs), max_s), pad_idx, dtype=torch.long)
    tgt = torch.full((len(tgts), max_t), pad_idx, dtype=torch.long)
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src[i, : len(s)] = s
        tgt[i, : len(t)] = t

    tgt_in = tgt[:, :-1]   # 解码器输入: <bos> ... w_{n-1}
    tgt_out = tgt[:, 1:]   # 监督目标:  w_1 ... <eos>
    return {
        "src": src,
        "src_len": src_len,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "src_key_padding_mask": src == pad_idx,
        "tgt_key_padding_mask": tgt_in == pad_idx,
    }


def build_data(
    data_dir: str = "data/multi30k",
    min_freq: int = 2,
    max_len: int = 100,
    cache_path: str = "data/cache.pkl",
    force: bool = False,
):
    """下载并编码数据集。返回 (train_ds, val_ds, test_ds, vocab, raw_test_pairs, info)。"""
    if (not force) and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        vocab = Vocab.from_dict(cache["vocab"])
        info = cache["info"]
        datasets = {
            s: TranslationDataset(cache[f"{s}_ids"]) for s in SPLITS
        }
        return datasets["train"], datasets["val"], datasets["test"], vocab, cache["raw_test"], info

    raw_all = {s: load_raw_pairs(s, data_dir) for s in SPLITS}
    raw, tok = {}, {}
    for s in SPLITS:
        kept_raw, kept_tok = [], []
        for en, de in raw_all[s]:
            a, b = tokenize(en), tokenize(de)
            # 过滤过长或为空的句子（> max_len 个 token）
            if 0 < len(a) <= max_len and 0 < len(b) <= max_len:
                kept_raw.append((en, de))
                kept_tok.append((a, b))
        raw[s], tok[s] = kept_raw, kept_tok

    # 共享词表（论文 Section 3.4：源端和目标端共享同一词表）仅用训练集构建
    vocab = Vocab.build([en for en, _ in tok["train"]] + [de for _, de in tok["train"]], min_freq=min_freq)

    ids = {}
    for s in SPLITS:
        ids[s] = [(vocab.encode(en), vocab.encode(de)) for en, de in tok[s]]

    info = {
        "dataset": "Multi30k en-de (bentrevett/multi30k)",
        "num_pairs": {s: len(raw[s]) for s in SPLITS},
        "vocab_size": len(vocab),
        "min_freq": min_freq,
        "max_len": max_len,
        "shared_vocab": True,
        "avg_src_len": sum(len(a) for a, _ in ids["train"]) / max(1, len(ids["train"])),
        "avg_tgt_len": sum(len(b) for _, b in ids["train"]) / max(1, len(ids["train"])),
    }

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(
            {
                "vocab": vocab.to_dict(),
                "info": info,
                "train_ids": ids["train"],
                "val_ids": ids["val"],
                "test_ids": ids["test"],
                "raw_test": raw["test"],
            },
            f,
        )
    train_ds = TranslationDataset(ids["train"])
    val_ds = TranslationDataset(ids["val"])
    test_ds = TranslationDataset(ids["test"])
    return train_ds, val_ds, test_ds, vocab, raw["test"], info


def make_loader(dataset: Dataset, batch_size: int = 128, shuffle: bool = True, pad_idx: int = PAD_IDX, num_workers: int = 0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda b: collate_fn(b, pad_idx=pad_idx),
        num_workers=num_workers,
        pin_memory=True,
    )


if __name__ == "__main__":
    tr, va, te, vocab, raw_test, info = build_data()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    s, t = tr[0]
    print("sample src:", vocab.decode(s.tolist()))
    print("sample tgt:", vocab.decode(t.tolist()))
    print("raw[0]:", raw_test[0] if raw_test else None)
