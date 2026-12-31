"""Transformer 从零实现（Vaswani et al., 2017, "Attention Is All You Need"）。

本文件不使用 torch.nn.MultiheadAttention / torch.nn.Transformer*，
所有核心模块均按论文公式手写：

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

实现的是论文中的 Transformer-Base 配置（d_model=512, N=6, h=8, d_ff=2048, dropout=0.1），
并保留了论文中的几个关键细节：
  * Post-LN 结构：LayerNorm(x + Dropout(Sublayer(x)))
  * 词嵌入乘以 sqrt(d_model) 后再加位置编码
  * 源端/目标端共享词表 + 输出层与目标词嵌入权重绑定
  * 源端 padding mask、目标端 causal mask + padding mask、编解码交叉注意力
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_IDX = 1
UNK_IDX = 0
BOS_IDX = 2
EOS_IDX = 3


class MultiHeadAttention(nn.Module):
    """多头缩放点积注意力（不使用 torch.nn.MultiheadAttention）。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn: Optional[torch.Tensor] = None  # 最近一次前向的注意力权重 (B, h, Lq, Lk)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        """query: (B, Lq, D); key/value: (B, Lk, D); mask: 可广播到 (B, h, Lq, Lk) 的 bool 张量，True 表示被屏蔽。"""
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1) 线性投影并拆分多头: (B, L, D) -> (B, h, L, d_k)
        Q = self.w_q(query).view(B, Lq, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, Lk, self.n_heads, self.d_k).transpose(1, 2)

        # 2) 缩放点积注意力
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, Lq, Lk)
        if mask is not None:
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # 3) 加权求和并合并多头
        out = torch.matmul(attn, V)  # (B, h, Lq, d_k)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.w_o(out)

        if return_attn:
            self.attn = attn.detach()
        return out, (attn if return_attn else None)


class PositionwiseFeedForward(nn.Module):
    """逐位置前馈网络 FFN(x) = max(0, x W1 + b1) W2 + b2。"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class PositionalEncoding(nn.Module):
    """正弦位置编码（无学习参数），按位置直接相加。"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)].to(dtype=x.dtype)
        return self.dropout(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None, return_attn: bool = False):
        attn_out, attn = self.self_attn(x, x, x, mask=src_mask, return_attn=return_attn)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, attn


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        # 1) 带因果掩码的自注意力（解码器只能看到当前位置及之前）
        sa_out, sa_attn = self.self_attn(x, x, x, mask=tgt_mask, return_attn=return_attn)
        x = self.norm1(x + self.dropout(sa_out))
        # 2) 编码器-解码器交叉注意力：Q 来自解码器，K/V 来自编码器输出
        ca_out, ca_attn = self.cross_attn(x, memory, memory, mask=memory_mask, return_attn=return_attn)
        x = self.norm2(x + self.dropout(ca_out))
        # 3) 前馈网络
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x, (sa_attn, ca_attn)


class Encoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        layer = EncoderLayer(d_model, n_heads, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None, return_attn: bool = False):
        attns: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, src_mask, return_attn=return_attn)
            if return_attn:
                attns.append(attn)
        return self.norm(x), attns


class Decoder(nn.Module):
    def __init__(self, n_layers: int, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        layer = DecoderLayer(d_model, n_heads, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        self_attns: List[torch.Tensor] = []
        cross_attns: List[torch.Tensor] = []
        for layer in self.layers:
            x, (sa_attn, ca_attn) = layer(x, memory, tgt_mask, memory_mask, return_attn=return_attn)
            if return_attn:
                self_attns.append(sa_attn)
                cross_attns.append(ca_attn)
        return self.norm(x), {"self": self_attns, "cross": cross_attns}


def make_src_mask(src: torch.Tensor, pad_idx: int = PAD_IDX) -> torch.Tensor:
    """源端 padding 掩码，形状 (B, 1, 1, Ls)，True 表示该位置是 <pad>，需要屏蔽。"""
    return (src == pad_idx)[:, None, None, :]


def make_tgt_mask(tgt_in: torch.Tensor, pad_idx: int = PAD_IDX) -> torch.Tensor:
    """目标端掩码（因果 + padding），形状 (B, 1, Lt, Lt)，True 表示被屏蔽。

    tgt_in[:, j] 只能关注 tgt_in[:, :j+1]；因果掩码为上三角为 True 的矩阵，
    与 padding 掩码逐元素或合并。
    """
    B, Lt = tgt_in.shape
    causal = torch.triu(torch.ones(Lt, Lt, dtype=torch.bool, device=tgt_in.device), diagonal=1)
    pad = (tgt_in == pad_idx)[:, None, None, :]
    return pad | causal[None, None, :, :]


class Transformer(nn.Module):
    """完整的 Encoder-Decoder Transformer。"""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = PAD_IDX,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.scale = math.sqrt(d_model)

        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab_size)

        if tie_embeddings:
            # 论文 Section 3.4: 输出层与目标词嵌入共享权重，输入/输出词嵌入也共享同一词表
            self.generator.weight = self.tgt_embed.weight

        self._init_weights()

    def _init_weights(self):
        """按模块类型分别初始化（注意 LayerNorm 的 weight 必须保持为 1）。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is not self.generator:  # generator 与 tgt_embed 共享权重，不重复初始化
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=self.d_model ** -0.5)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def encode(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        """编码源序列。src_key_padding_mask: (B, Ls) bool，True 表示 padding。"""
        src_mask = src_key_padding_mask[:, None, None, :] if src_key_padding_mask is not None else None
        x = self.pos_encoder(self.src_embed(src) * self.scale)
        memory, enc_attns = self.encoder(x, src_mask, return_attn=return_attn)
        return memory, enc_attns

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        B, Lt = tgt_in.shape
        causal = torch.triu(torch.ones(Lt, Lt, dtype=torch.bool, device=tgt_in.device), diagonal=1)[None, None]
        tgt_mask = causal
        if tgt_key_padding_mask is not None:
            tgt_mask = tgt_mask | tgt_key_padding_mask[:, None, None, :]
        memory_mask = src_key_padding_mask[:, None, None, :] if src_key_padding_mask is not None else None
        y = self.pos_encoder(self.tgt_embed(tgt_in) * self.scale)
        out, dec_attns = self.decoder(y, memory, tgt_mask, memory_mask, return_attn=return_attn)
        return out, dec_attns

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        """返回 logits (B, Lt, V)；return_attn=True 时同时返回各层注意力权重。"""
        memory, enc_attns = self.encode(src, src_key_padding_mask, return_attn=return_attn)
        out, dec_attns = self.decode(tgt_in, memory, tgt_key_padding_mask, src_key_padding_mask, return_attn=return_attn)
        logits = self.generator(out)
        if return_attn:
            return logits, {"encoder_self": enc_attns, "decoder_self": dec_attns["self"], "decoder_cross": dec_attns["cross"]}
        return logits

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_from_config(src_vocab_size: int, tgt_vocab_size: int, cfg: Dict) -> Transformer:
    return Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=cfg.get("d_model", 512),
        n_layers=cfg.get("n_layers", 6),
        n_heads=cfg.get("n_heads", 8),
        d_ff=cfg.get("d_ff", 2048),
        dropout=cfg.get("dropout", 0.1),
        max_len=cfg.get("max_len", 5000),
        pad_idx=cfg.get("pad_idx", PAD_IDX),
        tie_embeddings=cfg.get("tie_embeddings", True),
    )
