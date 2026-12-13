"""
Phase 2 - The attention mechanism
=================================

    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + M ) V

* Q (queries), K (keys) and V (values) are linear projections of the input.
* Q K^T scores how much each position should attend to every other position.
* Dividing by sqrt(d_k) keeps the scores at unit variance so the softmax does
  not saturate when the head dimension grows.
* M is the causal mask: 0 where attention is allowed and -inf for future
  positions, so position t only sees positions 0..t (no peeking at the answer).
* Multi-head attention runs several smaller attentions in parallel, each in its
  own learned subspace, then concatenates them and mixes them with a linear layer.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(T: int, device=None) -> torch.Tensor:
    """Boolean (T, T) lower-triangular matrix: True = may attend, False = future (masked)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))


def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Module | None = None):
    """Attention from scratch.

    q, k, v: (..., T, d)   mask: bool (T, T), True where attention is allowed.
    Returns (output (..., T, d), attention weights (..., T, T)).
    """
    d_k = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)           # (..., T, T)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))         # block the future
    weights = F.softmax(scores, dim=-1)                           # each row sums to 1
    attn = dropout(weights) if dropout is not None else weights
    return attn @ v, weights


class SelfAttentionHead(nn.Module):
    """One head of causal self-attention (kept simple for teaching)."""

    def __init__(self, n_embd: int, head_size: int, block_size: int,
                 dropout: float = 0.0, bias: bool = False):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=bias)
        self.key = nn.Linear(n_embd, head_size, bias=bias)
        self.value = nn.Linear(n_embd, head_size, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", causal_mask(block_size), persistent=False)

    def forward(self, x, return_attn: bool = False):
        T = x.size(1)
        q, k, v = self.query(x), self.key(x), self.value(x)        # (B, T, head_size)
        out, weights = scaled_dot_product_attention(q, k, v, self.mask[:T, :T], self.dropout)
        return (out, weights) if return_attn else out


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention.

    All heads are computed in one batched matrix multiply: a single Linear layer
    produces Q, K and V for every head at once, and the head dimension is folded
    into the batch dimension. Mathematically identical to running `n_head`
    SelfAttentionHead modules and concatenating their outputs.

    `use_flash=True` uses PyTorch's fused kernel (F.scaled_dot_product_attention)
    for speed during training. Asking for the attention weights
    (`return_attn=True`) always runs the from-scratch path above, because the
    fused kernel never materialises the (T x T) weight matrix.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0,
                 bias: bool = True, use_flash: bool = True):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_size = n_embd // n_head
        self.dropout_p = dropout
        self.use_flash = use_flash and hasattr(F, "scaled_dot_product_attention")

        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=bias)   # W_Q, W_K, W_V stacked
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)      # W_O: mixes the heads
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("mask", causal_mask(block_size), persistent=False)

    def forward(self, x, return_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)                  # 3 x (B, T, C)
        # (B, T, C) -> (B, n_head, T, head_size): every head attends independently
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        if self.use_flash and not return_attn:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True
            )
            weights = None
        else:
            y, weights = scaled_dot_product_attention(
                q, k, v, self.mask[:T, :T], self.attn_dropout
            )

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # concatenate the heads
        y = self.resid_dropout(self.proj(y))
        return (y, weights) if return_attn else y
