"""
Phase 3 - The Transformer decoder block
=======================================

GPT uses the "pre-norm" block introduced with GPT-2:

    x = x + MultiHeadAttention(LayerNorm(x))     # tokens exchange information
    x = x + FeedForward(LayerNorm(x))            # each token is processed on its own

* LayerNorm re-centres and re-scales each token's feature vector, which keeps
  activations in a stable range as blocks are stacked.
* The residual connections ("x + ...") give gradients a direct path back to
  the early layers, which is what makes deep stacks trainable.
* The feed-forward network expands each token to 4 x n_embd, applies a GELU
  non-linearity and projects back down.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention


class LayerNorm(nn.Module):
    """Layer normalisation over the last (feature) dimension, with optional bias.

    y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias
    (notebook 03 implements this formula by hand and checks it matches.)
    """

    def __init__(self, ndim: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(C -> 4C) -> GELU -> Linear(4C -> C) -> Dropout."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = True,
                 expansion: int = 4):
        super().__init__()
        self.fc = nn.Linear(n_embd, expansion * n_embd, bias=bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(expansion * n_embd, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(self.act(self.fc(x))))


class TransformerBlock(nn.Module):
    """One GPT decoder block: masked multi-head attention + feed-forward, each in a
    pre-LayerNorm residual branch."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0,
                 bias: bool = True, use_flash: bool = True):
        super().__init__()
        self.ln1 = LayerNorm(n_embd, bias=bias)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout, bias, use_flash)
        self.ln2 = LayerNorm(n_embd, bias=bias)
        self.ffn = FeedForward(n_embd, dropout, bias)

    def forward(self, x, return_attn: bool = False):
        if return_attn:
            a, weights = self.attn(self.ln1(x), return_attn=True)
        else:
            a, weights = self.attn(self.ln1(x)), None
        x = x + a                         # residual connection around attention
        x = x + self.ffn(self.ln2(x))     # residual connection around the MLP
        return (x, weights) if return_attn else x
