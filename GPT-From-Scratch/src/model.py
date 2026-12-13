"""
Phase 4 - The GPT architecture
==============================

    token ids                          (B, T)
      -> token embedding               (B, T, C)   what each token is
       + positional embedding          (T, C)      where each token is
      -> dropout
      -> N x TransformerBlock          (B, T, C)
      -> final LayerNorm
      -> language-modelling head       (B, T, vocab_size)   logits for the next token

The logits at position t are the model's scores for token t+1. With weight
tying (as in GPT-2) the LM head re-uses the token-embedding matrix, which saves
vocab_size x C parameters.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_block import LayerNorm, TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256      # maximum context length (tokens)
    n_layer: int = 6           # number of decoder blocks
    n_head: int = 6            # attention heads per block
    n_embd: int = 384          # embedding / residual-stream width C
    dropout: float = 0.2
    bias: bool = True          # biases in Linear and LayerNorm layers
    tie_weights: bool = True   # share token-embedding and LM-head weights
    use_flash: bool = True     # fused attention kernel when weights aren't needed

    @classmethod
    def from_dict(cls, d: dict) -> "GPTConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        return asdict(self)


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        C = config.n_embd
        self.tok_emb = nn.Embedding(config.vocab_size, C)
        self.pos_emb = nn.Embedding(config.block_size, C)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(C, config.n_head, config.block_size, config.dropout,
                             config.bias, config.use_flash)
            for _ in range(config.n_layer)
        ])
        self.ln_f = LayerNorm(C, bias=config.bias)
        self.lm_head = nn.Linear(C, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # GPT-2 initialisation: N(0, 0.02) everywhere, and the projections that write
        # into the residual stream are scaled down by 1/sqrt(2 * n_layer) so the
        # stream's variance doesn't grow with depth.
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    def forward(self, idx, targets=None, return_attn: bool = False):
        """idx: (B, T) token ids. targets: (B, T) next-token ids or None.

        Returns (logits, loss), or (logits, loss, attention_maps) with return_attn=True,
        where attention_maps is a list (one per layer) of (B, n_head, T, T) tensors.
        """
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.config.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))       # (B, T, C)

        attn_maps = []
        for block in self.blocks:
            if return_attn:
                x, weights = block(x, return_attn=True)
                attn_maps.append(weights)
            else:
                x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                    # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_attn:
            return logits, loss, attn_maps
        return logits, loss

    # ------------------------------------------------------------------
    def num_params(self, non_embedding: bool = False) -> int:
        """Parameter count (shared weights counted once). `non_embedding=True` drops
        the token and position embeddings, the convention used in scaling-law papers."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return n

    def param_breakdown(self) -> dict:
        count = lambda m: sum(p.numel() for p in m.parameters())
        out = {
            "token embedding": self.tok_emb.weight.numel(),
            "position embedding": self.pos_emb.weight.numel(),
            "attention (all blocks)": sum(count(b.attn) for b in self.blocks),
            "feed-forward (all blocks)": sum(count(b.ffn) for b in self.blocks),
            "layer norms": sum(count(b.ln1) + count(b.ln2) for b in self.blocks) + count(self.ln_f),
            "LM head": 0 if self.config.tie_weights else self.lm_head.weight.numel(),
        }
        out["total"] = self.num_params()
        return out

    def configure_optimizer(self, learning_rate: float, weight_decay: float,
                            betas=(0.9, 0.99), device_type: str = "cpu"):
        """AdamW with weight decay on 2-D weights (matmuls, embeddings) only;
        biases and LayerNorm gains are not decayed."""
        decay, no_decay = [], []
        for _, p in self.named_parameters():
            if p.requires_grad:
                (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        extra = {}
        if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
            extra["fused"] = True
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **extra)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, top_p: float | None = None, generator=None):
        """Autoregressive sampling (see src/generate.py)."""
        from .generate import generate

        return generate(self, idx, max_new_tokens, temperature, top_k, top_p, generator)

    @classmethod
    def from_checkpoint(cls, path, device: str = "cpu"):
        """Load a checkpoint written by src/train.py. Returns (model, checkpoint_dict)."""
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(GPTConfig.from_dict(ckpt["model_config"]))
        model.load_state_dict(ckpt["model"])
        return model.to(device).eval(), ckpt
