"""Correctness checks for every component. Run from the project root:

    python -m pytest -q tests
"""

import math
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attention import MultiHeadAttention, causal_mask, scaled_dot_product_attention  # noqa: E402
from src.generate import analyze_text, distinct_n, top_k_filter, top_p_filter  # noqa: E402
from src.model import GPT, GPTConfig  # noqa: E402
from src.tokenizer import (SPLIT_PATTERN, BPETokenizer, CharTokenizer,  # noqa: E402
                           tokenizer_from_dict)
from src.train import get_lr  # noqa: E402

TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n"
    "You are all resolved rather to die than to famish? We know't, we know't.\n"
    "Numbers 12345 and symbols @#$%^&*()_+ and unicode: naïve café — 你好 🚀\t tabs  and  spaces\n"
) * 20


def tiny_config(**kw):
    cfg = dict(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    cfg.update(kw)
    return GPTConfig(**cfg)


# ---------------------------------------------------------------- tokenizers
def test_split_pattern_keeps_every_character():
    chunks = re.findall(SPLIT_PATTERN, TEXT)
    assert "".join(chunks) == TEXT


def test_char_tokenizer_roundtrip():
    tok = CharTokenizer.train(TEXT)
    assert tok.decode(tok.encode(TEXT)) == TEXT
    assert tok.vocab_size == len(set(TEXT))


def test_bpe_roundtrip_and_compression():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    assert tok.vocab_size == 300
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8"))           # merges compress the text
    unseen = "Completely unseen text with émojis 🤖 and 42 numbers!"
    assert tok.decode(tok.encode(unseen)) == unseen        # byte fallback: nothing is unknown
    clone = tokenizer_from_dict(tok.to_dict())
    assert clone.encode(TEXT) == ids


# ---------------------------------------------------------------- attention
def test_attention_matches_pytorch_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 10, 8) for _ in range(3))
    ours, weights = scaled_dot_product_attention(q, k, v, causal_mask(10))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 3, 10), atol=1e-6)   # rows sum to 1
    assert torch.all(weights.triu(diagonal=1) == 0)                          # no future weight


def test_multihead_fused_and_manual_paths_agree():
    torch.manual_seed(0)
    mha = MultiHeadAttention(n_embd=32, n_head=4, block_size=16).eval()
    x = torch.randn(2, 12, 32)
    fused = mha(x)
    manual, weights = mha(x, return_attn=True)
    assert torch.allclose(fused, manual, atol=1e-5)
    assert weights.shape == (2, 4, 12, 12)


# ---------------------------------------------------------------- model
def test_parameter_count_formula():
    cfg = tiny_config()
    model = GPT(cfg)
    V, T, L, C = cfg.vocab_size, cfg.block_size, cfg.n_layer, cfg.n_embd
    expected = V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C   # tied LM head
    assert model.num_params() == expected


def test_model_is_causal():
    """Changing a future token must not change predictions at earlier positions."""
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    idx = torch.randint(0, 50, (1, 16))
    logits_a, _ = model(idx)
    idx_b = idx.clone()
    idx_b[0, 10:] = (idx_b[0, 10:] + 1) % 50
    logits_b, _ = model(idx_b)
    assert torch.allclose(logits_a[0, :10], logits_b[0, :10], atol=1e-5)
    assert not torch.allclose(logits_a[0, 10:], logits_b[0, 10:], atol=1e-5)


def test_initial_loss_is_close_to_uniform():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    idx = torch.randint(0, 50, (8, 16))
    targets = torch.randint(0, 50, (8, 16))   # independent of the inputs
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(50)) < 0.1


def test_can_overfit_a_single_batch():
    torch.manual_seed(0)
    model = GPT(tiny_config(n_embd=64))
    x = torch.randint(0, 50, (4, 16))
    y = torch.randint(0, 50, (4, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_checkpoint_roundtrip(tmp_path):
    model = GPT(tiny_config()).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "model_config": model.config.to_dict()}, path)
    loaded, _ = GPT.from_checkpoint(path)
    idx = torch.randint(0, 50, (2, 16))
    assert torch.allclose(model(idx)[0], loaded(idx)[0])
    assert loaded.lm_head.weight.data_ptr() == loaded.tok_emb.weight.data_ptr()   # still tied


# ---------------------------------------------------------------- sampling
def test_top_k_and_top_p_filters():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    kept_k = torch.isfinite(top_k_filter(logits, 2))
    assert kept_k.tolist() == [[True, True, False, False]]
    kept_p = torch.isfinite(top_p_filter(logits, 0.75))      # 0.5 + 0.3 >= 0.75
    assert kept_p.tolist() == [[True, True, False, False]]
    kept_p = torch.isfinite(top_p_filter(logits, 0.85))      # needs the third token too
    assert kept_p.tolist() == [[True, True, True, False]]


def test_text_metrics():
    assert distinct_n(["a", "b", "a", "b"], 2) == pytest.approx(2 / 3)
    looping = analyze_text("to be or not to be or not to be or not")
    assert looping["rep_4"] > 0.5


# ---------------------------------------------------------------- training
def test_lr_schedule_shape():
    lrs = [get_lr(i, 1e-3, 1e-4, 100, 1000) for i in range(1200)]
    assert lrs[0] < lrs[50] < lrs[99]                          # warm-up rises
    assert max(lrs) == pytest.approx(1e-3, rel=0.02)
    assert all(a >= b for a, b in zip(lrs[100:1000], lrs[101:1001]))   # cosine decays
    assert lrs[-1] == pytest.approx(1e-4)
