"""
Phase 6 - Text generation
=========================

Autoregressive decoding: run the model on the context, take the logits of the
last position, turn them into a probability distribution, sample one token,
append it to the context and repeat.

    temperature T :  p_i = softmax(z_i / T)      T < 1 sharpens, T > 1 flattens, T -> 0 is greedy
    top-k         :  keep only the k most likely tokens, then renormalise
    top-p         :  keep the smallest set of tokens whose probability mass is >= p ("nucleus")

The second half of the module measures the generated text: diversity,
repetition, and how much of it is made of real words from the training corpus.

Command line:
    python -m src.generate --ckpt checkpoints/shakespeare_char/best.pt --prompt "ROMEO:" \
        --max_new_tokens 500 --temperature 0.8 --top_k 50
"""

from __future__ import annotations

import argparse
import re

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / max(float(temperature), 1e-8)


def top_k_filter(logits: torch.Tensor, k: int | None) -> torch.Tensor:
    """Set every logit outside the k largest to -inf."""
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    kth_largest = torch.topk(logits, k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth_largest, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float | None) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set of tokens with cumulative probability >= p."""
    if p is None or p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    mass_before = probs.cumsum(dim=-1) - probs          # probability of strictly better tokens
    sorted_logits = sorted_logits.masked_fill(mass_before > p, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)


def next_token_distribution(logits: torch.Tensor, temperature: float = 1.0,
                            top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Probability distribution actually sampled from, after temperature/top-k/top-p."""
    logits = apply_temperature(logits.float(), temperature)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    return F.softmax(logits, dim=-1)


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float | None = None, generator=None) -> torch.Tensor:
    """logits: (B, vocab) -> next token ids (B, 1). temperature == 0 means greedy decoding."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = next_token_distribution(logits, temperature, top_k, top_p)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None, generator=None) -> torch.Tensor:
    """Extend the (B, T) context `idx` by `max_new_tokens` sampled tokens."""
    was_training = model.training
    model.eval()
    block_size = model.config.block_size
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]                  # the model only sees block_size tokens
        logits, _ = model(idx_cond)
        next_id = sample_next_token(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, next_id], dim=1)
    model.train(was_training)
    return idx


def make_generator(device, seed: int | None):
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def generate_text(model, tokenizer, prompt: str = "\n", max_new_tokens: int = 500,
                  temperature: float = 0.8, top_k: int | None = None, top_p: float | None = None,
                  seed: int | None = None) -> str:
    """Prompt string in, prompt + continuation string out."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt) or tokenizer.encode("\n") or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate(model, idx, max_new_tokens, temperature, top_k, top_p,
                   make_generator(device, seed))
    return tokenizer.decode(out[0].tolist())


def generate_samples(model, tokenizer, prompt: str = "\n", num_samples: int = 5,
                     max_new_tokens: int = 500, temperature: float = 0.8,
                     top_k: int | None = None, top_p: float | None = None,
                     seed: int | None = None) -> list[str]:
    """Several independent samples generated in one batch (much faster than a loop)."""
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt) or tokenizer.encode("\n") or [0]
    idx = torch.tensor([ids] * num_samples, dtype=torch.long, device=device)
    out = generate(model, idx, max_new_tokens, temperature, top_k, top_p,
                   make_generator(device, seed))
    return [tokenizer.decode(row.tolist()) for row in out]


# ---------------------------------------------------------------------------
# Repetition and output analysis
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def words_of(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def distinct_n(tokens: list, n: int) -> float:
    """Unique n-grams / total n-grams (1.0 = no n-gram ever repeats)."""
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


class TextReference:
    """Word vocabulary and word 4-grams of a reference corpus (normally the training text)."""

    def __init__(self, text: str):
        words = words_of(text)
        self.vocab = set(words)
        self.ngrams4 = set(zip(words, words[1:], words[2:], words[3:]))


def analyze_text(text: str, reference: TextReference | None = None) -> dict:
    """Simple, interpretable quality metrics for generated text.

    distinct_1 / distinct_2  lexical diversity (higher = more varied)
    rep_4                    share of word 4-grams that repeat an earlier one (higher = loops)
    valid_word_rate          share of generated words that exist in the training corpus
                             (for a character-level model this is a spelling score)
    novel_4gram_rate         share of word 4-grams never seen in training
                             (low = copying the corpus, very high = word salad)
    """
    words = words_of(text)
    out = {
        "n_words": len(words),
        "distinct_1": distinct_n(words, 1),
        "distinct_2": distinct_n(words, 2),
        "rep_4": 1.0 - distinct_n(words, 4) if len(words) >= 4 else 0.0,
    }
    if reference is not None:
        out["valid_word_rate"] = (sum(w in reference.vocab for w in words) / len(words)
                                  if words else 0.0)
        grams = list(zip(words, words[1:], words[2:], words[3:]))
        out["novel_4gram_rate"] = (sum(g not in reference.ngrams4 for g in grams) / len(grams)
                                   if grams else 0.0)
    return out


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main():
    from .model import GPT
    from .tokenizer import tokenizer_from_dict

    parser = argparse.ArgumentParser(description="Generate text with a trained GPT checkpoint")
    parser.add_argument("--ckpt", default="checkpoints/shakespeare_char/best.pt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, ckpt = GPT.from_checkpoint(args.ckpt, args.device)
    tokenizer = tokenizer_from_dict(ckpt["tokenizer"])
    for i in range(args.num_samples):
        seed = None if args.seed is None else args.seed + i
        print(generate_text(model, tokenizer, args.prompt, args.max_new_tokens,
                            args.temperature, args.top_k, args.top_p, seed))
        print("-" * 80)


if __name__ == "__main__":
    main()
