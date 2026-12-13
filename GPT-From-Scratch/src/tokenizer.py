"""
Phase 1 - Tokenization
======================

Three tokenizers that share one interface
(``encode``, ``decode``, ``vocab_size``, ``id_to_str``, ``to_dict`` / ``from_dict``):

* ``CharTokenizer`` - one token per character. Tiny vocabulary (65 symbols for
  Tiny Shakespeare) but long sequences.
* ``BPETokenizer``  - byte-level Byte-Pair Encoding, trained from scratch here.
  It starts from the 256 possible byte values and repeatedly merges the most
  frequent adjacent pair of tokens into a new token, until the requested
  vocabulary size is reached. This is the algorithm behind GPT-2's tokenizer.
* ``GPT2Tokenizer`` - OpenAI's pretrained GPT-2 BPE (50,257 tokens) through the
  ``tiktoken`` package. Used only as a reference point for comparison.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Pre-tokenization
# ---------------------------------------------------------------------------
# Before BPE runs, text is split into chunks so that merges never cross a word
# boundary (otherwise "dog." and "dog!" would become unrelated tokens).
# The pattern below mirrors GPT-2's split pattern but only uses Python's
# built-in ``re`` module:
#   contractions | optional space + letters | optional space + 1-3 digits |
#   optional space + punctuation/symbols | whitespace
# Every character matches exactly one branch, so "".join(chunks) == text.
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""


def visible(token: str) -> str:
    """Make whitespace visible when printing or plotting tokens."""
    return token.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")


# ---------------------------------------------------------------------------
# Character-level tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Maps every distinct character in the corpus to an integer id."""

    kind = "char"

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        """The 'vocabulary' is simply the sorted set of characters."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str, strict: bool = False) -> list[int]:
        """Text -> ids. Characters outside the vocabulary are dropped unless strict=True."""
        if strict:
            return [self.stoi[c] for c in text]
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def id_to_str(self, i: int) -> str:
        return self.itos[int(i)]

    def to_dict(self) -> dict:
        return {"type": self.kind, "chars": self.chars}

    @classmethod
    def from_dict(cls, d: dict) -> "CharTokenizer":
        return cls(d["chars"])

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"


# ---------------------------------------------------------------------------
# Byte-level BPE tokenizer (trained from scratch)
# ---------------------------------------------------------------------------
def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    a, b = pair
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level Byte-Pair Encoding.

    Ids 0-255 are raw bytes, so *any* text can be encoded (no unknown tokens).
    Every learned merge adds one new id: merge k creates id 256 + k, which is also
    its priority when encoding (earlier merges are applied first).
    """

    kind = "bpe"

    def __init__(self, merges: dict | None = None, pattern: str = SPLIT_PATTERN):
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self.merges: dict[tuple[int, int], int] = {
            tuple(pair): int(idx) for pair, idx in (merges or {}).items()
        }
        self.vocab = self._build_vocab()
        self._cache: dict[str, list[int]] = {}

    def _build_vocab(self) -> dict[int, bytes]:
        vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            vocab[idx] = vocab[a] + vocab[b]
        return vocab

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, text: str, vocab_size: int, pattern: str = SPLIT_PATTERN,
              verbose: bool = False) -> "BPETokenizer":
        """Learn `vocab_size - 256` merges from `text`.

        Efficient version of the textbook algorithm: instead of re-scanning the
        whole corpus after every merge, it (1) works on *unique* chunks weighted
        by frequency, (2) keeps a running count for every adjacent pair, and
        (3) only updates the chunks that contain the merged pair. A max-heap
        (with lazy deletion of stale entries) finds the most frequent pair.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
        num_merges = vocab_size - 256
        regex = re.compile(pattern)

        chunk_freq = Counter(regex.findall(text))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_freq]
        freqs = list(chunk_freq.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                pair_where[p].add(wi)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        vocab = {i: bytes([i]) for i in range(256)}
        report_every = max(1, num_merges // 10)

        for k in range(num_merges):
            # Pop until we find an entry whose count is still current.
            best = None
            while heap:
                neg_c, p = heapq.heappop(heap)
                if neg_c < 0 and pair_counts.get(p, 0) == -neg_c:
                    best = p
                    break
            if best is None:  # nothing left to merge
                if verbose:
                    print(f"Stopped early after {k} merges (no pairs left).")
                break

            new_id = 256 + k
            merges[best] = new_id
            vocab[new_id] = vocab[best[0]] + vocab[best[1]]

            changed: set[tuple[int, int]] = set()
            for wi in pair_where.pop(best, ()):
                w = words[wi]
                new_w = _merge(w, best, new_id)
                if len(new_w) == len(w):  # pair no longer present in this chunk
                    continue
                f = freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                for p in zip(new_w, new_w[1:]):
                    pair_counts[p] += f
                    changed.add(p)
                    pair_where[p].add(wi)
                words[wi] = new_w
            for p in changed:
                c = pair_counts[p]
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)
            pair_counts.pop(best, None)

            if verbose and ((k + 1) % report_every == 0 or k < 10):
                token = vocab[new_id].decode("utf-8", errors="replace")
                print(f"merge {k + 1:>5}/{num_merges}: {best} -> {new_id}  {visible(token)!r}")

        return cls(merges, pattern)

    # -- encoding / decoding ------------------------------------------------
    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        merges = self.merges
        while len(ids) >= 2:
            best, best_rank = None, None
            for p in zip(ids, ids[1:]):
                r = merges.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge(ids, best, best_rank)
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._cache
        for chunk in self._regex.findall(text):
            ids = cache.get(chunk)
            if ids is None:
                ids = self._encode_chunk(chunk)
                if len(cache) < 200_000:
                    cache[chunk] = ids
            out.extend(ids)
        return out

    def decode(self, ids) -> str:
        data = b"".join(self.vocab[int(i)] for i in ids)
        return data.decode("utf-8", errors="replace")

    def id_to_str(self, i: int) -> str:
        return self.vocab[int(i)].decode("utf-8", errors="replace")

    def merge_list(self) -> list[tuple[tuple[int, int], int]]:
        return sorted(self.merges.items(), key=lambda kv: kv[1])

    def to_dict(self) -> dict:
        return {"type": self.kind, "pattern": self.pattern,
                "merges": [[a, b] for (a, b), _ in self.merge_list()]}

    @classmethod
    def from_dict(cls, d: dict) -> "BPETokenizer":
        merges = {(a, b): 256 + i for i, (a, b) in enumerate(d["merges"])}
        return cls(merges, d.get("pattern", SPLIT_PATTERN))

    def __repr__(self) -> str:
        return f"BPETokenizer(vocab_size={self.vocab_size})"


# ---------------------------------------------------------------------------
# Pretrained GPT-2 tokenizer (reference only)
# ---------------------------------------------------------------------------
class GPT2Tokenizer:
    """OpenAI's GPT-2 byte-level BPE via `tiktoken` (pip install tiktoken)."""

    kind = "gpt2"

    def __init__(self):
        import tiktoken  # imported lazily so the package is optional

        self.enc = tiktoken.get_encoding("gpt2")

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self.enc.encode_ordinary(text)

    def decode(self, ids) -> str:
        return self.enc.decode([int(i) for i in ids])

    def id_to_str(self, i: int) -> str:
        return self.enc.decode_single_token_bytes(int(i)).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"type": self.kind}

    @classmethod
    def from_dict(cls, d: dict) -> "GPT2Tokenizer":
        return cls()

    def __repr__(self) -> str:
        return f"GPT2Tokenizer(vocab_size={self.vocab_size})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_TOKENIZERS = {"char": CharTokenizer, "bpe": BPETokenizer, "gpt2": GPT2Tokenizer}


def build_tokenizer(kind: str, text: str | None = None, vocab_size: int | None = None,
                    verbose: bool = False):
    """Create a tokenizer of the given kind, training it on `text` when needed."""
    if kind == "char":
        return CharTokenizer.train(text)
    if kind == "bpe":
        return BPETokenizer.train(text, vocab_size or 512, verbose=verbose)
    if kind == "gpt2":
        return GPT2Tokenizer()
    raise ValueError(f"unknown tokenizer kind: {kind!r} (choose from {list(_TOKENIZERS)})")


def tokenizer_from_dict(d: dict):
    return _TOKENIZERS[d["type"]].from_dict(d)


def save_tokenizer(tokenizer, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tokenizer.to_dict(), f)


def load_tokenizer(path):
    with open(path, encoding="utf-8") as f:
        return tokenizer_from_dict(json.load(f))
