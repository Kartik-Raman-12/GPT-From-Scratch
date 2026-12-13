"""
Phase 1 - Datasets
==================

Download a corpus, tokenize it, split it into train / validation (/ test), save
the token ids as compact binary files and serve random training batches.

On disk, every prepared dataset lives in ``data/<name>/``::

    train.bin, val.bin[, test.bin]   token ids stored as uint16 (vocab <= 65,535)
    tokenizer.json                   everything needed to rebuild the tokenizer
    meta.json                        vocab size + token / character / word counts per split

Datasets:
    shakespeare  Tiny Shakespeare (~1.1M characters). First 90% train, last 10% validation.
    wikitext2    WikiText-2 raw (~2M words of Wikipedia). Official train / validation / test splits.
"""

from __future__ import annotations

import json
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from . import DATA_DIR
from .tokenizer import build_tokenizer, load_tokenizer, save_tokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
WIKITEXT2_URLS = {
    split: "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
           f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    for split in ("train", "validation", "test")
}


# ---------------------------------------------------------------------------
# Raw corpora
# ---------------------------------------------------------------------------
def download(url: str, dest, verbose: bool = True) -> Path:
    """Download `url` to `dest` once (skipped if the file already exists)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Downloading {url}")
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "GPT-From-Scratch/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)
    tmp.replace(dest)
    return dest


def load_tiny_shakespeare(raw_dir=None) -> str:
    raw_dir = Path(raw_dir or DATA_DIR / "raw")
    path = download(TINY_SHAKESPEARE_URL, raw_dir / "tinyshakespeare.txt")
    return path.read_text(encoding="utf-8")


def load_wikitext2(raw_dir=None, verbose: bool = True) -> dict[str, str]:
    """WikiText-2 (raw) as {'train', 'validation', 'test'} -> text, cached as .txt files."""
    out_dir = Path(raw_dir or DATA_DIR / "raw") / "wikitext-2"
    paths = {split: out_dir / f"{split}.txt" for split in WIKITEXT2_URLS}
    if all(p.exists() for p in paths.values()):
        return {split: p.read_text(encoding="utf-8") for split, p in paths.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    try:  # 1) the Parquet files straight from the Hugging Face Hub (needs only pandas)
        import pandas as pd

        texts = {}
        for split, url in WIKITEXT2_URLS.items():
            parquet = download(url, out_dir / f"{split}.parquet", verbose)
            texts[split] = "".join(pd.read_parquet(parquet)["text"].tolist())
    except Exception as err:  # 2) fall back to the `datasets` library
        if verbose:
            print(f"Direct download failed ({err!r}); trying the `datasets` library ...")
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Could not download WikiText-2. Run `pip install datasets` and retry."
            ) from exc
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        texts = {split: "".join(ds[split]["text"]) for split in WIKITEXT2_URLS}

    for split, text in texts.items():
        paths[split].write_text(text, encoding="utf-8")
    return texts


def load_raw_splits(dataset: str, data_dir=None, val_fraction: float = 0.1,
                    verbose: bool = True) -> dict[str, str]:
    """Raw text for each split of a dataset."""
    raw_dir = Path(data_dir or DATA_DIR) / "raw"
    if dataset == "shakespeare":
        text = load_tiny_shakespeare(raw_dir)
        n = int(len(text) * (1 - val_fraction))
        return {"train": text[:n], "val": text[n:]}
    if dataset == "wikitext2":
        wt = load_wikitext2(raw_dir, verbose)
        return {"train": wt["train"], "val": wt["validation"], "test": wt["test"]}
    raise ValueError(f"unknown dataset {dataset!r}; choose 'shakespeare' or 'wikitext2'")


# ---------------------------------------------------------------------------
# Tokenize + save
# ---------------------------------------------------------------------------
def prepare_dataset(dataset: str = "shakespeare", tokenizer: str = "char",
                    vocab_size: int | None = None, name: str | None = None,
                    data_dir=None, val_fraction: float = 0.1, force: bool = False,
                    verbose: bool = True) -> dict:
    """Tokenize a corpus and write data/<name>/{train,val[,test]}.bin + tokenizer + meta.

    The character vocabulary is built from all splits (it is just the alphabet);
    BPE merges are learned on the training split only, so the validation text
    never influences the tokenizer.
    """
    data_dir = Path(data_dir or DATA_DIR)
    name = name or f"{dataset}_{tokenizer}"
    out = data_dir / name
    if not force and (out / "meta.json").exists():
        meta = load_meta(name, data_dir)
        if verbose:
            print(f"'{name}' is already prepared: vocab_size={meta['vocab_size']}, "
                  f"tokens={meta['n_tokens']}")
        return meta

    splits = load_raw_splits(dataset, data_dir, val_fraction, verbose)
    t0 = time.time()
    fit_text = "".join(splits.values()) if tokenizer == "char" else splits["train"]
    tok = build_tokenizer(tokenizer, fit_text, vocab_size, verbose=verbose)
    if tok.vocab_size > 65535:
        raise ValueError("vocab_size must fit in uint16")

    out.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "dataset": dataset, "tokenizer": tokenizer,
            "vocab_size": tok.vocab_size, "dtype": "uint16",
            "n_tokens": {}, "n_chars": {}, "n_words": {}}
    for split, text in splits.items():
        ids = np.array(tok.encode(text), dtype=np.uint16)
        ids.tofile(out / f"{split}.bin")
        meta["n_tokens"][split] = int(ids.size)
        meta["n_chars"][split] = len(text)
        meta["n_words"][split] = len(text.split())
    save_tokenizer(tok, out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if verbose:
        print(f"Prepared '{name}' in {time.time() - t0:.1f}s: vocab_size={tok.vocab_size}, "
              f"tokens={meta['n_tokens']}")
    return meta


# The datasets used across the notebooks: name -> (corpus, tokenizer, vocab size)
KNOWN_DATASETS = {
    "shakespeare_char": ("shakespeare", "char", None),
    "shakespeare_bpe": ("shakespeare", "bpe", 512),
    "wikitext2_bpe": ("wikitext2", "bpe", 4096),
}


def ensure_dataset(name: str, data_dir=None, verbose: bool = False) -> dict:
    """Prepare one of KNOWN_DATASETS if it isn't on disk yet; return its meta."""
    if name not in KNOWN_DATASETS:
        return load_meta(name, data_dir)
    dataset, tokenizer, vocab_size = KNOWN_DATASETS[name]
    return prepare_dataset(dataset, tokenizer, vocab_size, name=name, data_dir=data_dir,
                           verbose=verbose)


def load_meta(name: str, data_dir=None) -> dict:
    path = Path(data_dir or DATA_DIR) / name / "meta.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run notebooks/01_dataset_tokenization.ipynb "
            f"(or src.data.prepare_dataset) first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset_tokenizer(name: str, data_dir=None):
    return load_tokenizer(Path(data_dir or DATA_DIR) / name / "tokenizer.json")


def load_tokens(name: str, split: str, device="cpu", data_dir=None) -> torch.Tensor:
    """Load one split as a 1-D LongTensor (small datasets fit comfortably in GPU memory)."""
    path = Path(data_dir or DATA_DIR) / name / f"{split}.bin"
    ids = np.fromfile(path, dtype=np.uint16).astype(np.int64)
    return torch.from_numpy(ids).to(device)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def get_batch(data: torch.Tensor, block_size: int, batch_size: int):
    """Sample `batch_size` random windows of length `block_size` from `data`.

    For a window starting at i:   x = data[i : i+T]     (the context)
                                  y = data[i+1 : i+T+1] (the next token at every position)
    so one window holds T training examples: predict y[t] from x[0..t].
    """
    ix = torch.randint(len(data) - block_size, (batch_size,), device=data.device)
    offsets = torch.arange(block_size + 1, device=data.device)
    window = data[ix.unsqueeze(1) + offsets]  # (B, T+1)
    return window[:, :-1].contiguous(), window[:, 1:].contiguous()
