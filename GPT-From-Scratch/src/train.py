"""
Phase 5 - Model training
========================

Objective - next-token prediction with the cross-entropy loss

    loss = -(1 / (B*T)) * sum_{b,t} log p(x[b, t+1] | x[b, 0..t])
    perplexity = exp(loss)         bits per character = loss * tokens / (chars * ln 2)

* Optimiser: AdamW (Adam + decoupled weight decay); decay only on 2-D weights.
* Learning rate: linear warm-up, then cosine decay down to `min_lr`.
* Gradient clipping at `grad_clip` (global norm).
* Mixed precision on GPU: float16 + gradient scaling on a T4, bfloat16 on A100 / L4.
* Checkpoints: `best.pt` (lowest validation loss, weights only) and `last.pt`
  (full state incl. optimiser, so an interrupted Colab run can `resume`), written
  every `checkpoint_interval` steps and at the end of training.

Command line (from the project root):
    python -m src.train --preset shakespeare_char
    python -m src.train --preset shakespeare_char --max_iters 2000 --n_layer 4 --resume
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from . import CHECKPOINT_DIR, PROJECT_ROOT
from .data import get_batch, load_dataset_tokenizer, load_meta, load_tokens
from .model import GPT, GPTConfig


@dataclass
class TrainConfig:
    dataset: str = "shakespeare_char"   # folder name inside data/
    out_dir: str | None = None          # default: checkpoints/<dataset>
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 100               # batches averaged per loss estimate
    log_interval: int = 50
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    lr_decay_iters: int | None = None   # default: max_iters
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.99
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"                # auto | cuda | cpu | mps
    dtype: str = "auto"                 # auto | float32 | float16 | bfloat16
    compile: bool = False               # torch.compile (faster on recent GPUs, slow first step)
    save_checkpoints: bool = True
    checkpoint_interval: int = 1000     # how often last.pt is written
    resume: bool = False
    early_stopping_patience: int | None = None   # evals without improvement before stopping
    restore_best: bool = True           # return the best (not the last) weights

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


# Ready-made configurations. "shakespeare_char" is the classic "baby GPT"
# (~10.7M parameters) - about 10-20 minutes on a free Colab T4.
PRESETS = {
    "shakespeare_char": {
        "model": dict(block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.2),
        "train": dict(dataset="shakespeare_char", batch_size=64, max_iters=5000,
                      eval_interval=250, eval_iters=200, learning_rate=1e-3, min_lr=1e-4,
                      warmup_iters=100, beta2=0.99),
    },
    "shakespeare_bpe": {
        "model": dict(block_size=128, n_layer=6, n_head=6, n_embd=384, dropout=0.2),
        "train": dict(dataset="shakespeare_bpe", batch_size=64, max_iters=3000,
                      eval_interval=250, eval_iters=100, learning_rate=1e-3, min_lr=1e-4,
                      warmup_iters=100, beta2=0.99, early_stopping_patience=4),
    },
    "wikitext2_bpe": {
        "model": dict(block_size=256, n_layer=6, n_head=6, n_embd=384, dropout=0.2),
        "train": dict(dataset="wikitext2_bpe", batch_size=32, max_iters=5000,
                      eval_interval=250, eval_iters=100, learning_rate=6e-4, min_lr=6e-5,
                      warmup_iters=200, beta2=0.99, early_stopping_patience=4),
    },
    # Tiny settings that finish in a few minutes on a CPU (used when no GPU is found).
    "cpu_quick": {
        "model": dict(block_size=64, n_layer=4, n_head=4, n_embd=128, dropout=0.1),
        "train": dict(batch_size=32, max_iters=1000, eval_interval=100, eval_iters=20,
                      learning_rate=2e-3, min_lr=2e-4, warmup_iters=50, beta2=0.99),
    },
}


def get_preset(name: str, **overrides):
    """(GPTConfig, TrainConfig) for a preset; keyword overrides go to whichever config owns them."""
    p = PRESETS[name]
    model_kw, train_kw = dict(p["model"]), dict(p["train"])
    model_fields = {f.name for f in fields(GPTConfig)}
    train_fields = {f.name for f in fields(TrainConfig)}
    for k, v in overrides.items():
        if k in model_fields:
            model_kw[k] = v
        elif k in train_fields:
            train_kw[k] = v
        else:
            raise KeyError(f"unknown setting {k!r}")
    return GPTConfig(**model_kw), TrainConfig(**train_kw)


# ---------------------------------------------------------------------------
# Device / precision helpers
# ---------------------------------------------------------------------------
def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype: str = "auto") -> torch.dtype:
    if dtype == "auto":
        if device == "cuda":
            major, _ = torch.cuda.get_device_capability()
            return torch.bfloat16 if major >= 8 else torch.float16   # T4 (sm75) -> float16
        return torch.float32
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16}[dtype]


def autocast_context(device: str, dtype: torch.dtype):
    if device == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def get_lr(it: int, learning_rate: float, min_lr: float, warmup_iters: int,
           lr_decay_iters: int) -> float:
    """Linear warm-up for `warmup_iters`, cosine decay until `lr_decay_iters`, then flat."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it >= lr_decay_iters:
        return min_lr
    progress = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))       # 1 -> 0
    return min_lr + coeff * (learning_rate - min_lr)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss(model, splits: dict, block_size: int, batch_size: int, eval_iters: int,
                  ctx=None) -> dict:
    """Mean loss over `eval_iters` random batches for each split (fast, slightly noisy)."""
    ctx = ctx or nullcontext()
    was_training = model.training
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.empty(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train(was_training)
    return out


@torch.no_grad()
def evaluate(model, data: torch.Tensor, block_size: int | None = None, batch_size: int = 16,
             stride: int | None = None, ctx=None, max_windows: int | None = None) -> dict:
    """Deterministic loss over (almost) every token of `data`.

    Windows of `block_size` tokens start every `stride` tokens. With the default
    stride = block_size the windows don't overlap; a smaller stride gives every
    scored token at least (block_size - stride) tokens of context, the usual way to
    report perplexity. Each target token is scored exactly once.
    """
    ctx = ctx or nullcontext()
    block_size = block_size or model.config.block_size
    stride = min(stride or block_size, block_size)
    was_training = model.training
    model.eval()

    starts = list(range(0, data.numel() - block_size, stride))
    if max_windows:
        starts = starts[:max_windows]
    offsets = torch.arange(block_size + 1, device=data.device)
    first_scored = block_size - stride   # positions already scored by the previous window
    total_nll, total_count = 0.0, 0
    for i in range(0, len(starts), batch_size):
        s = torch.tensor(starts[i:i + batch_size], device=data.device)
        window = data[s.unsqueeze(1) + offsets]
        x, y = window[:, :-1], window[:, 1:]
        with ctx:
            logits, _ = model(x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                              reduction="none").view(len(s), block_size)
        keep = torch.ones_like(nll, dtype=torch.bool)
        keep[:, :first_scored] = False
        if i == 0:
            keep[0] = True      # the very first window scores all of its positions
        total_nll += nll[keep].sum().item()
        total_count += int(keep.sum().item())
    model.train(was_training)
    loss = total_nll / max(total_count, 1)
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": total_count}


@torch.no_grad()
def loss_by_position(model, data: torch.Tensor, block_size: int | None = None,
                     n_windows: int = 256, batch_size: int = 32, ctx=None, seed: int = 0):
    """Average loss at each position 0..block_size-1 of the context window.

    Position t is predicted from t+1 tokens of context, so this curve shows how much
    the model gains from a longer context."""
    ctx = ctx or nullcontext()
    block_size = block_size or model.config.block_size
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, data.numel() - block_size - 1, (n_windows,), generator=g)
    offsets = torch.arange(block_size + 1)
    total = torch.zeros(block_size)
    for i in range(0, n_windows, batch_size):
        window = data[(starts[i:i + batch_size].unsqueeze(1) + offsets).to(data.device)]
        x, y = window[:, :-1], window[:, 1:]
        with ctx:
            logits, _ = model(x)
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                              reduction="none").view(len(x), block_size)
        total += nll.sum(0).cpu()
    model.train(was_training)
    return (total / n_windows).tolist()


def bits_per_character(loss: float, meta: dict, split: str = "val") -> float:
    """Convert a per-token loss (nats) into bits per character - comparable across tokenizers."""
    return loss * meta["n_tokens"][split] / meta["n_chars"][split] / math.log(2)


def word_perplexity(loss: float, meta: dict, split: str = "val") -> float:
    """Per-word perplexity: total NLL of the split divided by its number of words."""
    return math.exp(loss * meta["n_tokens"][split] / meta["n_words"][split])


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def _atomic_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _resolve_out_dir(cfg: TrainConfig) -> Path:
    if cfg.out_dir is None:
        return CHECKPOINT_DIR / cfg.dataset
    p = Path(cfg.out_dir)
    return p if p.is_absolute() else PROJECT_ROOT / p


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(model_config, train_config, verbose: bool = True) -> dict:
    """Train a GPT and return a dict with the model, its tokenizer, the loss history
    and summary numbers (best validation loss, training time, parameter count...)."""
    mcfg = model_config if isinstance(model_config, GPTConfig) else GPTConfig.from_dict(model_config)
    cfg = train_config if isinstance(train_config, TrainConfig) else TrainConfig.from_dict(train_config)

    device = resolve_device(cfg.device)
    dtype = resolve_dtype(device, cfg.dtype)
    ctx = autocast_context(device, dtype)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    meta = load_meta(cfg.dataset)
    tokenizer = load_dataset_tokenizer(cfg.dataset)
    mcfg = replace(mcfg, vocab_size=meta["vocab_size"])
    train_data = load_tokens(cfg.dataset, "train", device)
    val_data = load_tokens(cfg.dataset, "val", device)
    out_dir = _resolve_out_dir(cfg)
    lr_decay_iters = cfg.lr_decay_iters or cfg.max_iters

    model = GPT(mcfg).to(device)
    optimizer = model.configure_optimizer(cfg.learning_rate, cfg.weight_decay,
                                          (cfg.beta1, cfg.beta2), device)
    scaler = make_grad_scaler(enabled=(dtype == torch.float16))

    history = {"iter": [], "train_loss": [], "val_loss": [], "lr": [], "time": [],
               "step_iter": [], "step_loss": []}
    start_iter, best_val, best_iter, train_time = 0, float("inf"), 0, 0.0
    best_state = None

    if cfg.resume and (out_dir / "last.pt").exists():
        ckpt = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_iter, history = ckpt["iter"], ckpt["history"]
        best_val, best_iter = ckpt["best_val_loss"], ckpt.get("best_iter", 0)
        train_time = ckpt.get("train_time", 0.0)
        if verbose:
            print(f"Resumed from {out_dir / 'last.pt'} at iteration {start_iter}")
        if (out_dir / "best.pt").exists():
            best_state = torch.load(out_dir / "best.pt", map_location="cpu",
                                    weights_only=False)["model"]

    run_model = torch.compile(model) if cfg.compile else model

    def checkpoint(it, state, with_optimizer):
        ckpt = {"model": state, "model_config": asdict(mcfg),
                "train_config": asdict(cfg), "dataset_meta": meta,
                "tokenizer": tokenizer.to_dict(), "iter": it, "best_val_loss": best_val,
                "best_iter": best_iter, "history": history, "train_time": train_time}
        if with_optimizer:
            ckpt["optimizer"] = optimizer.state_dict()
            ckpt["scaler"] = scaler.state_dict()
        return ckpt

    n_params = model.num_params()
    tokens_per_iter = cfg.batch_size * mcfg.block_size
    if verbose:
        print(f"GPT with {n_params / 1e6:.2f}M parameters | dataset '{cfg.dataset}' "
              f"(vocab {mcfg.vocab_size}) | device {device} ({str(dtype).replace('torch.', '')}) "
              f"| {tokens_per_iter:,} tokens/iter | {cfg.max_iters} iterations")

    time_at_start = train_time
    evals_without_improvement = 0
    best_dirty = False          # best weights changed since best.pt was last written
    it = start_iter
    resumed_at = start_iter if start_iter > 0 else -1   # that iteration was already evaluated
    finished = start_iter >= cfg.max_iters
    if finished and verbose:
        print("The checkpoint already reached max_iters - nothing left to train.")
    model.train()
    t_last = time.perf_counter()
    while not finished:
        lr = get_lr(it, cfg.learning_rate, cfg.min_lr, cfg.warmup_iters, lr_decay_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ---- evaluation -------------------------------------------------
        if (it % cfg.eval_interval == 0 or it >= cfg.max_iters) and it != resumed_at:
            if device == "cuda":
                torch.cuda.synchronize()
            train_time += time.perf_counter() - t_last
            losses = estimate_loss(run_model, {"train": train_data, "val": val_data},
                                   mcfg.block_size, cfg.batch_size, cfg.eval_iters, ctx)
            for key, value in (("iter", it), ("train_loss", losses["train"]),
                               ("val_loss", losses["val"]), ("lr", lr), ("time", train_time)):
                history[key].append(value)
            improved = losses["val"] < best_val
            if improved:
                best_val, best_iter, evals_without_improvement = losses["val"], it, 0
                if cfg.restore_best or cfg.save_checkpoints:   # keep the best weights in memory
                    best_state = {k: v.detach().to("cpu", copy=True)
                                  for k, v in model.state_dict().items()}
                    best_dirty = True
            else:
                evals_without_improvement += 1
            if verbose:
                print(f"iter {it:>5} | train loss {losses['train']:.4f} | val loss "
                      f"{losses['val']:.4f} (ppl {math.exp(losses['val']):6.2f})"
                      f"{' *' if improved else '  '} | lr {lr:.2e} | {train_time:6.1f}s")
            done = it >= cfg.max_iters
            stop = (cfg.early_stopping_patience is not None
                    and evals_without_improvement >= cfg.early_stopping_patience)
            # Checkpoints are written every `checkpoint_interval` steps and at the end, not at
            # every improvement: fewer large writes to Google Drive.
            if cfg.save_checkpoints and (done or stop or (
                    it > start_iter and it % cfg.checkpoint_interval == 0)):
                if best_dirty:
                    _atomic_save(checkpoint(best_iter, best_state, with_optimizer=False),
                                 out_dir / "best.pt")
                    best_dirty = False
                if it > start_iter:
                    _atomic_save(checkpoint(it, model.state_dict(), with_optimizer=True),
                                 out_dir / "last.pt")
            if stop and verbose:
                print(f"Early stopping: no improvement for {cfg.early_stopping_patience} evaluations.")
            if done or stop:
                break
            t_last = time.perf_counter()

        # ---- one optimisation step ---------------------------------------
        x, y = get_batch(train_data, mcfg.block_size, cfg.batch_size)
        with ctx:
            _, loss = run_model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if it % cfg.log_interval == 0:
            history["step_iter"].append(it)
            history["step_loss"].append(loss.item())
        it += 1

    if cfg.restore_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    iters_run = it - start_iter
    run_time = max(train_time - time_at_start, 1e-9)
    if verbose:
        print(f"Done: best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}) at iteration "
              f"{best_iter} | training time {train_time / 60:.1f} min | "
              f"{iters_run * tokens_per_iter / run_time:,.0f} tokens/s")
    return {
        "model": model, "tokenizer": tokenizer, "history": history, "meta": meta,
        "best_val_loss": best_val, "best_iter": best_iter, "iters": it,
        "train_time_sec": train_time, "tokens_per_sec": iters_run * tokens_per_iter / run_time,
        "n_params": n_params, "n_params_non_embedding": model.num_params(non_embedding=True),
        "device": device, "dtype": str(dtype).replace("torch.", ""),
        "model_config": asdict(mcfg), "train_config": asdict(cfg),
        "checkpoint": str(out_dir / "best.pt") if cfg.save_checkpoints else None,
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train a GPT from scratch")
    parser.add_argument("--preset", default="shakespeare_char", choices=sorted(PRESETS))
    for f in fields(GPTConfig) + fields(TrainConfig):
        if f.name == "vocab_size":
            continue
        kind = {"int": int, "float": float, "str": str, "bool": None}.get(
            str(f.type).replace(" | None", ""), str)
        if kind is None:  # booleans: --resume true/false
            parser.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"))
        else:
            parser.add_argument(f"--{f.name}", type=kind)
    args = vars(parser.parse_args())
    preset = args.pop("preset")
    overrides = {k: v for k, v in args.items() if v is not None}
    model_cfg, train_cfg = get_preset(preset, **overrides)
    result = train(model_cfg, train_cfg)
    summary = {k: v for k, v in result.items() if k not in ("model", "tokenizer", "history", "meta")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
