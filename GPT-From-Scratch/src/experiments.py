"""
Phase 7 - Experiments and analysis
==================================

A controlled comparison changes ONE setting at a time: every variant trains on
the same data, with the same seed, for the same number of iterations, and the
same metrics are recorded:

    training loss, validation loss, perplexity, bits per character,
    training time, throughput, number of parameters, and text-generation
    quality (valid-word rate, distinct-2, rep-4 on fixed-seed samples).

Results are written to experiments/<name>/ (results.csv, results.json,
val_loss_curves.png) and the loss-curve figure is copied to results/loss_curves/.
"""

from __future__ import annotations

import gc
import json
import math
import shutil
from dataclasses import asdict, dataclass, field, fields, replace

import pandas as pd
import torch

from . import EXPERIMENTS_DIR, RESULTS_DIR
from .data import load_meta, load_raw_splits, load_tokens
from .generate import TextReference, analyze_text, generate_samples
from .model import GPTConfig
from .train import (TrainConfig, autocast_context, bits_per_character, evaluate,
                    resolve_dtype, train)
from .visualize import plot_curves

_MODEL_FIELDS = {f.name for f in fields(GPTConfig)}
_TRAIN_FIELDS = {f.name for f in fields(TrainConfig)}


def apply_overrides(model_cfg: GPTConfig, train_cfg: TrainConfig, overrides: dict):
    """Split `overrides` between the model and the training config."""
    m = {k: v for k, v in overrides.items() if k in _MODEL_FIELDS}
    t = {k: v for k, v in overrides.items() if k in _TRAIN_FIELDS}
    unknown = set(overrides) - set(m) - set(t)
    if unknown:
        raise KeyError(f"unknown settings: {sorted(unknown)}")
    return replace(model_cfg, **m), replace(train_cfg, **t)


_REFERENCES: dict[str, TextReference] = {}


def training_reference(dataset_name: str) -> TextReference:
    """Word vocabulary / 4-grams of a dataset's training split (cached)."""
    if dataset_name not in _REFERENCES:
        meta = load_meta(dataset_name)
        train_text = load_raw_splits(meta["dataset"], verbose=False)["train"]
        _REFERENCES[dataset_name] = TextReference(train_text)
    return _REFERENCES[dataset_name]


@dataclass
class ExperimentResult:
    name: str
    table: pd.DataFrame                              # one row per variant
    histories: dict = field(default_factory=dict)    # label -> loss history
    samples: dict = field(default_factory=dict)      # label -> generated text
    extras: dict = field(default_factory=dict)       # label -> whatever `analyze` returned
    figure: object = None                            # validation-loss curves


def run_experiment(name: str, base_model: GPTConfig, base_train: TrainConfig, variants: dict,
                   question: str = "", analyze=None, sample_prompt: str = "\n",
                   sample_tokens: int = 500, n_samples: int = 3, temperature: float = 0.8,
                   sample_seed: int = 1234, verbose: bool = True) -> ExperimentResult:
    """Train every variant in `variants` ({label: {setting: value}}) and collect metrics.

    `analyze(label, model, result)` is an optional hook called while each trained
    model is still in memory; whatever it returns is stored in `extras[label]`.
    """
    out_dir = EXPERIMENTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(base_train.dataset)
    reference = training_reference(base_train.dataset)

    rows, histories, samples, extras = [], {}, {}, {}
    for label, overrides in variants.items():
        label = str(label)
        mcfg, tcfg = apply_overrides(base_model, base_train, overrides)
        tcfg = replace(tcfg, save_checkpoints=False, restore_best=True)
        if verbose:
            print(f"\n=== {name} | {label} | {overrides} ===")
        res = train(mcfg, tcfg, verbose=verbose)
        model, device = res["model"], res["device"]
        ctx = autocast_context(device, resolve_dtype(device, tcfg.dtype))

        val_data = load_tokens(tcfg.dataset, "val", device)
        full = evaluate(model, val_data, ctx=ctx)
        texts = generate_samples(model, res["tokenizer"], sample_prompt, n_samples,
                                 sample_tokens, temperature, seed=sample_seed)
        quality = pd.DataFrame([analyze_text(t, reference) for t in texts]).mean().to_dict()

        h = res["history"]
        best_idx = h["iter"].index(res["best_iter"])
        rows.append({
            "variant": label,
            **overrides,
            "params": res["n_params"],
            "params_non_embedding": res["n_params_non_embedding"],
            "train_loss": h["train_loss"][best_idx],
            "val_loss": res["best_val_loss"],
            "val_loss_full": full["loss"],
            "val_ppl": full["perplexity"],
            "val_bpc": bits_per_character(full["loss"], meta),
            "best_iter": res["best_iter"],
            "train_time_sec": res["train_time_sec"],
            "tokens_per_sec": res["tokens_per_sec"],
            **quality,
        })
        histories[label] = h
        samples[label] = texts[0]
        if analyze is not None:
            extras[label] = analyze(label, model, res)
        del model, res, val_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "results.csv", index=False)
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({"name": name, "question": question,
                   "base_model_config": asdict(base_model),
                   "base_train_config": asdict(base_train),
                   "variants": {str(k): v for k, v in variants.items()},
                   "results": rows, "histories": histories, "samples": samples,
                   "extras": extras}, f, indent=1, default=str)

    fig = plot_curves(histories, title=f"{name.replace('_', ' ').capitalize()}: validation loss",
                      skip_first=True, save_path=out_dir / "val_loss_curves.png")
    (RESULTS_DIR / "loss_curves").mkdir(parents=True, exist_ok=True)
    shutil.copy(out_dir / "val_loss_curves.png", RESULTS_DIR / "loss_curves" / f"{name}.png")
    return ExperimentResult(name, table, histories, samples, extras, fig)


def load_experiment(name: str) -> dict:
    """Reload saved results (no retraining needed)."""
    with open(EXPERIMENTS_DIR / name / "results.json", encoding="utf-8") as f:
        return json.load(f)


def describe(table: pd.DataFrame, metric: str = "val_ppl", lower_is_better: bool = True) -> str:
    """One-sentence, data-driven summary of an experiment table."""
    best_i = table[metric].idxmin() if lower_is_better else table[metric].idxmax()
    worst_i = table[metric].idxmax() if lower_is_better else table[metric].idxmin()
    best, worst = table.loc[best_i], table.loc[worst_i]
    change = abs(worst[metric] - best[metric]) / abs(worst[metric])
    return (f"Best: {best['variant']} ({metric} = {best[metric]:.3f}); worst: {worst['variant']} "
            f"({worst[metric]:.3f}) - a {change:.1%} difference.")


@torch.no_grad()
def attention_distance(model, data: torch.Tensor, n_windows: int = 16, seed: int = 0):
    """Mean distance (in tokens) between each query and the keys it attends to,
    for every layer and head -> tensor (n_layer, n_head). Small = local heads
    (previous few tokens); large = heads that look far back."""
    model.eval()
    T = model.config.block_size
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, data.numel() - T - 1, (n_windows,), generator=g)
    x = data[(starts.unsqueeze(1) + torch.arange(T)).to(data.device)]
    _, _, maps = model(x, return_attn=True)                     # L x (B, H, T, T)
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    dist = (pos.view(T, 1) - pos.view(1, T)).clamp(min=0)       # query i - key j
    return torch.stack([(w.float() * dist).sum(-1).mean(dim=(0, 2)) for w in maps]).cpu()


def markdown_table(df: pd.DataFrame, columns: list[str], formats: dict | None = None,
                   headers: dict | None = None) -> str:
    """Small Markdown table (no extra dependencies) for results/summary.md."""
    formats, headers = formats or {}, headers or {}
    lines = ["| " + " | ".join(headers.get(c, c) for c in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in columns:
            v, fmt = row[c], formats.get(c)
            ok = isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))
            cells.append(fmt.format(v) if fmt and ok else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
