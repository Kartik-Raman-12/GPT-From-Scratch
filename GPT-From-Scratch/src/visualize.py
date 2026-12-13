"""
Plotting helpers: loss curves, learning-rate schedule, attention maps and
experiment charts. One consistent style for every figure in the project.

Colours: a fixed categorical order (series 1 = blue, 2 = orange, 3 = aqua, ...)
so the same variant keeps the same colour across charts; attention maps use a
single-hue blue ramp (white = 0, dark blue = high attention).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from .tokenizer import visible

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e8e8e8", "#b3b3b3"
ATTN_CMAP = LinearSegmentedColormap.from_list(
    "attention_blue",
    ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "sequential_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
# Diverging: blue (negative) <-> neutral grey (0) <-> red (positive)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "diverging_blue_red", ["#1757ac", "#519ced", "#efefef", "#f08a8b", "#c0282a"]
)


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "lines.linewidth": 2.0, "legend.frameon": False, "font.size": 10,
    })


def _finish(fig, save_path):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path)
    return fig


def _numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------
def plot_loss_curves(history: dict, title: str = "Training and validation loss",
                     save_path=None, ax=None):
    """Train / validation loss against iteration, with the best validation point marked."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.5, 4.2))
    if history.get("step_iter"):
        ax.plot(history["step_iter"], history["step_loss"], color=SERIES[0], alpha=0.25,
                linewidth=1, label="train (single batch)")
    ax.plot(history["iter"], history["train_loss"], color=SERIES[0], label="train")
    ax.plot(history["iter"], history["val_loss"], color=SERIES[1], label="validation")
    i = int(np.argmin(history["val_loss"]))
    best_it, best = history["iter"][i], history["val_loss"][i]
    ax.scatter([best_it], [best], s=70, color=SERIES[1], edgecolor="white", linewidth=2, zorder=5)
    near_right = best_it > 0.6 * max(history["iter"])
    ax.annotate(f"best val {best:.3f} (iter {best_it})", (best_it, best),
                textcoords="offset points", xytext=(-6 if near_right else 6, 12),
                ha="right" if near_right else "left", fontsize=9, color=TEXT)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cross-entropy loss (nats / token)")
    ax.set_title(title)
    ax.legend()
    return _finish(fig, save_path)


def plot_lr_schedule(iters, lrs, title: str = "Learning-rate schedule", save_path=None):
    set_style()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(iters, lrs, color=SERIES[0])
    ax.set_xlabel("iteration")
    ax.set_ylabel("learning rate")
    ax.set_title(title)
    return _finish(fig, save_path)


def plot_curves(histories: dict, key: str = "val_loss", title: str = "Validation loss",
                ylabel: str = "validation loss (nats / token)", x_key: str = "iter",
                xlabel: str = "iteration", logx: bool = False, skip_first: bool = False,
                save_path=None, ax=None):
    """Overlay one metric for several runs (one line per variant, fixed colour order).
    `skip_first` drops the first point (the untrained loss) so the differences that
    matter aren't squashed by the y-axis range."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.5, 4.2))
    start = 1 if skip_first else 0
    for i, (label, h) in enumerate(histories.items()):
        color = SERIES[i % len(SERIES)]
        ax.plot(h[x_key][start:], h[key][start:], color=color, label=str(label))
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _finish(fig, save_path)


# ---------------------------------------------------------------------------
# Experiment summaries
# ---------------------------------------------------------------------------
def plot_bars(labels, values, title: str = "", ylabel: str = "", fmt: str = "{:.3f}",
              save_path=None, ax=None, color: str = SERIES[0]):
    """Single-series bar chart with the value printed above each bar."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.5, 3.8))
    labels = [str(l) for l in labels]
    bars = ax.bar(labels, values, color=color, width=0.6, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.15)
    return _finish(fig, save_path)


def plot_lines(x, series: dict, title: str = "", xlabel: str = "", ylabel: str = "",
               logx: bool = False, logy: bool = False, save_path=None, ax=None,
               markers: bool = True):
    """Several metrics (each its own line) against one x axis - all on ONE y scale."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.5, 3.8))
    for i, (name, ys) in enumerate(series.items()):
        ax.plot(x, ys, color=SERIES[i % len(SERIES)], marker="o" if markers else None,
                markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=name)
    if logx:
        ax.set_xscale("log")
        if len(x) <= 12:   # label the actual x values instead of powers of ten
            ax.set_xticks(list(x), [f"{v:g}" for v in x])
            ax.xaxis.set_minor_locator(plt.NullLocator())
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(series) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    return _finish(fig, save_path)


def _count_label(v, _pos=None) -> str:
    """1500 -> '1.5K', 2_000_000 -> '2M' (for parameter-count axes)."""
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:g}{suffix}"
    return f"{v:g}"


def plot_scatter_labeled(x, y, labels, title: str = "", xlabel: str = "", ylabel: str = "",
                         logx: bool = False, count_axis: bool = False, save_path=None, ax=None):
    """One series of points, each labelled directly (no legend needed).
    `count_axis=True` writes x ticks as 100K / 1M (for parameter counts)."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.5, 4))
    ax.plot(x, y, color=SERIES[0], linewidth=1.2, alpha=0.5)
    ax.scatter(x, y, s=70, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
    for xi, yi, label in zip(x, y, labels):
        ax.annotate(str(label), (xi, yi), textcoords="offset points", xytext=(7, 6), fontsize=9)
    if logx:
        ax.set_xscale("log")
    if count_axis:
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(_count_label))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(x=0.12, y=0.15)
    return _finish(fig, save_path)


def plot_grouped_bars(categories, series: dict, title: str = "", ylabel: str = "",
                      save_path=None, ax=None):
    """Grouped bars: x = categories, one colour per series (<= 4 series recommended)."""
    set_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(9, 3.8))
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(categories))
    for i, (name, values) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * width, values, width=width, color=SERIES[i % len(SERIES)],
               edgecolor="white", linewidth=1.5, label=name)
    labels = [str(c).replace(", ", "\n") for c in categories]   # wrap long labels
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))   # outside, never covers a bar
    return _finish(fig, save_path)


def plot_heatmap(matrix, row_labels, col_labels, title: str = "", cbar_label: str = "",
                 fmt: str = "{:.1f}", xlabel: str = "", ylabel: str = "", save_path=None):
    """Annotated single-hue heatmap (darker = larger)."""
    set_style()
    m = _numpy(matrix)
    fig, ax = plt.subplots(figsize=(0.9 * m.shape[1] + 2.2, 0.6 * m.shape[0] + 1.4))
    im = ax.imshow(m, cmap=SEQUENTIAL_CMAP, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(m.shape[1]), col_labels)
    ax.set_yticks(range(m.shape[0]), row_labels)
    for spine in ax.spines.values():
        spine.set_visible(False)
    threshold = m.min() + 0.55 * (m.max() - m.min())
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if m[i, j] > threshold else TEXT)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    return _finish(fig, save_path)


# ---------------------------------------------------------------------------
# Attention maps
# ---------------------------------------------------------------------------
def plot_attention(weights, tokens=None, title: str = "Attention weights", ncols: int = 4,
                   head_labels=None, save_path=None, gamma: float = 0.5):
    """Heatmaps of attention weights.

    weights: (T, T) or (n_head, T, T); row = query position, column = key position.
    tokens:  optional list of token strings used as tick labels (shown when T <= 48).
    A square-root colour scale (gamma=0.5) keeps small weights visible.
    """
    set_style()
    w = _numpy(weights)
    if w.ndim == 2:
        w = w[None]
    H, T, _ = w.shape
    ncols = min(ncols, H)
    nrows = int(np.ceil(H / ncols))
    size = 3.2 if T <= 48 else 2.6
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols + 0.8, size * nrows + 0.6),
                             squeeze=False, layout="constrained")
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=1.0)
    im = None
    for h in range(nrows * ncols):
        ax = axes[h // ncols][h % ncols]
        ax.grid(False)
        if h >= H:
            ax.axis("off")
            continue
        im = ax.imshow(w[h], cmap=ATTN_CMAP, norm=norm, interpolation="nearest")
        ax.set_title(head_labels[h] if head_labels else (f"head {h}" if H > 1 else ""),
                     fontsize=10)
        if tokens is not None and T <= 48:
            labels = [visible(t) for t in tokens]
            ax.set_xticks(range(T), labels, rotation=90, fontsize=7)
            ax.set_yticks(range(T), labels, fontsize=7)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.6, label="attention weight")
    return _finish(fig, save_path)


def plot_attention_layers(attn_maps, title: str = "Attention maps - all layers and heads",
                          save_path=None, gamma: float = 0.5):
    """Overview grid: rows = layers, columns = heads. attn_maps: list of (n_head, T, T)."""
    set_style()
    maps = [_numpy(a) for a in attn_maps]
    L, H = len(maps), maps[0].shape[0]
    fig, axes = plt.subplots(L, H, figsize=(1.9 * H + 0.8, 1.9 * L + 0.6), squeeze=False,
                             layout="constrained")
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=1.0)
    im = None
    for l in range(L):
        for h in range(H):
            ax = axes[l][h]
            im = ax.imshow(maps[l][h], cmap=ATTN_CMAP, norm=norm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if l == 0:
                ax.set_title(f"head {h}", fontsize=9)
            if h == 0:
                ax.set_ylabel(f"layer {l}", fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.5, label="attention weight")
    return _finish(fig, save_path)
