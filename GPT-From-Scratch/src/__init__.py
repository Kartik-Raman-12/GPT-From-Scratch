"""GPT-From-Scratch: a GPT-style decoder-only Transformer built from scratch in PyTorch.

Module map (one module per phase of the project):

    tokenizer.py          Phase 1  character-level, byte-level BPE (from scratch), GPT-2 reference
    data.py               Phase 1  dataset download, train/val split, token files, batching
    attention.py          Phase 2  scaled dot-product attention, causal mask, multi-head attention
    transformer_block.py  Phase 3  LayerNorm, feed-forward network, residual decoder block
    model.py              Phase 4  embeddings + stacked blocks + final norm + language-modelling head
    train.py              Phase 5  AdamW, warmup + cosine LR schedule, train/validation loops
    generate.py           Phase 6  temperature / top-k / top-p sampling and output analysis
    visualize.py          Phase 7  loss curves, attention maps, experiment plots
"""

from pathlib import Path

__version__ = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
