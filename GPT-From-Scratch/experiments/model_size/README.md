# Experiment 5: model size

**Research question:** How does model size affect training time and perplexity?

## Setup
Depth and width scaled together: tiny (2 layers, 64-dim), small (4, 128), medium (4, 256), large (6, 384, the full 10.8M model), all for the same number of iterations.

Unless stated otherwise, all variants share the base configuration from `notebooks/07_experiments.ipynb`: same data (`shakespeare_char`), same seed, same number of iterations and the same learning-rate schedule.

## Outputs (written by notebook 07)
- `results.csv`: one row per variant with every recorded metric
- `results.json`: the same rows plus the full loss histories, configurations and generated samples
- `val_loss_curves.png`: validation loss curves of all variants (also copied to `results/loss_curves/`)
- `perplexity_vs_params.png`, `time_vs_params.png`

Metrics: training loss, validation loss (full pass), perplexity, bits per character, training time, tokens/s, parameter count, and generation quality (valid-word rate, distinct-1/2, rep-4, novel 4-gram rate).
