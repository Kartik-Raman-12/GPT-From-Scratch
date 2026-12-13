# Experiment 1: number of attention heads

**Research question:** How does the number of attention heads affect performance?

## Setup
`n_head` ∈ {1, 2, 4, 8} with the embedding width held constant, so every variant has exactly the same number of parameters. Only the split of the C-dimensional space into heads (head size C/n_head) changes.

Unless stated otherwise, all variants share the base configuration from `notebooks/07_experiments.ipynb`: same data (`shakespeare_char`), same seed, same number of iterations and the same learning-rate schedule.

## Outputs (written by notebook 07)
- `results.csv`: one row per variant with every recorded metric
- `results.json`: the same rows plus the full loss histories, configurations and generated samples
- `val_loss_curves.png`: validation loss curves of all variants (also copied to `results/loss_curves/`)
- `perplexity.png`: validation perplexity per variant

Metrics: training loss, validation loss (full pass), perplexity, bits per character, training time, tokens/s, parameter count, and generation quality (valid-word rate, distinct-1/2, rep-4, novel 4-gram rate).
