# Experiment 3: context length

**Research question:** What happens when context length increases?

## Setup
`block_size` ∈ {32, 64, 128, 256} with `batch_size × block_size` held constant, so every variant trains on the same number of tokens. An analysis hook also records the validation loss at every position of the context window.

Unless stated otherwise, all variants share the base configuration from `notebooks/07_experiments.ipynb`: same data (`shakespeare_char`), same seed, same number of iterations and the same learning-rate schedule.

## Outputs (written by notebook 07)
- `results.csv`: one row per variant with every recorded metric
- `results.json`: the same rows plus the full loss histories, configurations and generated samples
- `val_loss_curves.png`: validation loss curves of all variants (also copied to `results/loss_curves/`)
- `loss_by_position.png`: loss vs tokens of context available; `perplexity.png`: perplexity vs context length

Metrics: training loss, validation loss (full pass), perplexity, bits per character, training time, tokens/s, parameter count, and generation quality (valid-word rate, distinct-1/2, rep-4, novel 4-gram rate).
