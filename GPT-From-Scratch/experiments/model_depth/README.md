# Experiment 2: decoder depth

**Research question:** How does increasing decoder depth affect language modelling?

## Setup
`n_layer` ∈ {1, 2, 4, 6}; everything else fixed. Each extra block adds about 12·C² parameters.

Unless stated otherwise, all variants share the base configuration from `notebooks/07_experiments.ipynb`: same data (`shakespeare_char`), same seed, same number of iterations and the same learning-rate schedule.

## Outputs (written by notebook 07)
- `results.csv`: one row per variant with every recorded metric
- `results.json`: the same rows plus the full loss histories, configurations and generated samples
- `val_loss_curves.png`: validation loss curves of all variants (also copied to `results/loss_curves/`)
- `perplexity.png`, `training_time.png`: perplexity and training time against depth

Metrics: training loss, validation loss (full pass), perplexity, bits per character, training time, tokens/s, parameter count, and generation quality (valid-word rate, distinct-1/2, rep-4, novel 4-gram rate).
