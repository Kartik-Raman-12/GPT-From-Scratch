# Experiment 4: sampling temperature

**Research question:** How does temperature affect generated text?

## Setup
The trained model from notebook 05 generates several 1,000-character samples at T ∈ {0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0}. Each sample is scored for valid-word rate (spelling), distinct-2 (diversity), rep-4 (loops) and novel-4-gram rate (copying vs inventing).

Unless stated otherwise, all variants share the base configuration from `notebooks/07_experiments.ipynb`: same data (`shakespeare_char`), same seed, same number of iterations and the same learning-rate schedule.

## Outputs (written by notebook 07)
- `results.csv`: one row per variant with every recorded metric
- `results.json`: the same rows plus the full loss histories, configurations and generated samples
- `metrics.png`: all four metrics against temperature

Metrics: valid-word rate, distinct-1/2, rep-4 and novel 4-gram rate, averaged over the samples.
