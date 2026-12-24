# Reproducibility and statistical interpretation

Every experiment records dataset SHA-256, seed, split fraction, train/test sizes, vocabulary size, model identifiers, package version and Python version.

## Multi-seed suite

Run at least two distinct seeds. MODEL-LAB reports per-seed results and aggregate mean, standard deviation and deterministic percentile-bootstrap intervals.

```bash
model-lab suite dataset.jsonl --seeds 11 17 23 31 47 --output suite.json
```

Intervals resample seed-level scores. They describe split-seed variability on this dataset, not population-level uncertainty and do not establish generalization. Use multiple independent datasets and preserve an untouched final test set.

## Experiment registry

Runs are stored locally in SQLite using SHA-256 identifiers.

```bash
model-lab history --limit 20
model-lab show RUN_ID
```

The registry defaults to `~/.model-lab/experiments.sqlite3`. Pass `--registry PATH` to choose another location. Data remains local.

## Avoiding benchmark leakage

- Fit all preprocessing on training data only.
- Never use the final held-out test set for model or hyperparameter selection.
- Do not repeatedly tune against the same public benchmark.
- Report dataset provenance, class balance, seeds and attempted configurations.
- Validate on multiple independent datasets before making broad claims.
- The bundled demo corpus is a CI smoke test only.
