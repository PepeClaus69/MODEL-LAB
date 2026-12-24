# Reproducibility and statistical interpretation

Every experiment records dataset SHA-256, seed, split fraction, train/test sizes, vocabulary size, model identifiers, package version and Python version.

## Multi-seed suite

```bash
model-lab suite dataset.jsonl --seeds 11 17 23 31 47 --output suite.json
```

Reports per-seed metrics and aggregate mean, standard deviation and deterministic percentile-bootstrap intervals. Intervals describe split-seed variability on this dataset, not population-level uncertainty.

## Hyperparameter tuning

```bash
model-lab tune dataset.jsonl --model logistic_regression --output tuning.json
model-lab tune dataset.jsonl --model mlp_classifier --output neural-tuning.json
```

Tuning uses three distinct partitions: inner training and validation data select the configuration; the selected configuration is retrained on the outer training partition; the final held-out test partition is evaluated once. The final test data is not used for selection. Keep that test set untouched after the run and do not repeatedly tune against it.

## Experiment registry

```bash
model-lab history --limit 20
model-lab show RUN_ID
```

Runs are stored locally in SQLite at `~/.model-lab/experiments.sqlite3` by default. Pass `--registry PATH` to choose another location. No synchronization or transmission occurs.

## Avoiding benchmark leakage

- Fit all preprocessing on training data only.
- Never use final held-out test data for model or hyperparameter selection.
- Do not repeatedly tune against the same public benchmark.
- Report dataset provenance, class balance, seeds and attempted configurations.
- Validate on multiple independent datasets before making broad claims.
- The bundled demo corpus is a CI smoke test only.
