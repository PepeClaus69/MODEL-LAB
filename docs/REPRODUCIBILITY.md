# Reproducibility and statistical interpretation

Every run records the dataset SHA-256, seed, split fraction, train/test sizes, vocabulary size, model identifiers, package version and Python version.

## Multi-seed suite

Run at least two distinct seeds. MODEL-LAB reports per-seed results and aggregate mean, standard deviation and deterministic percentile-bootstrap intervals. The bootstrap resamples seed-level scores; it measures sensitivity to the chosen split seeds on this dataset. It is not a population-level confidence interval and does not establish generalization.

```bash
model-lab suite dataset.jsonl --seeds 11 17 23 31 47 --output suite.json
```

## Experiment registry

Runs are stored locally in SQLite using immutable SHA-256 content identifiers.

```bash
model-lab history --limit 20
model-lab show RUN_ID
```

The registry defaults to `~/.model-lab/experiments.sqlite3`. Pass `--registry PATH` to choose another location. The registry is local and is not synchronized or transmitted.

## Avoiding benchmark leakage

- Fit all preprocessing on training data only.
- Keep a final external test set untouched until model selection is complete.
- Do not repeatedly tune against the same public benchmark.
- Report dataset provenance, class balance, seeds and all attempted configurations.
- Use multiple independent datasets before making broad claims.
- The bundled demo corpus is only a CI smoke test.
