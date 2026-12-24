# MODEL-LAB by PepeClaus

**An open, local-first workbench for reproducible model research.**

MODEL-LAB now supports repeated seeded experiments, statistical summaries, calibration diagnostics, and a persistent local experiment registry. It runs without hosted AI accounts, API keys, telemetry, model downloads, or third-party runtime dependencies.

## Current capabilities
- Deterministic stratified splits and SHA-256 dataset provenance.
- Training-only TF-IDF features; Naive Bayes and logistic-regression baselines.
- Accuracy, macro-F1, log loss, Brier score, expected calibration error (ECE), Matthews correlation, per-class metrics, confusion matrices and calibration bins.
- Multi-seed experiment suites with mean, standard deviation and deterministic percentile-bootstrap intervals.
- Transactional SQLite experiment registry with immutable content-addressed run IDs.
- CLI, bundled dataset, unit tests and CI across Python 3.10–3.13.

## Install and run
```bash
git clone https://github.com/PepeClaus69/MODEL-LAB.git
cd MODEL-LAB
python -m pip install -e .
model-lab run data/demo.jsonl --output report.json
```

Use JSONL with text and label fields. See [Reproducibility](docs/REPRODUCIBILITY.md).

## Research roadmap
1. **v0.2 — Experimental rigor:** multi-seed suites, uncertainty summaries, calibration metrics and local registry.
2. **v0.3 — Neural training:** small neural architectures, explicit resource budgets, deterministic training loops, checkpoint integrity and gradient tests.
3. **v0.4 — Model observability:** calibration analysis, error slices, feature attribution, model cards and drift reports.
4. **v0.5 — Benchmark studio:** dataset suites, controlled ablations, paired comparisons and signed result bundles.
5. **v0.6+ — Extensible compute:** optional tensor/GPU backends, architecture experiments and independent replication.

Roadmap items are targets, not shipped features.

## Statistical interpretation
Bootstrap intervals currently resample seed-level scores. They describe variability across the selected seeds on this dataset; they are not population confidence intervals and cannot replace an untouched external test set. Repeated model selection against one benchmark can overfit the benchmark.

## Scope
MODEL-LAB is a reproducible research workbench, not a foundation model, and does not claim state-of-the-art performance. The bundled corpus is a smoke-test fixture, not a scientific benchmark. No network activity or telemetry is built in.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions must include tests and reproducibility notes. MIT licensed.
