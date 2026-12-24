# Architecture

MODEL-LAB 0.2 is a local-first, reproducible text-classification research workbench.

- Data: JSONL validation, deterministic stratified splits, canonical SHA-256 fingerprints.
- Features: word unigram/bigram TF-IDF fitted on training data only.
- Models: pure-Python Multinomial Naive Bayes and multiclass logistic regression.
- Evaluation: accuracy, macro-F1, log loss, Brier score, expected calibration error, Matthews correlation, per-class scores and confusion matrix.
- Repeated experiments: multiple deterministic seeds with mean, standard deviation and percentile-bootstrap summaries.
- Registry: transactional SQLite storage with content-addressed run IDs.
- CLI: single runs, multi-seed suites, history and run retrieval.

No network calls, hosted inference, telemetry, model downloads or third-party runtime dependencies are used.

## Known limits

This release is a transparent classical-ML baseline lab. It does not yet include neural architectures, GPU acceleration, foundation-model training, distributed training, automatic hyperparameter optimization, or a benchmark leaderboard. Seed-level bootstrap intervals do not represent population uncertainty. The small bundled corpus is not suitable for scientific performance claims.
