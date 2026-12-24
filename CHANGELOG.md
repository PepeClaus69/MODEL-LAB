# Changelog

All notable changes to MODEL-LAB are documented here.

This project follows Semantic Versioning. Versions before 1.0.0 may still change public interfaces as the research platform matures.

## [0.2.0] - 2026-12-24

### Added
- Local-first experiment runner for Multinomial Naive Bayes, logistic regression, and a one-hidden-layer ReLU MLP.
- Deterministic stratified splits, training-only unigram/bigram TF-IDF, and SHA-256 dataset fingerprints.
- Classification, calibration, per-class, confusion-matrix, and Matthews correlation metrics.
- Error diagnostics, text-length slices, and logistic-regression feature contribution explanations.
- Multi-seed suites with aggregate statistics and deterministic bootstrap intervals.
- Validation-based hyperparameter selection with an untouched final test partition.
- Local SQLite experiment registry with content-addressed run IDs.
- Versioned JSON model artifacts, atomic saves, artifact reload, and local prediction.
- CLI commands for run, suite, tune, train, predict, history, and show.
- Automated tests and Python 3.10–3.13 CI.
- Distribution build validation and tag-triggered GitHub release automation.

### Notes
- The bundled dataset is a CI smoke test, not a scientific benchmark.
- The shipped neural network is a small CPU research baseline, not a transformer or foundation model.
- GitHub release publication occurs when a version tag is pushed.
