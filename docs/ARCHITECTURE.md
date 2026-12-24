# Architecture

MODEL-LAB v0.1 is a local-first text-classification experiment runner.

- Data: JSONL validation, deterministic stratified splits, canonical SHA-256 fingerprints.
- Features: word unigram/bigram TF-IDF fitted on training data only.
- Models: pure-Python Multinomial Naive Bayes and multiclass logistic regression.
- Evaluation: accuracy, macro-F1, log loss, per-class metrics, confusion matrix.
- Experiment: records configuration and provenance.
- CLI: runs experiments and writes JSON reports.

No network calls, hosted inference, telemetry, model downloads, or third-party runtime dependencies are used.

## Current scope

This is a reproducible baseline workbench, not a foundation model or general-purpose training framework. Neural architectures, GPU backends, model serialization, dataset catalogs, and statistical significance analysis are future research milestones.
