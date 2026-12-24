# Architecture

MODEL-LAB 0.2 is a local-first, reproducible text-classification workbench.

- **Data:** JSONL validation, deterministic stratified splits and canonical SHA-256 fingerprints.
- **Features:** word unigram/bigram TF-IDF fitted on training data only.
- **Models:** Multinomial Naive Bayes, multiclass softmax logistic regression, and a one-hidden-layer ReLU MLP trained with mini-batch Adam.
- **Evaluation:** accuracy, macro-F1, log loss, Brier score, expected calibration error, Matthews correlation, per-class scores, confusion matrix and calibration bins.
- **Diagnostics:** confidence-ranked misclassifications, short/medium/long text slices, and per-example logistic-regression feature contributions.\n- **Artifacts:** versioned JSON model bundles with vectorizer and estimator state, atomic saves, reload validation and local prediction.
- **Repeated experiments:** deterministic seed runs with mean, standard deviation and percentile-bootstrap summaries.
- **Registry:** transactional local SQLite storage with content-addressed run IDs.
- **CLI:** single runs, multi-seed suites, history and run retrieval.

No network calls, hosted inference, telemetry, model downloads or third-party runtime dependencies are used.

## Neural model scope

The MLP is an educational, deterministic CPU baseline. It uses a sparse TF-IDF input representation, a single ReLU hidden layer, softmax output and Adam updates. Input vocabulary is capped to bound memory. This is not a transformer, foundation model, GPU trainer or claim of state-of-the-art capability.

## Known limits

No distributed training, automatic hyperparameter optimization, nested cross-validation, GPU acceleration or foundation-model training. Bootstrap intervals describe seed variability on the selected dataset, not population uncertainty. The small bundled corpus is only a CI smoke test and is not suitable for scientific performance claims.
