# MODEL-LAB by PepeClaus

**An open, local-first research workbench for reproducible machine-learning experiments.**

Train and compare transparent classical baselines and a small neural classifier on your own text datasets. Run repeated-seed studies, inspect calibration and error metrics, and keep experiment history locally.

No hosted AI account, API key, telemetry, model downloads, or third-party runtime dependency.

## Working capabilities
- Deterministic stratified splits and SHA-256 dataset provenance.
- Training-only unigram/bigram TF-IDF preprocessing.
- Multinomial Naive Bayes, multiclass logistic regression, and a one-hidden-layer ReLU MLP trained with mini-batch Adam.
- Accuracy, macro-F1, log loss, Brier score, expected calibration error, Matthews correlation, per-class metrics and confusion matrices.
- Error slicing by text length and transparent feature-contribution explanations for logistic regression.
- Multi-seed experiment suites with mean, standard deviation and deterministic bootstrap intervals.
- Local SQLite experiment registry with history and run retrieval.
- JSON reports, CLI, automated tests and CI across Python 3.10–3.13.

## Install and run
```bash
git clone https://github.com/PepeClaus69/MODEL-LAB.git
cd MODEL-LAB
python -m pip install -e .
model-lab run data/demo.jsonl --output report.json
```

Run a multi-seed comparison:
```bash
model-lab suite data/demo.jsonl --seeds 11 17 23 31 47 --output suite.json
```

Inspect local experiment history:
```bash
model-lab history --limit 20
model-lab show RUN_ID
```

Use UTF-8 JSONL with one object per line containing `text` and `label`. See [Reproducibility](docs/REPRODUCIBILITY.md) and [Architecture](docs/ARCHITECTURE.md).

## Model identifiers
- `multinomial_nb` — smoothed probabilistic baseline.
- `logistic_regression` — multiclass softmax regression with seeded SGD and L2 regularization.
- `mlp_classifier` — one-hidden-layer ReLU neural classifier with mini-batch Adam and deterministic initialization.

Select models with `--models multinomial_nb logistic_regression mlp_classifier`.

## Next research tiers
- Hyperparameter search with nested validation and untouched final test sets.
- Error slicing, explainability and model cards.
- Multi-dataset benchmark packs and controlled ablations.
- Sequence-model research and optional optimized/GPU compute backends.

These are planned extensions, not shipped capabilities.

## Statistical and scientific limits
Bootstrap intervals summarize variability across selected random seeds on the same dataset; they are not population confidence intervals. Repeated model selection can overfit a public benchmark. The bundled demo corpus is a CI smoke test, not a scientific benchmark. MODEL-LAB does not claim state-of-the-art performance or foundation-model capability.

## Principles
Local-first, inspectable, reproducible. No token or paid AI service required to use or contribute. MIT licensed.
