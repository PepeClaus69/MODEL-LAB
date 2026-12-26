> **Historical project notice:** This repository is preserved as part of the original PepeClaus project. PepeClaus is no longer the active creator identity; ongoing work continues under [HuffmanMainNode](https://github.com/HuffmanMainNode). The original 13-entry roadmap was not fully published, and this repository is not evidence that all planned projects were completed. Existing code and releases remain available as historical artifacts. See the [project transition record](https://github.com/PepeClaus69/Pepe-Claus/blob/main/PROJECT-TRANSITION.md).

---

# MODEL-LAB by PepeClaus

[![CI](https://github.com/PepeClaus69/MODEL-LAB/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PepeClaus69/MODEL-LAB/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](pyproject.toml)

**An open, local-first research workbench for reproducible machine-learning experiments.**

MODEL-LAB lets you train, compare, inspect, tune, save, reload, and run small text-classification models on your own data. It is a research and engineering foundation: every shipped capability runs locally, its experiment outputs are inspectable, and the project does not require a hosted AI account.

- No API keys, hosted inference, usage credits, subscription, telemetry, or model downloads.
- No third-party runtime dependencies; Python standard library only.
- Local SQLite experiment history and portable JSON model artifacts.
- MIT licensed and designed to be forked and independently reproduced.

> **Scope statement:** MODEL-LAB currently ships classical text-classification baselines and a small trainable neural classifier. It is not a transformer, foundation model, general-purpose chat assistant, GPU trainer, or claim of state-of-the-art model performance.

## What works today

| Capability | Implementation |
|---|---|
| Dataset ingestion | UTF-8 JSONL validation, configurable text/label fields, deterministic stratified splits, SHA-256 dataset fingerprints |
| Feature pipeline | Training-only word unigram/bigram TF-IDF; bounded vocabulary |
| Classical models | Multinomial Naive Bayes and multiclass softmax logistic regression |
| Neural model | One-hidden-layer ReLU classifier trained with mini-batch Adam |
| Evaluation | Accuracy, macro-F1, log loss, Brier score, expected calibration error, Matthews correlation, per-class metrics, confusion matrix and calibration bins |
| Diagnostics | Confidence-ranked errors, text-length slices, logistic-regression feature-contribution explanations |
| Experiment suites | Multiple deterministic seeds, aggregate mean and standard deviation, deterministic percentile-bootstrap intervals |
| Hyperparameter selection | Validation-based candidate selection, retraining on the outer training partition, one final held-out test evaluation |
| Model artifacts | Versioned JSON save/load, atomic writes, vocabulary/estimator state, local prediction |
| Experiment registry | Transactional SQLite storage, content-addressed run IDs, history and run retrieval |
| Interfaces | Command-line application and JSON reports |
| Quality checks | Automated tests and GitHub Actions across Python 3.10–3.13, including train/save/reload/predict and package-build validation |

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/PepeClaus69/MODEL-LAB.git
cd MODEL-LAB
python -m pip install -e .
model-lab run data/demo.jsonl --output report.json
```

No API key, model download, account, or external service is involved.

## Run the research workflows

### Compare the shipped models

```bash
model-lab run data/demo.jsonl \
  --models multinomial_nb logistic_regression mlp_classifier \
  --seed 17 \
  --output report.json
```

### Run a repeated-seed experiment

```bash
model-lab suite data/demo.jsonl \
  --seeds 11 17 23 31 47 \
  --bootstrap-samples 4000 \
  --output suite.json
```

The suite reports per-seed results and aggregate metrics. Its bootstrap intervals describe variability across the selected split seeds on this dataset; they are **not** population confidence intervals.

### Tune using validation data

```bash
model-lab tune data/demo.jsonl \
  --model logistic_regression \
  --output tuning.json
```

The tuning workflow selects candidates on a validation partition, retrains the selected configuration on the outer training partition, and evaluates the final held-out test partition once. Do not repeatedly tune against that final test set.

### Train and save a portable model

```bash
model-lab train data/demo.jsonl \
  --model mlp_classifier \
  --artifact model.json
```

The `train` command fits on **all rows in the supplied training file**. Supply a training-only dataset; do not use your final evaluation set as training input.

### Run local inference

Create a UTF-8 text file with one example per line:

```text
bright cheerful sunshine
terrible gloomy sadness
```

Then run:

```bash
model-lab predict model.json prediction-input.txt --output predictions.json
```

The artifact contains the fitted vectorizer and estimator state. Inference is local and does not contact a hosted service.

### Inspect local experiment history

```bash
model-lab history --limit 20
model-lab show RUN_ID
```

By default, the registry is stored at `~/.model-lab/experiments.sqlite3`. Use `--registry PATH` to select another location.

## Dataset format

Use UTF-8 JSON Lines: one JSON object per line with a non-empty `text` field and a `label` field. The field names can be changed with `--text-field` and `--label-field`.

```json
{"text":"the interface is clear and useful","label":"positive"}
{"text":"the application is slow and confusing","label":"negative"}
```

A classification dataset must contain at least six valid rows, at least two distinct labels, and at least two examples per label. The split is stratified and deterministic for a given seed.

## Model identifiers

- `multinomial_nb` — smoothed probabilistic baseline.
- `logistic_regression` — multiclass softmax regression with seeded SGD and L2 regularization.
- `mlp_classifier` — one-hidden-layer ReLU neural classifier with mini-batch Adam.

These are intentionally inspectable baselines, not claims of frontier performance.

## Reproducibility and scientific limits

- Preprocessing is fitted on training data only.
- Dataset fingerprints, split settings, seed, package version, Python version and model identifiers are recorded in experiment reports.
- Repeated-seed intervals summarize split-seed variability on the selected dataset, not population uncertainty.
- The bundled dataset is a CI smoke test, not a representative benchmark.
- Public benchmark reuse and repeated model selection can cause leakage or overfitting.
- Evaluate on multiple independent datasets and preserve an untouched external test set before making generalization claims.
- The MLP is a small CPU baseline. No transformer, distributed training, GPU acceleration, foundation-model training, or production serving stack is shipped.

See [Architecture](docs/ARCHITECTURE.md) and [Reproducibility](docs/REPRODUCIBILITY.md) for implementation and methodology details.

## Research roadmap — not shipped functionality

The following are future research directions and must not be mistaken for current features:

- Transformer and attention-based sequence models.
- Optional accelerated/GPU training backends.
- Distributed training and inference experiments.
- Multi-dataset benchmark packs, controlled ablations, and richer model cards.
- Checkpointing, optimizer studies, and deeper reproducibility receipts.

Work should enter the shipped capability list only after implementation, tests, documentation, and reproducible execution are present.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports and reproducible improvements are welcome. Contributions must preserve local-first operation and must not introduce mandatory API keys, paid services, usage credits, telemetry, or proprietary runtime dependencies.

## Security

Please see [SECURITY.md](SECURITY.md) for responsible vulnerability reporting.

## License and citation

Released under the [MIT License](LICENSE). Citation metadata is provided in [CITATION.cff](CITATION.cff).


---

## Historical account closeout

**Status:** This repository is preserved as a historical source project. The PepeClaus identity was a secondary holiday-alt / holiday-gauntlet campaign identity and is retired as the active creator identity. The creator's primary public identity is [HuffmanMainNode](https://github.com/HuffmanMainNode). This fork is part of a documentation-only transition proposal; it is not a declaration that this repository has been transferred, renamed, archived, or placed under ongoing maintenance.

Repository-specific state at closeout: this repository documents a local research workbench for classical text-classification baselines and a small trainable neural classifier, with reproducible evaluation and local artifacts. Its README explicitly excludes transformer/foundation-model claims and state-of-the-art performance claims. No specific published release is asserted by this closeout notice.

The original PepeClaus roadmap was not fully published as planned. The current independent movement is [GateSmashers](https://github.com/HuffmanMainNode/GateSmashers); it is not represented as a direct code successor to this repository. No direct successor is designated for this repository by this notice. The original source repository remains at its existing URL unless its owner separately approves a transfer or rename. This README does not create a Git transport redirect.
