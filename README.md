# MODEL-LAB by PepeClaus

**A reproducible, local-first workbench for controlled model experiments.**

Compare transparent baseline models on your own text-classification datasets, inspect evaluation metrics, and preserve experiment metadata to reproduce a run.

No hosted AI account. No API key. No telemetry. No model downloads. No third-party runtime dependencies.

## What works today
- Deterministic stratified train/test splits with configurable seeds.
- Dataset validation and canonical SHA-256 fingerprints.
- Training-only unigram/bigram TF-IDF feature extraction.
- Two baselines: Multinomial Naive Bayes and multiclass logistic regression.
- Accuracy, macro-F1, log loss, per-class metrics, and confusion matrices.
- Machine-readable JSON experiment reports with configuration and environment metadata.
- CLI, bundled demo dataset, tests, and CI across Python 3.10–3.13.

## Quick start
Requires Python 3.10 or newer.

```bash
git clone https://github.com/PepeClaus69/MODEL-LAB.git
cd MODEL-LAB
python -m pip install -e .
model-lab run data/demo.jsonl --output report.json
```

## Use your own data
Create a UTF-8 JSONL file, one object per line:

```json
{"text":"The product is clear and helpful","label":"positive"}
{"text":"The workflow is confusing and slow","label":"negative"}
```

Run:

```bash
model-lab run dataset.jsonl --text-field text --label-field label --seed 17 --test-fraction 0.25 --output report.json
```

At least six examples and two labels are required, with at least two examples per label. The split is stratified. Vocabulary and IDF are fitted on training data only to avoid test-set leakage.

## Models

| Model | Description |
|---|---|
| `multinomial_nb` | Smoothed probabilistic Naive Bayes baseline |
| `logistic_regression` | Multiclass softmax regression with seeded SGD and L2 regularization |

## Roadmap
1. **v0.1 — Reproducible baseline lab:** provenance, deterministic splits, transparent models, metrics, CLI, tests.
2. **v0.2 — Experiment registry:** run history, configuration diffs, multi-seed aggregates, confidence intervals.
3. **v0.3 — Neural research track:** small trainable neural architectures with explicit resource budgets and reproducible loops.
4. **v0.4 — Model inspection:** calibration, error slices, feature attribution, model cards.
5. **v0.5 — Benchmark studio:** dataset suites, controlled ablations, leaderboards, reproducible result bundles.
6. **Later — Open architecture research:** modular sequence models and optional acceleration backends, gated by tests and published evaluations.

Roadmap items are targets, not completed features.

See [Reproducibility](docs/REPRODUCIBILITY.md), [Architecture](docs/ARCHITECTURE.md), and [Contributing](CONTRIBUTING.md).

## Principles
Local-first and inspectable. Reproducibility over leaderboard theatre. No hidden network calls or telemetry. No paywall or token requirement to use or contribute.

## Scope and limitations
This release is a compact classification research workbench. It is not a foundation model, general-purpose training platform, or evidence of state-of-the-art capability. The demo corpus is small and illustrative only.

## License
MIT. See [LICENSE](LICENSE).
