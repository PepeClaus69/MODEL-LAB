# Reproducibility

MODEL-LAB records dataset SHA-256, seed, split sizes, test fraction, vocabulary size, model identifiers, package version, and Python version in each report.

## Repeat an experiment
1. Keep the exact JSONL dataset bytes and field mapping.
2. Use the same MODEL-LAB version, model selection, seed, and test fraction.
3. Compare the report fingerprint and metrics.

The split and model training are deterministic for fixed input and seed. The report timestamp and Python version are metadata and may differ.

## Dataset hygiene
- Keep one JSON object per line with non-empty text and a scalar label.
- Do not include secrets, private user data, or data you lack permission to use.
- Inspect class balance and duplicates before interpreting metrics.
- Keep held-out test data untouched during model selection.

The bundled demo corpus is illustrative, not a real-world generalization estimate. Compare multiple seeds and independent datasets before drawing conclusions.
