# Contributing

Contributions should improve reproducibility, correctness, interpretability, or usability.

1. Open an issue describing the research question or defect.
2. Include a minimal dataset or synthetic fixture when relevant.
3. Add deterministic tests for behavior changes.
4. Run `python -m unittest discover -s tests -v`.
5. Run `model-lab run data/demo.jsonl --output demo-report.json`.
6. Explain metric limitations and any new dependencies in the pull request.

Do not submit private datasets, credentials, or copyrighted corpora without permission.
