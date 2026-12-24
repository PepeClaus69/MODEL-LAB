# Contributing to MODEL-LAB

Thanks for helping make machine-learning research more reproducible and accessible.

## Project principles

Contributions must preserve these project constraints:

- Local-first execution and user-owned data.
- No mandatory API keys, paid AI services, usage credits, subscriptions, or hosted accounts.
- No mandatory telemetry or undisclosed network calls.
- No proprietary runtime dependency in the core installation.
- Claims must match executable code and reproducible tests.

Optional integrations may be proposed separately, but the core workflow must remain usable without them.

## Development setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/PepeClaus69/MODEL-LAB.git
cd MODEL-LAB
python -m venv .venv
# Activate the environment for your platform, then:
python -m pip install --upgrade pip
python -m pip install -e .
python -m unittest discover -s tests -v
```

The runtime uses the Python standard library only.

## Before opening a pull request

1. Add or update tests for behavior changes.
2. Run the full unittest suite.
3. Exercise the relevant CLI path end to end.
4. Update documentation and CHANGELOG.md.
5. State the Python version, command, dataset provenance, and expected output for research claims.
6. Do not include private datasets, credentials, generated model weights, or personal information.

## Research integrity

- Keep preprocessing fitted on training data only.
- Keep final test data out of model selection.
- Report seeds, dataset fingerprints, model settings, and limitations.
- Do not describe smoke-test results as benchmark evidence.
- Clearly distinguish implemented functionality from roadmap work.

## Pull requests

Use a focused title and explain the motivation, implementation, tests run, and any compatibility or migration impact. Small, reviewable changes are preferred.
