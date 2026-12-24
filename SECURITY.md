# Security Policy

## Supported versions

Security fixes are prioritized for the latest published MODEL-LAB release and the current `main` branch.

## Reporting a vulnerability

Please do not publish exploitable vulnerability details in a public issue.

Use GitHub's private vulnerability reporting feature for this repository if it is enabled. Otherwise, contact the repository maintainer privately through the contact method listed on the maintainer's GitHub profile.

Include:
- A concise description and potential impact.
- Affected version or commit.
- Reproduction steps or a minimal proof of concept.
- Any suggested mitigation.

Please allow time for investigation and a fix before public disclosure.

## Scope

Relevant reports include unsafe artifact parsing, path handling, data exposure, dependency/build-chain risks, and unexpected network or telemetry behavior.

MODEL-LAB is designed to run locally and does not require network access for its core runtime. Do not submit real private datasets or secrets in public reports.
