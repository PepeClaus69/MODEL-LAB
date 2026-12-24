from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path
from typing import Any

def load_jsonl(path: str | Path, text_field: str = "text", label_field: str = "label") -> list[dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} must contain a JSON object")
            text, label = item.get(text_field), item.get(label_field)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Line {line_no} has missing or empty text field {text_field!r}")
            if not isinstance(label, (str, int, float)) or isinstance(label, bool):
                raise ValueError(f"Line {line_no} has invalid label field {label_field!r}")
            rows.append({"text": text.strip(), "label": str(label)})
    validate_rows(rows)
    return rows

def validate_rows(rows: list[dict[str, str]]) -> None:
    if len(rows) < 6:
        raise ValueError("A dataset needs at least 6 valid rows")
    labels = {row["label"] for row in rows}
    if len(labels) < 2:
        raise ValueError("A classification dataset needs at least 2 distinct labels")
    counts = {label: sum(row["label"] == label for row in rows) for label in labels}
    rare = [label for label, count in counts.items() if count < 2]
    if rare:
        raise ValueError(f"Each label needs at least 2 examples; insufficient labels: {rare}")

def fingerprint(rows: list[dict[str, str]]) -> str:
    canonical = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def stratified_split(rows: list[dict[str, str]], test_fraction: float = 0.25, seed: int = 17):
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("test_fraction must be between 0.1 and 0.5")
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["label"], []).append(row)
    train, test = [], []
    for label in sorted(groups):
        group = list(groups[label])
        rng.shuffle(group)
        n_test = max(1, min(len(group) - 1, round(len(group) * test_fraction)))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test
