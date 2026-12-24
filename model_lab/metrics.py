import math


def evaluate(labels, probabilities):
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probability rows must be non-empty and aligned")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ValueError("Labels must be non-empty strings")
    classes = sorted(set(labels))
    predictions = []
    expected_classes = None
    for row in probabilities:
        if not isinstance(row, dict) or not row:
            raise ValueError("Each probability row must be a non-empty mapping")
        if any(not isinstance(label, str) or not label for label in row):
            raise ValueError("Probability class names must be non-empty strings")
        if expected_classes is None:
            expected_classes = set(row)
        elif set(row) != expected_classes:
            raise ValueError("Every probability row must contain the same class keys")
        if not set(classes).issubset(row):
            raise ValueError("Probability rows must include every ground-truth class")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in row.values()):
            raise ValueError("Probabilities must be finite, non-negative numbers")
        total = sum(row.values())
        if not math.isfinite(total) or not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Each probability row must sum to 1")
        predictions.append(max(row, key=row.get))
    classes = sorted(set(classes) | {p for p in predictions})
    confusion = {a: {p: 0 for p in classes} for a in classes}
    for actual, predicted in zip(labels, predictions):
        confusion[actual][predicted] += 1
    per_class, f1s = {}, []
    for label in classes:
        tp = confusion[label][label]
        fp = sum(confusion[a][label] for a in classes if a != label)
        fn = sum(confusion[label][p] for p in classes if p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": sum(confusion[label].values())}
        f1s.append(f1)
    loss = -sum(math.log(max(1e-15, row.get(actual, 0.0))) for actual, row in zip(labels, probabilities)) / len(labels)
    brier = sum(sum((row.get(c, 0.0) - (1.0 if actual == c else 0.0)) ** 2 for c in classes)
                for actual, row in zip(labels, probabilities)) / len(labels)
    bins = [{"count": 0, "confidence": 0.0, "correct": 0} for _ in range(10)]
    for actual, row, predicted in zip(labels, probabilities, predictions):
        confidence = row[predicted]
        bucket = bins[min(9, int(confidence * 10))]
        bucket["count"] += 1
        bucket["confidence"] += confidence
        bucket["correct"] += int(predicted == actual)
    ece, calibration = 0.0, []
    for bucket in bins:
        if bucket["count"]:
            confidence = bucket["confidence"] / bucket["count"]
            accuracy = bucket["correct"] / bucket["count"]
            ece += bucket["count"] / len(labels) * abs(confidence - accuracy)
        else:
            confidence = accuracy = None
        calibration.append({"count": bucket["count"], "mean_confidence": confidence, "accuracy": accuracy})
    total = len(labels)
    correct = sum(confusion[c][c] for c in classes)
    row_totals = {c: sum(confusion[c].values()) for c in classes}
    col_totals = {c: sum(confusion[r][c] for r in classes) for c in classes}
    numerator = correct * total - sum(row_totals[c] * col_totals[c] for c in classes)
    denominator = math.sqrt(max(0, (total * total - sum(v * v for v in row_totals.values()))
                                * (total * total - sum(v * v for v in col_totals.values()))))
    return {"accuracy": correct / total, "macro_f1": sum(f1s) / len(f1s), "log_loss": loss,
            "brier_score": brier, "ece": ece,
            "matthews_correlation": numerator / denominator if denominator else 0.0,
            "calibration_bins": calibration, "examples": total, "classes": classes,
            "per_class": per_class, "confusion_matrix": confusion}
