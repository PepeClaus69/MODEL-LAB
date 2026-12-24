import math

def evaluate(labels, probabilities):
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probability rows must be non-empty and aligned")
    classes = sorted({*labels, *(label for row in probabilities for label in row)})
    predictions = [max(row, key=row.get) for row in probabilities]
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    for actual, predicted in zip(labels, predictions):
        confusion[actual][predicted] += 1
    per_class, f1_values = {}, []
    for label in classes:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in classes if actual != label)
        fn = sum(confusion[label][predicted] for predicted in classes if predicted != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(confusion[label].values())}
        f1_values.append(f1)
    loss = -sum(math.log(max(1e-15, min(1.0, row.get(actual, 0.0)))) for actual, row in zip(labels, probabilities))
    return {"accuracy": sum(a == p for a, p in zip(labels, predictions)) / len(labels), "macro_f1": sum(f1_values) / len(f1_values), "log_loss": loss / len(labels), "examples": len(labels), "classes": classes, "per_class": per_class, "confusion_matrix": confusion}
