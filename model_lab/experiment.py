import platform
from datetime import datetime, timezone
from . import __version__
from .data import fingerprint, stratified_split, validate_rows
from .features import TfidfVectorizer
from .metrics import evaluate
from .models import build_model

SUPPORTED_MODELS = ("multinomial_nb", "logistic_regression")

def run_experiment(rows, models=SUPPORTED_MODELS, seed: int = 17, test_fraction: float = 0.25):
    validate_rows(rows)
    unknown = set(models) - set(SUPPORTED_MODELS)
    if unknown:
        raise ValueError(f"Unsupported model(s): {sorted(unknown)}")
    if not models:
        raise ValueError("Select at least one model")
    train, test = stratified_split(rows, test_fraction=test_fraction, seed=seed)
    vectorizer = TfidfVectorizer().fit(row["text"] for row in train)
    train_vectors = vectorizer.transform(row["text"] for row in train)
    test_vectors = vectorizer.transform(row["text"] for row in test)
    train_labels = [row["label"] for row in train]
    test_labels = [row["label"] for row in test]
    results = {}
    for name in models:
        model = build_model(name, seed=seed).fit(train_vectors, train_labels)
        results[name] = evaluate(test_labels, model.predict_proba(test_vectors))
    return {"schema_version": "1.0", "experiment": {"created_at": datetime.now(timezone.utc).isoformat(), "model_lab_version": __version__, "seed": seed, "test_fraction": test_fraction, "dataset_rows": len(rows), "dataset_sha256": fingerprint(rows), "train_rows": len(train), "test_rows": len(test), "vocabulary_size": len(vectorizer.vocabulary), "python_version": platform.python_version(), "models": list(models)}, "results": results, "disclaimer": "Small benchmark results are diagnostic, not evidence of general capability or production readiness."}
