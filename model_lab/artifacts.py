import json
import math
import os
import tempfile
from pathlib import Path

from .features import TfidfVectorizer
from .models import build_model

FORMAT_VERSION = 1
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024
MAX_VOCABULARY = 10000
MAX_CLASSES = 100
MAX_LABEL_LENGTH = 256


def _finite_number(value, name, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Artifact contains an invalid numeric value for {name}")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"Artifact value {name} is below its allowed minimum")
    if maximum is not None and number > maximum:
        raise ValueError(f"Artifact value {name} exceeds its allowed maximum")
    return number


def _integer(value, name, *, minimum=0, maximum=MAX_VOCABULARY):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"Artifact contains an invalid integer for {name}")
    return value


def _mapping(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"Artifact field {name} must be an object")
    return value


def _classes(state):
    classes = state.get("classes")
    if (not isinstance(classes, list) or not 2 <= len(classes) <= MAX_CLASSES
            or any(not isinstance(label, str) or not label or len(label) > MAX_LABEL_LENGTH for label in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("Artifact classes must be a unique list of 2–100 non-empty strings")
    return classes


def _model_payload(name, model):
    if name == "multinomial_nb":
        return {"parameters": {"alpha": model.alpha}, "state": {
            "classes": model.classes, "log_prior": model.log_prior,
            "log_likelihood": {k: {str(i): v for i, v in row.items()} for k, row in model.log_likelihood.items()},
            "default_log_likelihood": model.default_log_likelihood}}
    if name == "logistic_regression":
        return {"parameters": {"learning_rate": model.learning_rate, "epochs": model.epochs, "l2": model.l2, "seed": model.seed},
                "state": {"classes": model.classes,
                          "weights": {k: {str(i): v for i, v in row.items()} for k, row in model.weights.items()},
                          "bias": model.bias}}
    if name == "mlp_classifier":
        return {"parameters": {"hidden_units": model.hidden_units, "epochs": model.epochs,
                               "learning_rate": model.learning_rate, "batch_size": model.batch_size,
                               "l2": model.l2, "seed": model.seed},
                "state": {"classes": model.classes, "input_dim": model.input_dim,
                          "w1": [{str(i): v for i, v in row.items()} for row in model.w1],
                          "b1": model.b1, "w2": model.w2, "b2": model.b2}}
    raise ValueError(f"Unsupported model artifact: {name}")


def save_artifact(path, model_name, vectorizer, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(vectorizer.vocabulary) > MAX_VOCABULARY:
        raise ValueError(f"Artifact vocabulary exceeds the {MAX_VOCABULARY}-feature safety limit")
    payload = {"format": "model-lab-artifact", "format_version": FORMAT_VERSION, "model": model_name,
               "vectorizer": {"vocabulary": vectorizer.vocabulary, "idf": vectorizer.idf,
                              "min_df": vectorizer.min_df, "max_features": vectorizer.max_features},
               "estimator": _model_payload(model_name, model)}
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            if handle.tell() > MAX_ARTIFACT_BYTES:
                raise ValueError(f"Artifact exceeds the {MAX_ARTIFACT_BYTES}-byte safety limit")
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _validate_vectorizer(raw):
    raw = _mapping(raw, "vectorizer")
    vocabulary = _mapping(raw.get("vocabulary"), "vectorizer.vocabulary")
    idf = raw.get("idf")
    if len(vocabulary) > MAX_VOCABULARY or not isinstance(idf, list) or len(idf) != len(vocabulary):
        raise ValueError("Artifact vectorizer dimensions are invalid or exceed safety limits")
    indices = []
    clean_vocabulary = {}
    for term, index in vocabulary.items():
        if not isinstance(term, str) or not term or len(term) > 512:
            raise ValueError("Artifact vocabulary contains an invalid term")
        indices.append(_integer(index, "vocabulary index", maximum=MAX_VOCABULARY - 1))
        clean_vocabulary[term] = index
    if sorted(indices) != list(range(len(indices))):
        raise ValueError("Artifact vectorizer vocabulary indices must be unique and contiguous")
    clean_idf = [_finite_number(value, "idf", minimum=0.0, maximum=1000.0) for value in idf]
    min_df = _integer(raw.get("min_df", 1), "min_df", minimum=1, maximum=100000000)
    max_features = _integer(raw.get("max_features", 4000), "max_features", minimum=1, maximum=MAX_VOCABULARY)
    if len(clean_vocabulary) > max_features:
        raise ValueError("Artifact vocabulary exceeds its configured max_features")
    vectorizer = TfidfVectorizer(min_df=min_df, max_features=max_features)
    vectorizer.vocabulary = clean_vocabulary
    vectorizer.idf = clean_idf
    return vectorizer


def _validate_feature_map(raw, name, vocabulary_size, *, allow_negative=True):
    raw = _mapping(raw, name)
    if len(raw) > vocabulary_size:
        raise ValueError(f"Artifact field {name} exceeds the vocabulary size")
    result = {}
    for key, value in raw.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Artifact field {name} contains an invalid feature index") from exc
        if str(index) != str(key) or not 0 <= index < vocabulary_size:
            raise ValueError(f"Artifact field {name} contains an out-of-range feature index")
        result[index] = _finite_number(value, name, minimum=None if allow_negative else 0.0, maximum=1e6)
    return result


def load_artifact(path):
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        raise
    if size <= 0 or size > MAX_ARTIFACT_BYTES:
        raise ValueError(f"Artifact must be between 1 byte and {MAX_ARTIFACT_BYTES} bytes")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Artifact is not valid UTF-8 JSON: {exc}") from exc
    payload = _mapping(payload, "root")
    if payload.get("format") != "model-lab-artifact" or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported or invalid MODEL-LAB artifact")

    vectorizer = _validate_vectorizer(payload.get("vectorizer"))
    vocabulary_size = len(vectorizer.vocabulary)
    estimator = _mapping(payload.get("estimator"), "estimator")
    params = _mapping(estimator.get("parameters"), "estimator.parameters")
    state = _mapping(estimator.get("state"), "estimator.state")
    name = payload.get("model")
    if name not in ("multinomial_nb", "logistic_regression", "mlp_classifier"):
        raise ValueError(f"Unsupported model artifact: {name!r}")
    classes = _classes(state)
    if name == "multinomial_nb":
        if set(params) != {"alpha"}:
            raise ValueError("Naive Bayes artifact parameters are invalid")
        params = {"alpha": _finite_number(params["alpha"], "alpha", minimum=1e-12, maximum=1e6)}
    elif name == "logistic_regression":
        if set(params) != {"learning_rate", "epochs", "l2", "seed"}:
            raise ValueError("Logistic regression artifact parameters are invalid")
        params = {"learning_rate": _finite_number(params["learning_rate"], "learning_rate", minimum=1e-12, maximum=100),
                  "epochs": _integer(params["epochs"], "epochs", minimum=1, maximum=100000),
                  "l2": _finite_number(params["l2"], "l2", minimum=0, maximum=1e6),
                  "seed": _integer(params["seed"], "seed", minimum=-(2**31), maximum=2**31-1)}
    else:
        if set(params) != {"hidden_units", "epochs", "learning_rate", "batch_size", "l2", "seed"}:
            raise ValueError("MLP artifact parameters are invalid")
        params = {"hidden_units": _integer(params["hidden_units"], "hidden_units", minimum=2, maximum=512),
                  "epochs": _integer(params["epochs"], "epochs", minimum=1, maximum=100000),
                  "learning_rate": _finite_number(params["learning_rate"], "learning_rate", minimum=1e-12, maximum=100),
                  "batch_size": _integer(params["batch_size"], "batch_size", minimum=1, maximum=100000),
                  "l2": _finite_number(params["l2"], "l2", minimum=0, maximum=1e6),
                  "seed": _integer(params["seed"], "seed", minimum=-(2**31), maximum=2**31-1)}

    model = build_model(name, **params)
    if name == "multinomial_nb":
        if set(state) != {"classes", "log_prior", "log_likelihood", "default_log_likelihood"}:
            raise ValueError("Naive Bayes artifact state is incomplete")
        priors = _mapping(state["log_prior"], "log_prior")
        likelihoods = _mapping(state["log_likelihood"], "log_likelihood")
        defaults = _mapping(state["default_log_likelihood"], "default_log_likelihood")
        if set(priors) != set(classes) or set(likelihoods) != set(classes) or set(defaults) != set(classes):
            raise ValueError("Naive Bayes class state is inconsistent")
        model.classes = classes
        model.log_prior = {k: _finite_number(v, "log_prior", maximum=0) for k, v in priors.items()}
        model.log_likelihood = {k: _validate_feature_map(v, f"log_likelihood.{k}", vocabulary_size) for k, v in likelihoods.items()}
        model.default_log_likelihood = {k: _finite_number(v, "default_log_likelihood", maximum=0) for k, v in defaults.items()}
    elif name == "logistic_regression":
        if set(state) != {"classes", "weights", "bias"}:
            raise ValueError("Logistic regression artifact state is incomplete")
        weights = _mapping(state["weights"], "weights")
        biases = _mapping(state["bias"], "bias")
        if set(weights) != set(classes) or set(biases) != set(classes):
            raise ValueError("Logistic regression class state is inconsistent")
        model.classes = classes
        model.weights = {k: _validate_feature_map(v, f"weights.{k}", vocabulary_size) for k, v in weights.items()}
        model.bias = {k: _finite_number(v, "bias") for k, v in biases.items()}
    else:
        if set(state) != {"classes", "input_dim", "w1", "b1", "w2", "b2"}:
            raise ValueError("MLP artifact state is incomplete")
        hidden = params["hidden_units"]
        input_dim = _integer(state["input_dim"], "input_dim", minimum=1, maximum=MAX_VOCABULARY)
        w1, b1, w2, b2 = state["w1"], state["b1"], state["w2"], state["b2"]
        if input_dim != vocabulary_size or not isinstance(w1, list) or len(w1) != hidden:
            raise ValueError("MLP artifact input or hidden-layer dimensions are inconsistent")
        if not isinstance(b1, list) or len(b1) != hidden or not isinstance(w2, list) or len(w2) != len(classes):
            raise ValueError("MLP artifact layer dimensions are inconsistent")
        if not isinstance(b2, list) or len(b2) != len(classes):
            raise ValueError("MLP artifact output dimensions are inconsistent")
        model.classes = classes
        model.input_dim = input_dim
        model.w1 = [_validate_feature_map(row, f"w1[{i}]", vocabulary_size) for i, row in enumerate(w1)]
        model.b1 = [_finite_number(v, "b1") for v in b1]
        model.w2 = []
        for row in w2:
            if not isinstance(row, list) or len(row) != hidden:
                raise ValueError("MLP artifact output weight dimensions are inconsistent")
            model.w2.append([_finite_number(v, "w2") for v in row])
        model.b2 = [_finite_number(v, "b2") for v in b2]
    return vectorizer, model, name


def predict_texts(artifact_path, texts):
    if not isinstance(texts, (list, tuple)) or any(not isinstance(text, str) for text in texts):
        raise ValueError("Prediction texts must be a list of strings")
    vectorizer, model, name = load_artifact(artifact_path)
    probabilities = model.predict_proba(vectorizer.transform(texts))
    return [{"text": text, "prediction": max(row, key=row.get), "probabilities": row, "model": name}
            for text, row in zip(texts, probabilities)]
