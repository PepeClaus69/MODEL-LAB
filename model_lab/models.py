import math
import random
from collections import Counter

from .neural import MLPClassifier


def _finite_real(value, name, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}")


def _bounded_int(value, name, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")


class MultinomialNB:
    name = "multinomial_nb"

    def __init__(self, alpha=1.0):
        _finite_real(alpha, "alpha", minimum=1e-12, maximum=1e6)
        self.alpha = float(alpha)
        self.classes = []
        self.log_prior = {}
        self.log_likelihood = {}
        self.default_log_likelihood = {}

    def fit(self, vectors, labels):
        if not vectors or len(vectors) != len(labels):
            raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes = sorted(set(labels))
        if len(self.classes) < 2:
            raise ValueError("Naive Bayes requires at least two classes")
        totals = Counter(labels)
        vocab = max((max(v, default=-1) for v in vectors), default=-1) + 1
        for label in self.classes:
            self.log_prior[label] = math.log(totals[label] / len(labels))
            counts = Counter()
            for vector, target in zip(vectors, labels):
                if target == label:
                    counts.update(vector)
            denom = sum(counts.values()) + self.alpha * max(1, vocab)
            self.default_log_likelihood[label] = math.log(self.alpha / denom)
            self.log_likelihood[label] = {i: math.log((n + self.alpha) / denom) for i, n in counts.items()}
        return self

    def predict_proba_one(self, vector):
        scores = {label: self.log_prior[label] + sum(value * self.log_likelihood[label].get(index, self.default_log_likelihood[label])
                                                     for index, value in vector.items()) for label in self.classes}
        peak = max(scores.values())
        exps = {label: math.exp(score - peak) for label, score in scores.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}

    def predict_proba(self, vectors):
        return [self.predict_proba_one(vector) for vector in vectors]


class LogisticRegression:
    name = "logistic_regression"

    def __init__(self, learning_rate=0.25, epochs=120, l2=0.001, seed=17):
        _finite_real(learning_rate, "learning_rate", minimum=1e-12, maximum=100)
        _bounded_int(epochs, "epochs", minimum=1, maximum=100000)
        _finite_real(l2, "l2", minimum=0, maximum=1e6)
        _bounded_int(seed, "seed", minimum=-(2**31), maximum=2**31 - 1)
        self.learning_rate, self.epochs, self.l2, self.seed = float(learning_rate), epochs, float(l2), seed
        self.classes = []
        self.weights = {}
        self.bias = {}

    def fit(self, vectors, labels):
        if not vectors or len(vectors) != len(labels):
            raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes = sorted(set(labels))
        if len(self.classes) < 2:
            raise ValueError("Logistic regression requires at least two classes")
        self.weights = {label: {} for label in self.classes}
        self.bias = {label: 0.0 for label in self.classes}
        rng = random.Random(self.seed)
        for epoch in range(self.epochs):
            order = list(range(len(labels)))
            rng.shuffle(order)
            rate = self.learning_rate / (1 + epoch * 0.015)
            for idx in order:
                vector, target = vectors[idx], labels[idx]
                probs = self._probabilities(vector)
                for label in self.classes:
                    error = probs[label] - (1.0 if target == label else 0.0)
                    weights = self.weights[label]
                    for feature, value in vector.items():
                        weights[feature] = weights.get(feature, 0.0) - rate * (error * value + self.l2 * weights.get(feature, 0.0))
                    self.bias[label] -= rate * error
        return self

    def _probabilities(self, vector):
        logits = {label: self.bias[label] + sum(weight * vector.get(index, 0.0) for index, weight in self.weights[label].items())
                  for label in self.classes}
        peak = max(logits.values())
        exps = {label: math.exp(max(-60.0, score - peak)) for label, score in logits.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}

    def predict_proba(self, vectors):
        return [self._probabilities(vector) for vector in vectors]


def build_model(name, seed=17, **config):
    if name == "multinomial_nb":
        return MultinomialNB(**config)
    if name == "logistic_regression":
        return LogisticRegression(seed=seed, **config)
    if name == "mlp_classifier":
        return MLPClassifier(seed=seed, **config)
    raise ValueError(f"Unknown model {name!r}; choose multinomial_nb, logistic_regression, or mlp_classifier")
