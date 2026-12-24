import math
import random
from collections import Counter

class MultinomialNB:
    name = "multinomial_nb"
    def __init__(self, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        self.alpha = alpha
        self.classes, self.log_prior, self.log_likelihood, self.default_log_likelihood = [], {}, {}, {}

    def fit(self, vectors, labels):
        if not vectors or len(vectors) != len(labels):
            raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes = sorted(set(labels))
        totals = Counter(labels)
        vocab_size = max((max(v, default=-1) for v in vectors), default=-1) + 1
        for label in self.classes:
            self.log_prior[label] = math.log(totals[label] / len(labels))
            token_totals = Counter()
            for vector, target in zip(vectors, labels):
                if target == label:
                    token_totals.update(vector)
            denominator = sum(token_totals.values()) + self.alpha * max(1, vocab_size)
            self.default_log_likelihood[label] = math.log(self.alpha / denominator)
            self.log_likelihood[label] = {i: math.log((n + self.alpha) / denominator) for i, n in token_totals.items()}
        return self

    def predict_log_scores(self, vector):
        return {label: self.log_prior[label] + sum(value * self.log_likelihood[label].get(i, self.default_log_likelihood[label]) for i, value in vector.items()) for label in self.classes}

    def predict_proba_one(self, vector):
        scores = self.predict_log_scores(vector)
        peak = max(scores.values())
        values = {label: math.exp(score - peak) for label, score in scores.items()}
        total = sum(values.values())
        return {label: value / total for label, value in values.items()}

    def predict_proba(self, vectors):
        return [self.predict_proba_one(vector) for vector in vectors]

class LogisticRegression:
    name = "logistic_regression"
    def __init__(self, learning_rate: float = 0.25, epochs: int = 120, l2: float = 0.001, seed: int = 17):
        if learning_rate <= 0 or epochs < 1 or l2 < 0:
            raise ValueError("Invalid logistic regression hyperparameters")
        self.learning_rate, self.epochs, self.l2, self.seed = learning_rate, epochs, l2, seed
        self.classes, self.weights, self.bias = [], {}, {}

    def fit(self, vectors, labels):
        if not vectors or len(vectors) != len(labels):
            raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes = sorted(set(labels))
        self.weights = {label: {} for label in self.classes}
        self.bias = {label: 0.0 for label in self.classes}
        rng = random.Random(self.seed)
        for epoch in range(self.epochs):
            order = list(range(len(labels)))
            rng.shuffle(order)
            rate = self.learning_rate / (1.0 + epoch * 0.015)
            for row_index in order:
                vector, target = vectors[row_index], labels[row_index]
                probabilities = self._probabilities(vector)
                for label in self.classes:
                    error = probabilities[label] - (1.0 if target == label else 0.0)
                    weights = self.weights[label]
                    for feature, value in vector.items():
                        weights[feature] = weights.get(feature, 0.0) - rate * (error * value + self.l2 * weights.get(feature, 0.0))
                    self.bias[label] -= rate * error
        return self

    def _probabilities(self, vector):
        logits = {label: self.bias[label] + sum(weight * vector.get(i, 0.0) for i, weight in self.weights[label].items()) for label in self.classes}
        peak = max(logits.values())
        values = {label: math.exp(max(-60.0, score - peak)) for label, score in logits.items()}
        total = sum(values.values())
        return {label: value / total for label, value in values.items()}

    def predict_proba(self, vectors):
        return [self._probabilities(vector) for vector in vectors]

def build_model(name: str, seed: int = 17):
    if name == "multinomial_nb":
        return MultinomialNB()
    if name == "logistic_regression":
        return LogisticRegression(seed=seed)
    raise ValueError(f"Unknown model {name!r}; choose multinomial_nb or logistic_regression")
