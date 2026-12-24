import math
import random


class MLPClassifier:
    """One-hidden-layer ReLU classifier trained with mini-batch Adam."""

    name = "mlp_classifier"

    def __init__(self, hidden_units=24, epochs=80, learning_rate=0.01, batch_size=16, l2=1e-4, seed=17):
        if isinstance(hidden_units, bool) or not isinstance(hidden_units, int) or not 2 <= hidden_units <= 512:
            raise ValueError("hidden_units must be an integer between 2 and 512")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 100000:
            raise ValueError("epochs must be an integer between 1 and 100000")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 100000:
            raise ValueError("batch_size must be an integer between 1 and 100000")
        for name, value, minimum, maximum in (("learning_rate", learning_rate, 1e-12, 100), ("l2", l2, 0, 1e6)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be a finite number between {minimum} and {maximum}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not -(2**31) <= seed <= 2**31 - 1:
            raise ValueError("seed must be a signed 32-bit integer")
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.learning_rate = float(learning_rate)
        self.batch_size = batch_size
        self.l2 = float(l2)
        self.seed = seed
        self.classes = []
        self.input_dim = 0
        self.w1, self.b1, self.w2, self.b2 = [], [], [], []
        self.training_history = []

    def _forward(self, vector):
        hidden = []
        for j in range(self.hidden_units):
            z = self.b1[j] + sum(self.w1[j].get(i, 0.0) * v for i, v in vector.items())
            hidden.append(max(0.0, z))
        logits = [self.b2[k] + sum(self.w2[k][j] * hidden[j] for j in range(self.hidden_units))
                  for k in range(len(self.classes))]
        peak = max(logits)
        exps = [math.exp(max(-60.0, value - peak)) for value in logits]
        total = sum(exps)
        return hidden, [value / total for value in exps]

    def fit(self, vectors, labels):
        if not vectors or len(vectors) != len(labels):
            raise ValueError("Training vectors and labels must be non-empty and aligned")
        if len(set(labels)) < 2:
            raise ValueError("MLP requires at least two classes")
        self.classes = sorted(set(labels))
        self.input_dim = max((max(vector, default=-1) for vector in vectors), default=-1) + 1
        if not 1 <= self.input_dim <= 10000:
            raise ValueError("MLP requires between 1 and 10,000 input features")
        rng = random.Random(self.seed)
        scale = math.sqrt(2 / max(1, self.input_dim))
        self.w1 = [{i: rng.uniform(-scale, scale) for i in range(self.input_dim)} for _ in range(self.hidden_units)]
        self.b1 = [0.0] * self.hidden_units
        out_scale = math.sqrt(2 / (self.hidden_units + len(self.classes)))
        self.w2 = [[rng.uniform(-out_scale, out_scale) for _ in range(self.hidden_units)] for _ in self.classes]
        self.b2 = [0.0] * len(self.classes)
        params = {}

        def adam(key, grad, step):
            m, v = params.get(key, (0.0, 0.0))
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            params[key] = (m, v)
            return self.learning_rate * (m / (1 - 0.9 ** step)) / (math.sqrt(v / (1 - 0.999 ** step)) + 1e-8)

        step = 0
        self.training_history = []
        for epoch in range(1, self.epochs + 1):
            order = list(range(len(labels)))
            rng.shuffle(order)
            epoch_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                grads1 = [{} for _ in range(self.hidden_units)]
                gb1 = [0.0] * self.hidden_units
                grads2 = [[0.0] * self.hidden_units for _ in self.classes]
                gb2 = [0.0] * len(self.classes)
                for idx in batch:
                    vector = vectors[idx]
                    hidden, probs = self._forward(vector)
                    target = self.classes.index(labels[idx])
                    epoch_loss -= math.log(max(1e-15, probs[target]))
                    delta2 = [probs[k] - (1.0 if k == target else 0.0) for k in range(len(self.classes))]
                    delta1 = [sum(delta2[k] * self.w2[k][j] for k in range(len(self.classes))) * (1.0 if hidden[j] > 0 else 0.0)
                              for j in range(self.hidden_units)]
                    for k, delta in enumerate(delta2):
                        gb2[k] += delta
                        for j, activation in enumerate(hidden):
                            grads2[k][j] += delta * activation
                    for j, delta in enumerate(delta1):
                        gb1[j] += delta
                        for i, value in vector.items():
                            grads1[j][i] = grads1[j].get(i, 0.0) + delta * value
                step += 1
                scale_batch = 1.0 / len(batch)
                for j in range(self.hidden_units):
                    self.b1[j] -= adam(("b1", j), gb1[j] * scale_batch, step)
                    for i, grad in grads1[j].items():
                        self.w1[j][i] -= adam(("w1", j, i), grad * scale_batch + self.l2 * self.w1[j][i], step)
                for k in range(len(self.classes)):
                    self.b2[k] -= adam(("b2", k), gb2[k] * scale_batch, step)
                    for j, grad in enumerate(grads2[k]):
                        self.w2[k][j] -= adam(("w2", k, j), grad * scale_batch + self.l2 * self.w2[k][j], step)
            self.training_history.append({"epoch": epoch, "cross_entropy": epoch_loss / len(labels)})
        return self

    def predict_proba_one(self, vector):
        _, probs = self._forward(vector)
        return {label: probs[i] for i, label in enumerate(self.classes)}

    def predict_proba(self, vectors):
        return [self.predict_proba_one(vector) for vector in vectors]
