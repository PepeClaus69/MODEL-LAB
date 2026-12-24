import json
import tempfile
import unittest
from pathlib import Path

from model_lab.artifacts import load_artifact, save_artifact
from model_lab.data import load_jsonl
from model_lab.features import TfidfVectorizer
from model_lab.metrics import evaluate
from model_lab.models import build_model, LogisticRegression
from model_lab.neural import MLPClassifier
from model_lab.statistics import summarize

ROWS = [
    {"text": "sunny bright happy", "label": "positive"},
    {"text": "wonderful cheerful joy", "label": "positive"},
    {"text": "excellent lovely smile", "label": "positive"},
    {"text": "terrible dark sad", "label": "negative"},
    {"text": "awful gloomy pain", "label": "negative"},
    {"text": "horrible bleak anger", "label": "negative"},
]


class ArtifactSecurityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "model.json"
        vectorizer = TfidfVectorizer().fit(row["text"] for row in ROWS)
        vectors = vectorizer.transform(row["text"] for row in ROWS)
        model = build_model("logistic_regression", seed=7).fit(vectors, [row["label"] for row in ROWS])
        save_artifact(self.path, "logistic_regression", vectorizer, model)

    def _payload(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, payload):
        self.path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")

    def test_valid_artifact_loads(self):
        vectorizer, model, name = load_artifact(self.path)
        self.assertEqual(name, "logistic_regression")
        self.assertEqual(len(model.predict_proba(vectorizer.transform(["bright sunshine"]))), 1)

    def test_invalid_json_is_a_value_error(self):
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "valid UTF-8 JSON"):
            load_artifact(self.path)

    def test_unsupported_version_rejected(self):
        payload = self._payload()
        payload["format_version"] = 999
        self._write(payload)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            load_artifact(self.path)

    def test_non_finite_weights_rejected(self):
        payload = self._payload()
        payload["estimator"]["state"]["bias"]["positive"] = float("nan")
        self._write(payload)
        with self.assertRaisesRegex(ValueError, "numeric value"):
            load_artifact(self.path)

    def test_out_of_range_feature_index_rejected(self):
        payload = self._payload()
        payload["estimator"]["state"]["weights"]["positive"]["999999"] = 1.0
        self._write(payload)
        with self.assertRaisesRegex(ValueError, "out-of-range|exceeds the vocabulary size"):
            load_artifact(self.path)

    def test_inconsistent_class_state_rejected(self):
        payload = self._payload()
        payload["estimator"]["state"]["bias"].pop("positive")
        self._write(payload)
        with self.assertRaisesRegex(ValueError, "class state"):
            load_artifact(self.path)

    def test_oversized_artifact_rejected(self):
        self.path.write_bytes(b" " * (50 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(ValueError, "between 1 byte"):
            load_artifact(self.path)


class InputValidationTests(unittest.TestCase):
    def test_non_finite_numeric_dataset_label_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            rows = [{"text": f"example text {i}", "label": float("nan") if i < 3 else "other"} for i in range(6)]
            path.write_text("".join(json.dumps(row, allow_nan=True) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid label"):
                load_jsonl(path)

    def test_probability_rows_must_have_consistent_classes(self):
        with self.assertRaisesRegex(ValueError, "same class keys"):
            evaluate(["a", "b"], [{"a": 1.0, "b": 0.0}, {"b": 1.0}])

    def test_boolean_is_not_a_probability(self):
        with self.assertRaisesRegex(ValueError, "finite, non-negative"):
            evaluate(["a"], [{"a": True, "b": 0.0}])

    def test_empty_feature_vocabulary_rejected(self):
        with self.assertRaisesRegex(ValueError, "No usable word features"):
            TfidfVectorizer().fit(["!!!", "???"])

    def test_non_finite_statistics_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            summarize([0.5, float("nan")])

    def test_unbounded_model_parameters_rejected(self):
        with self.assertRaisesRegex(ValueError, "epochs"):
            LogisticRegression(epochs=100001)
        with self.assertRaisesRegex(ValueError, "hidden_units"):
            MLPClassifier(hidden_units=513)

    def test_non_finite_model_parameters_rejected(self):
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            LogisticRegression(learning_rate=float("nan"))


if __name__ == "__main__":
    unittest.main()
