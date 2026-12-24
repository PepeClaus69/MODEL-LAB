import json
import tempfile
import unittest
from pathlib import Path
from model_lab.data import fingerprint, load_jsonl, stratified_split
from model_lab.experiment import run_experiment
from model_lab.features import TfidfVectorizer, tokenize
from model_lab.metrics import evaluate
from model_lab.models import LogisticRegression, MultinomialNB

ROWS = [
{"text":"bright sunny happy day","label":"positive"},{"text":"wonderful joyful bright","label":"positive"},
{"text":"excellent happy sunshine","label":"positive"},{"text":"great lovely cheerful","label":"positive"},
{"text":"awful dark miserable","label":"negative"},{"text":"terrible sad gloomy","label":"negative"},
{"text":"horrible unhappy bleak","label":"negative"},{"text":"bad dreadful sorrow","label":"negative"}]

class DatasetTests(unittest.TestCase):
    def test_fingerprint_is_stable(self):
        self.assertEqual(fingerprint(ROWS), fingerprint(list(ROWS)))
        self.assertEqual(len(fingerprint(ROWS)), 64)
    def test_split_is_reproducible_and_stratified(self):
        a, b = stratified_split(ROWS, seed=9), stratified_split(ROWS, seed=9)
        self.assertEqual(a, b)
        self.assertEqual({r["label"] for r in a[1]}, {"positive", "negative"})
    def test_jsonl_validation(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in ROWS), encoding="utf-8")
            self.assertEqual(load_jsonl(path), ROWS)

class ModelTests(unittest.TestCase):
    def test_tokenizer_emits_bigrams(self):
        self.assertEqual(tokenize("Bright sunny day"), ["bright","sunny","day","bright__sunny","sunny__day"])
    def test_vectorizer_uses_known_terms_only(self):
        v = TfidfVectorizer().fit(["red apple", "blue berry"])
        self.assertEqual(v.transform_one("unknown token"), {})
    def test_models_return_normalized_probabilities(self):
        v = TfidfVectorizer().fit(r["text"] for r in ROWS)
        vectors, labels = v.transform(r["text"] for r in ROWS), [r["label"] for r in ROWS]
        for model in (MultinomialNB(), LogisticRegression(epochs=20)):
            model.fit(vectors, labels)
            for row in model.predict_proba(vectors):
                self.assertAlmostEqual(sum(row.values()), 1.0, places=8)
    def test_metrics(self):
        result = evaluate(["a","b"], [{"a":0.9,"b":0.1},{"a":0.2,"b":0.8}])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)

class ExperimentTests(unittest.TestCase):
    def test_experiment_repeats(self):
        a, b = run_experiment(ROWS, seed=21), run_experiment(ROWS, seed=21)
        a["experiment"].pop("created_at")
        b["experiment"].pop("created_at")
        self.assertEqual(a, b)
        self.assertEqual(set(a["results"]), {"multinomial_nb","logistic_regression","mlp_classifier"})
    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            run_experiment(ROWS, models=("imaginary",))

if __name__ == "__main__":
    unittest.main()
