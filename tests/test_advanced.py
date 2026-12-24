import tempfile
import unittest
from pathlib import Path
from model_lab.registry import ExperimentRegistry
from model_lab.statistics import summarize
from model_lab.suite import run_suite
from model_lab.neural import MLPClassifier
from model_lab.experiment import run_experiment
from model_lab.tuning import tune_and_evaluate
from model_lab.diagnostics import analyze_predictions, explain_linear_prediction
from model_lab.features import TfidfVectorizer
from model_lab.models import LogisticRegression,build_model
from model_lab.artifacts import save_artifact,load_artifact,predict_texts

ROWS=[
{"text":"bright sunny happy day","label":"positive"},{"text":"wonderful joyful bright","label":"positive"},{"text":"excellent happy sunshine","label":"positive"},{"text":"great lovely cheerful","label":"positive"},
{"text":"awful dark miserable","label":"negative"},{"text":"terrible sad gloomy","label":"negative"},{"text":"horrible unhappy bleak","label":"negative"},{"text":"bad dreadful sorrow","label":"negative"}]
class StatisticsTests(unittest.TestCase):
    def test_bootstrap_reproducible(self):
        self.assertEqual(summarize([.7,.8,.9,.8],bootstrap_samples=500),summarize([.7,.8,.9,.8],bootstrap_samples=500))
    def test_empty_rejected(self):
        with self.assertRaises(ValueError): summarize([])
class SuiteTests(unittest.TestCase):
    def test_multi_seed(self):
        report=run_suite(ROWS,seeds=(3,7,11),bootstrap_samples=500)
        self.assertEqual(len(report["runs"]),3)
        self.assertEqual(report["aggregate"]["multinomial_nb"]["accuracy"]["n"],3)
    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(ValueError): run_suite(ROWS,seeds=(1,1))
    def test_tuning_keeps_final_test_out_of_selection(self):
        report=tune_and_evaluate(ROWS,model_name="logistic_regression",candidates=[{"epochs":20,"learning_rate":.2,"l2":.001},{"epochs":30,"learning_rate":.1,"l2":.01}],seed=9)
        self.assertFalse(report["methodology"]["test_set_used_for_selection"])
        self.assertEqual(report["selected_candidate"],0 if report["selected_candidate"]==0 else 1)
        self.assertIn("macro_f1",report["final_test"]["metrics"])
    def test_diagnostics_and_linear_explanations(self):
        texts=[r["text"] for r in ROWS]; labels=[r["label"] for r in ROWS]
        vectorizer=TfidfVectorizer().fit(texts); vectors=vectorizer.transform(texts)
        model=LogisticRegression(epochs=20).fit(vectors,labels); probabilities=model.predict_proba(vectors)
        report=analyze_predictions(texts,labels,probabilities)
        self.assertEqual(report["examples"],len(ROWS)); self.assertIn("short",report["length_slices"])
        explanation=explain_linear_prediction(model,vectors[0],vectorizer.vocabulary)
        self.assertIn("supporting_features",explanation); self.assertIn("opposing_features",explanation)
    def test_experiment_includes_diagnostics(self):
        report=run_experiment(ROWS,models=("logistic_regression",),seed=4)
        self.assertIn("diagnostics",report); self.assertIn("feature_explanations",report["diagnostics"]["logistic_regression"])
    def test_model_artifact_round_trip_for_all_estimators(self):
        texts=[r["text"] for r in ROWS]; labels=[r["label"] for r in ROWS]
        vectorizer=TfidfVectorizer().fit(texts); vectors=vectorizer.transform(texts)
        for name in ("multinomial_nb","logistic_regression","mlp_classifier"):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as d:
                model=build_model(name,seed=13).fit(vectors,labels); path=Path(d)/"model.json"
                save_artifact(path,name,vectorizer,model); restored_vectorizer,restored,restored_name=load_artifact(path)
                self.assertEqual(restored_name,name)
                before=model.predict_proba(vectors[:2]); after=restored.predict_proba(restored_vectorizer.transform(texts[:2]))
                self.assertEqual(before,after)
                self.assertEqual(len(predict_texts(path,texts[:2])),2)
    def test_neural_model_is_reproducible_and_normalized(self):
        a=run_experiment(ROWS,models=("mlp_classifier",),seed=5)
        b=run_experiment(ROWS,models=("mlp_classifier",),seed=5)
        self.assertEqual(a["results"],b["results"])
        self.assertIn("ece",a["results"]["mlp_classifier"])
class RegistryTests(unittest.TestCase):
    def test_round_trip_and_deduplication(self):
        with tempfile.TemporaryDirectory() as d:
            reg=ExperimentRegistry(Path(d)/"runs.sqlite3"); report={"dataset_sha256":"abc","metric":.9}
            run_id=reg.save(report)
            self.assertEqual(reg.save(report),run_id); self.assertEqual(reg.get(run_id),report); self.assertEqual(len(reg.list()),1)
if __name__=="__main__": unittest.main()
