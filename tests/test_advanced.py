import tempfile
import unittest
from pathlib import Path
from model_lab.registry import ExperimentRegistry
from model_lab.statistics import summarize
from model_lab.suite import run_suite

ROWS=[
{"text":"bright sunny happy day","label":"positive"},{"text":"wonderful joyful bright","label":"positive"},{"text":"excellent happy sunshine","label":"positive"},{"text":"great lovely cheerful","label":"positive"},
{"text":"awful dark miserable","label":"negative"},{"text":"terrible sad gloomy","label":"negative"},{"text":"horrible unhappy bleak","label":"negative"},{"text":"bad dreadful sorrow","label":"negative"}]

class StatisticsTests(unittest.TestCase):
    def test_bootstrap_summary_is_reproducible(self):
        a=summarize([.7,.8,.9,.8],bootstrap_samples=500)
        b=summarize([.7,.8,.9,.8],bootstrap_samples=500)
        self.assertEqual(a,b)
        self.assertLessEqual(a["bootstrap_ci"][0],a["mean"])
        self.assertGreaterEqual(a["bootstrap_ci"][1],a["mean"])
    def test_empty_sample_rejected(self):
        with self.assertRaises(ValueError): summarize([])

class SuiteTests(unittest.TestCase):
    def test_suite_aggregates_multiple_seeds(self):
        report=run_suite(ROWS,seeds=(3,7,11),bootstrap_samples=500)
        self.assertEqual(report["schema_version"],"2.0")
        self.assertEqual(len(report["runs"]),3)
        self.assertEqual(report["aggregate"]["multinomial_nb"]["accuracy"]["n"],3)
    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(ValueError): run_suite(ROWS,seeds=(1,1))

class RegistryTests(unittest.TestCase):
    def test_registry_persists_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as d:
            registry=ExperimentRegistry(Path(d)/"runs.sqlite3")
            report={"created_at":"2026-01-01T00:00:00+00:00","dataset_sha256":"abc","metric":.9}
            run_id=registry.save(report)
            self.assertEqual(registry.save(report),run_id)
            self.assertEqual(registry.get(run_id),report)
            self.assertEqual(len(registry.list()),1)

if __name__=="__main__": unittest.main()
