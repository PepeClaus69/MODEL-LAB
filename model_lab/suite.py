from .data import fingerprint, validate_rows
from .experiment import SUPPORTED_MODELS, run_experiment
from .statistics import summarize

AGGREGATE_METRICS=("accuracy","macro_f1","log_loss","brier_score","ece")

def run_suite(rows, models=SUPPORTED_MODELS, seeds=(11,17,23,31,47), test_fraction=0.25, bootstrap_samples=4000):
    validate_rows(rows)
    seeds=tuple(int(seed) for seed in seeds)
    if len(seeds)<2:
        raise ValueError("A multi-seed suite requires at least two seeds")
    if len(set(seeds))!=len(seeds):
        raise ValueError("Seeds must be unique")
    reports=[run_experiment(rows,models=models,seed=seed,test_fraction=test_fraction) for seed in seeds]
    summary={}
    for model in models:
        summary[model]={metric:summarize([r["results"][model][metric] for r in reports],bootstrap_samples=bootstrap_samples,seed=101+index) for index,metric in enumerate(AGGREGATE_METRICS)}
    return {"schema_version":"2.0","dataset_sha256":fingerprint(rows),"dataset_rows":len(rows),"seeds":list(seeds),"test_fraction":test_fraction,"models":list(models),"runs":reports,"aggregate":summary,"methodology":{"confidence_intervals":"Percentile bootstrap over independent seed-level metric values; these quantify seed variability on this dataset, not population-level generalization.","bootstrap_samples":bootstrap_samples,"selection_warning":"Do not select models using the same held-out benchmark repeatedly; maintain an external final test set."}}
