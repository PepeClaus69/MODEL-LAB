from .data import fingerprint,validate_rows
from .experiment import SUPPORTED_MODELS,run_experiment
from .statistics import summarize

AGGREGATE_METRICS=("accuracy","macro_f1","log_loss","brier_score","ece","matthews_correlation")
def run_suite(rows,models=SUPPORTED_MODELS,seeds=(11,17,23,31,47),test_fraction=0.25,bootstrap_samples=4000):
    validate_rows(rows); seeds=tuple(int(s) for s in seeds)
    if len(seeds)<2: raise ValueError("A multi-seed suite requires at least two seeds")
    if len(set(seeds))!=len(seeds): raise ValueError("Seeds must be unique")
    runs=[run_experiment(rows,models=models,seed=s,test_fraction=test_fraction) for s in seeds]
    aggregate={}
    for model in models:
        aggregate[model]={metric:summarize([r["results"][model][metric] for r in runs],bootstrap_samples=bootstrap_samples,seed=101+i) for i,metric in enumerate(AGGREGATE_METRICS)}
    return {"schema_version":"2.0","created_at":runs[0]["experiment"]["created_at"],"dataset_sha256":fingerprint(rows),"dataset_rows":len(rows),"seeds":list(seeds),"test_fraction":test_fraction,"models":list(models),"runs":runs,"aggregate":aggregate,"methodology":{"interval":"Percentile bootstrap over seed-level scores; describes split-seed variability on this dataset, not population-level uncertainty.","bootstrap_samples":bootstrap_samples,"warning":"Keep an untouched external test set for final evaluation."}}
