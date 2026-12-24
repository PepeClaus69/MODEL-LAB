import platform
from datetime import datetime,timezone
from . import __version__
from .data import fingerprint,stratified_split,validate_rows
from .diagnostics import analyze_predictions,explain_linear_prediction
from .features import TfidfVectorizer
from .metrics import evaluate
from .models import build_model

SUPPORTED_MODELS=("multinomial_nb","logistic_regression","mlp_classifier")
def run_experiment(rows,models=SUPPORTED_MODELS,seed=17,test_fraction=.25):
    validate_rows(rows); models=tuple(models)
    unknown=set(models)-set(SUPPORTED_MODELS)
    if unknown: raise ValueError(f"Unsupported model(s): {sorted(unknown)}")
    if not models or len(set(models))!=len(models): raise ValueError("Select one or more unique models")
    train,test=stratified_split(rows,test_fraction=test_fraction,seed=seed)
    vectorizer=TfidfVectorizer().fit(r["text"] for r in train)
    train_vectors=vectorizer.transform(r["text"] for r in train); test_vectors=vectorizer.transform(r["text"] for r in test)
    train_labels=[r["label"] for r in train]; test_labels=[r["label"] for r in test]
    results={}; diagnostics={}
    for name in models:
        model=build_model(name,seed=seed).fit(train_vectors,train_labels)
        probabilities=model.predict_proba(test_vectors)
        results[name]=evaluate(test_labels,probabilities)
        diagnostics[name]=analyze_predictions([r["text"] for r in test],test_labels,probabilities)
        if name=="logistic_regression":
            diagnostics[name]["feature_explanations"]=[explain_linear_prediction(model,vector,vectorizer.vocabulary) for vector in test_vectors[:10]]
    return {"schema_version":"1.3","experiment":{"created_at":datetime.now(timezone.utc).isoformat(),"model_lab_version":__version__,"seed":seed,"test_fraction":test_fraction,"dataset_rows":len(rows),"dataset_sha256":fingerprint(rows),"train_rows":len(train),"test_rows":len(test),"vocabulary_size":len(vectorizer.vocabulary),"python_version":platform.python_version(),"models":list(models)},"results":results,"diagnostics":diagnostics,"disclaimer":"The bundled corpus is a smoke test. Metrics do not establish state-of-the-art performance or broad generalization."}
