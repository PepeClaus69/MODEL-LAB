from datetime import datetime,timezone
from .data import fingerprint,stratified_split,validate_rows
from .features import TfidfVectorizer
from .metrics import evaluate
from .models import build_model

DEFAULT_GRIDS={
 "logistic_regression":[{"learning_rate":.15,"epochs":80,"l2":.0001},{"learning_rate":.25,"epochs":120,"l2":.001},{"learning_rate":.35,"epochs":160,"l2":.01}],
 "mlp_classifier":[{"hidden_units":16,"epochs":60,"learning_rate":.01,"batch_size":8},{"hidden_units":24,"epochs":80,"learning_rate":.01,"batch_size":16},{"hidden_units":32,"epochs":100,"learning_rate":.005,"batch_size":16}]
}
def tune_and_evaluate(rows,model_name="logistic_regression",candidates=None,seed=17,test_fraction=.25,validation_fraction=.25):
    validate_rows(rows)
    if model_name not in DEFAULT_GRIDS: raise ValueError("Tuning supports logistic_regression or mlp_classifier")
    if not .1<=validation_fraction<=.5: raise ValueError("validation_fraction must be between 0.1 and 0.5")
    candidates=list(candidates or DEFAULT_GRIDS[model_name])
    if not candidates: raise ValueError("At least one candidate configuration is required")
    outer_train,final_test=stratified_split(rows,test_fraction=test_fraction,seed=seed)
    inner_train,validation=stratified_split(outer_train,test_fraction=validation_fraction,seed=seed+1)
    selection_vectorizer=TfidfVectorizer().fit(r["text"] for r in inner_train)
    x_train=selection_vectorizer.transform(r["text"] for r in inner_train)
    x_val=selection_vectorizer.transform(r["text"] for r in validation)
    y_train=[r["label"] for r in inner_train]; y_val=[r["label"] for r in validation]
    scored=[]
    for index,config in enumerate(candidates):
        if not isinstance(config,dict): raise ValueError("Each candidate must be a parameter mapping")
        model=build_model(model_name,seed=seed,**config).fit(x_train,y_train)
        metrics=evaluate(y_val,model.predict_proba(x_val))
        scored.append({"candidate":index,"parameters":dict(config),"validation_metrics":metrics})
    best=max(scored,key=lambda item:(item["validation_metrics"]["macro_f1"],-item["validation_metrics"]["log_loss"]))
    final_vectorizer=TfidfVectorizer().fit(r["text"] for r in outer_train)
    x_outer=final_vectorizer.transform(r["text"] for r in outer_train)
    x_test=final_vectorizer.transform(r["text"] for r in final_test)
    final_model=build_model(model_name,seed=seed,**best["parameters"]).fit(x_outer,[r["label"] for r in outer_train])
    final_metrics=evaluate([r["label"] for r in final_test],final_model.predict_proba(x_test))
    return {"schema_version":"1.0","created_at":datetime.now(timezone.utc).isoformat(),"dataset_sha256":fingerprint(rows),"dataset_rows":len(rows),"model":model_name,"seed":seed,"validation_fraction":validation_fraction,"test_fraction":test_fraction,"selection_metric":"macro_f1 (tie-break: lower validation log_loss)","candidates":scored,"selected_candidate":best["candidate"],"selected_parameters":best["parameters"],"final_test":{"rows":len(final_test),"metrics":final_metrics},"methodology":{"test_set_used_for_selection":False,"selection":"Candidates trained on inner training split and ranked on validation split. Selected parameters are retrained on outer training split; final test set is evaluated once.","warning":"The final test set must remain untouched during further model development."}}
