import json
import os
import tempfile
from pathlib import Path
from .features import TfidfVectorizer
from .models import build_model

FORMAT_VERSION=1

def _model_payload(name,model):
    if name=="multinomial_nb":
        return {"parameters":{"alpha":model.alpha},"state":{"classes":model.classes,"log_prior":model.log_prior,"log_likelihood":{k:{str(i):v for i,v in row.items()} for k,row in model.log_likelihood.items()},"default_log_likelihood":model.default_log_likelihood}}
    if name=="logistic_regression":
        return {"parameters":{"learning_rate":model.learning_rate,"epochs":model.epochs,"l2":model.l2,"seed":model.seed},"state":{"classes":model.classes,"weights":{k:{str(i):v for i,v in row.items()} for k,row in model.weights.items()},"bias":model.bias}}
    if name=="mlp_classifier":
        return {"parameters":{"hidden_units":model.hidden_units,"epochs":model.epochs,"learning_rate":model.learning_rate,"batch_size":model.batch_size,"l2":model.l2,"seed":model.seed},"state":{"classes":model.classes,"input_dim":model.input_dim,"w1":[{str(i):v for i,v in row.items()} for row in model.w1],"b1":model.b1,"w2":model.w2,"b2":model.b2}}
    raise ValueError(f"Unsupported model artifact: {name}")

def save_artifact(path,model_name,vectorizer,model):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    payload={"format":"model-lab-artifact","format_version":FORMAT_VERSION,"model":model_name,"vectorizer":{"vocabulary":vectorizer.vocabulary,"idf":vectorizer.idf,"min_df":vectorizer.min_df,"max_features":vectorizer.max_features},"estimator":_model_payload(model_name,model)}
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=str(path.parent))
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:
            json.dump(payload,handle,sort_keys=True,separators=(",",":")); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp,path)
    except Exception:
        try: os.unlink(tmp)
        except OSError: pass
        raise
    return path

def load_artifact(path):
    payload=json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format")!="model-lab-artifact" or payload.get("format_version")!=FORMAT_VERSION: raise ValueError("Unsupported or invalid MODEL-LAB artifact")
    name=payload.get("model"); estimator=payload.get("estimator",{}); params=estimator.get("parameters",{}); state=estimator.get("state",{})
    vector_data=payload.get("vectorizer",{}); vectorizer=TfidfVectorizer(min_df=vector_data.get("min_df",1),max_features=vector_data.get("max_features",4000))
    vectorizer.vocabulary={str(k):int(v) for k,v in vector_data.get("vocabulary",{}).items()}; vectorizer.idf=[float(x) for x in vector_data.get("idf",[])]
    if len(vectorizer.vocabulary)!=len(vectorizer.idf) or sorted(vectorizer.vocabulary.values())!=list(range(len(vectorizer.vocabulary))): raise ValueError("Artifact vectorizer vocabulary is inconsistent")
    model=build_model(name,**params)
    if name=="multinomial_nb":
        model.classes=list(state["classes"]); model.log_prior={k:float(v) for k,v in state["log_prior"].items()}
        model.log_likelihood={k:{int(i):float(v) for i,v in row.items()} for k,row in state["log_likelihood"].items()}
        model.default_log_likelihood={k:float(v) for k,v in state["default_log_likelihood"].items()}
    elif name=="logistic_regression":
        model.classes=list(state["classes"]); model.weights={k:{int(i):float(v) for i,v in row.items()} for k,row in state["weights"].items()}; model.bias={k:float(v) for k,v in state["bias"].items()}
    elif name=="mlp_classifier":
        model.classes=list(state["classes"]); model.input_dim=int(state["input_dim"])
        model.w1=[{int(i):float(v) for i,v in row.items()} for row in state["w1"]]; model.b1=[float(v) for v in state["b1"]]
        model.w2=[[float(v) for v in row] for row in state["w2"]]; model.b2=[float(v) for v in state["b2"]]
        if len(model.w1)!=model.hidden_units or len(model.b1)!=model.hidden_units or len(model.w2)!=len(model.classes) or len(model.b2)!=len(model.classes): raise ValueError("Artifact neural model dimensions are inconsistent")
    else: raise ValueError(f"Unsupported model artifact: {name}")
    return vectorizer,model,name

def predict_texts(artifact_path,texts):
    vectorizer,model,name=load_artifact(artifact_path)
    vectors=vectorizer.transform(texts); probabilities=model.predict_proba(vectors)
    return [{"text":text,"prediction":max(row,key=row.get),"probabilities":row,"model":name} for text,row in zip(texts,probabilities)]
