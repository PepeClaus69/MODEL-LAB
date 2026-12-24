from .metrics import evaluate

def analyze_predictions(texts,labels,probabilities,limit=50):
    if not (len(texts)==len(labels)==len(probabilities)): raise ValueError("Texts, labels and probabilities must be aligned")
    if limit<1: raise ValueError("limit must be positive")
    errors=[]
    for text,actual,row in zip(texts,labels,probabilities):
        predicted=max(row,key=row.get)
        if predicted!=actual:
            errors.append({"text":text,"actual":actual,"predicted":predicted,"confidence":row[predicted],"true_class_probability":row.get(actual,0.0)})
    errors.sort(key=lambda item:(-item["confidence"],item["text"]))
    slices={}
    for name,select in (("short",lambda t:len(t.split())<=5),("medium",lambda t:6<=len(t.split())<=20),("long",lambda t:len(t.split())>20)):
        indices=[i for i,text in enumerate(texts) if select(text)]
        if indices:
            slices[name]=evaluate([labels[i] for i in indices],[probabilities[i] for i in indices])
    return {"examples":len(texts),"errors":len(errors),"error_rate":len(errors)/len(texts) if texts else 0.0,"high_confidence_errors":errors[:limit],"length_slices":slices}

def explain_linear_prediction(model,vector,vocabulary,top_k=10):
    if top_k<1: raise ValueError("top_k must be positive")
    probabilities=model.predict_proba([vector])[0]
    ranked=sorted(probabilities,key=probabilities.get,reverse=True)
    predicted=ranked[0]
    contrast=ranked[1] if len(ranked)>1 else predicted
    inverse={index:term for term,index in vocabulary.items()}
    bias=model.bias[predicted]-model.bias[contrast]
    contributions=[]
    for index,value in vector.items():
        weight=model.weights[predicted].get(index,0.0)-model.weights[contrast].get(index,0.0)
        contributions.append({"feature":inverse.get(index,f"feature_{index}"),"contribution":weight*value})
    contributions.sort(key=lambda item:item["contribution"])
    return {"predicted":predicted,"contrast_class":contrast,"probabilities":probabilities,"bias_margin":bias,"supporting_features":list(reversed(contributions[-top_k:])),"opposing_features":contributions[:top_k]}
