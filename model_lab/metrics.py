import math

def evaluate(labels,probabilities):
    if not labels or len(labels)!=len(probabilities): raise ValueError("Labels and probability rows must be non-empty and aligned")
    classes=sorted(set(labels)); predictions=[]
    for row in probabilities:
        if not isinstance(row,dict) or not row: raise ValueError("Each probability row must be a non-empty mapping")
        if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in row.values()): raise ValueError("Probabilities must be finite and non-negative")
        total=sum(row.values())
        if not math.isclose(total,1.0,rel_tol=1e-6,abs_tol=1e-6): raise ValueError("Each probability row must sum to 1")
        predictions.append(max(row,key=row.get))
    classes=sorted(set(classes)|{p for p in predictions})
    confusion={a:{p:0 for p in classes} for a in classes}
    for a,p in zip(labels,predictions): confusion[a][p]+=1
    per_class={}; f1s=[]
    for label in classes:
        tp=confusion[label][label]; fp=sum(confusion[a][label] for a in classes if a!=label); fn=sum(confusion[label][p] for p in classes if p!=label)
        precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        per_class[label]={"precision":precision,"recall":recall,"f1":f1,"support":sum(confusion[label].values())}; f1s.append(f1)
    loss=-sum(math.log(max(1e-15,row.get(actual,0.0))) for actual,row in zip(labels,probabilities))/len(labels)
    brier=sum(sum((row.get(c,0.0)-(1.0 if actual==c else 0.0))**2 for c in classes) for actual,row in zip(labels,probabilities))/len(labels)
    bins=[{"count":0,"confidence":0.0,"correct":0} for _ in range(10)]
    for actual,row,pred in zip(labels,probabilities,predictions):
        conf=row[pred]; b=bins[min(9,int(conf*10))]; b["count"]+=1; b["confidence"]+=conf; b["correct"]+=int(pred==actual)
    ece=0.0; calibration=[]
    for b in bins:
        if b["count"]:
            confidence=b["confidence"]/b["count"]; accuracy=b["correct"]/b["count"]; ece+=b["count"]/len(labels)*abs(confidence-accuracy)
        else: confidence=accuracy=None
        calibration.append({"count":b["count"],"mean_confidence":confidence,"accuracy":accuracy})
    total=len(labels); correct=sum(confusion[c][c] for c in classes)
    rt={c:sum(confusion[c].values()) for c in classes}; ct={c:sum(confusion[r][c] for r in classes) for c in classes}
    num=correct*total-sum(rt[c]*ct[c] for c in classes)
    den=math.sqrt(max(0,(total*total-sum(v*v for v in rt.values()))*(total*total-sum(v*v for v in ct.values()))))
    return {"accuracy":correct/total,"macro_f1":sum(f1s)/len(f1s),"log_loss":loss,"brier_score":brier,"ece":ece,"matthews_correlation":num/den if den else 0.0,"calibration_bins":calibration,"examples":total,"classes":classes,"per_class":per_class,"confusion_matrix":confusion}
