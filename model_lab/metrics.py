import math

def evaluate(labels, probabilities):
    if not labels or len(labels) != len(probabilities):
        raise ValueError("Labels and probability rows must be non-empty and aligned")
    classes = sorted({*labels, *(label for row in probabilities for label in row)})
    predictions = [max(row, key=row.get) for row in probabilities]
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    for actual, predicted in zip(labels, predictions):
        confusion[actual][predicted] += 1
    per_class, f1_values = {}, []
    for label in classes:
        tp=confusion[label][label]
        fp=sum(confusion[a][label] for a in classes if a!=label)
        fn=sum(confusion[label][p] for p in classes if p!=label)
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        per_class[label]={"precision":precision,"recall":recall,"f1":f1,"support":sum(confusion[label].values())}
        f1_values.append(f1)
    loss=-sum(math.log(max(1e-15,min(1.0,row.get(actual,0.0)))) for actual,row in zip(labels,probabilities))
    brier=sum(sum((row.get(label,0.0)-(1.0 if actual==label else 0.0))**2 for label in classes) for actual,row in zip(labels,probabilities))/len(labels)
    bins=[{"count":0,"confidence":0.0,"accuracy":0.0} for _ in range(10)]
    for actual,row in zip(labels,probabilities):
        predicted=max(row,key=row.get)
        confidence=max(row.values())
        index=min(9,int(confidence*10))
        bins[index]["count"]+=1
        bins[index]["confidence"]+=confidence
        bins[index]["accuracy"]+=float(predicted==actual)
    ece=0.0
    for bucket in bins:
        if bucket["count"]:
            avg_conf=bucket["confidence"]/bucket["count"]
            avg_acc=bucket["accuracy"]/bucket["count"]
            ece+=bucket["count"]/len(labels)*abs(avg_conf-avg_acc)
            bucket["mean_confidence"]=avg_conf
            bucket["accuracy"]/=bucket["count"]
        else:
            bucket["mean_confidence"]=None
            bucket["accuracy"]=None
    total=sum(sum(row.values()) for row in confusion.values())
    correct=sum(confusion[c][c] for c in classes)
    row_totals={c:sum(confusion[c].values()) for c in classes}
    col_totals={c:sum(confusion[r][c] for r in classes) for c in classes}
    numerator=correct*total-sum(row_totals[c]*col_totals[c] for c in classes)
    denominator=math.sqrt(max(0,(total*total-sum(v*v for v in row_totals.values()))*(total*total-sum(v*v for v in col_totals.values()))))
    mcc=numerator/denominator if denominator else 0.0
    return {"accuracy":correct/len(labels),"macro_f1":sum(f1_values)/len(f1_values),"log_loss":loss/len(labels),"brier_score":brier,"ece":ece,"matthews_correlation":mcc,"calibration_bins":bins,"examples":len(labels),"classes":classes,"per_class":per_class,"confusion_matrix":confusion}
