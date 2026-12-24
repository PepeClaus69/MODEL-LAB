import math
import random
from statistics import mean, stdev

def summarize(values, confidence=0.95, bootstrap_samples=4000, seed=17):
    values=list(values)
    if not values:
        raise ValueError("Cannot summarize an empty sample")
    if not 0.0 < confidence < 1.0 or bootstrap_samples < 100:
        raise ValueError("confidence must be in (0,1) and bootstrap_samples >= 100")
    avg=mean(values)
    spread=stdev(values) if len(values)>1 else 0.0
    rng=random.Random(seed)
    boot=[]
    for _ in range(bootstrap_samples):
        sample=[values[rng.randrange(len(values))] for _ in values]
        boot.append(mean(sample))
    boot.sort()
    alpha=(1.0-confidence)/2.0
    lo=boot[max(0,min(len(boot)-1,int(alpha*len(boot))))]
    hi=boot[max(0,min(len(boot)-1,int((1-alpha)*len(boot))-1))]
    return {"n":len(values),"mean":avg,"std":spread,"ci_level":confidence,"bootstrap_ci":[lo,hi],"min":min(values),"max":max(values)}
