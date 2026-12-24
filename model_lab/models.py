import math
import random
from collections import Counter
from .neural import MLPClassifier

class MultinomialNB:
    name="multinomial_nb"
    def __init__(self,alpha=1.0):
        if alpha<=0: raise ValueError("alpha must be greater than zero")
        self.alpha=alpha; self.classes=[]; self.log_prior={}; self.log_likelihood={}; self.default_log_likelihood={}
    def fit(self,vectors,labels):
        if not vectors or len(vectors)!=len(labels): raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes=sorted(set(labels)); totals=Counter(labels)
        vocab_size=max((max(v,default=-1) for v in vectors),default=-1)+1
        for label in self.classes:
            self.log_prior[label]=math.log(totals[label]/len(labels)); token_totals=Counter()
            for vector,target in zip(vectors,labels):
                if target==label: token_totals.update(vector)
            denominator=sum(token_totals.values())+self.alpha*max(1,vocab_size)
            self.default_log_likelihood[label]=math.log(self.alpha/denominator)
            self.log_likelihood[label]={i:math.log((n+self.alpha)/denominator) for i,n in token_totals.items()}
        return self
    def predict_proba_one(self,vector):
        scores={label:self.log_prior[label]+sum(value*self.log_likelihood[label].get(i,self.default_log_likelihood[label]) for i,value in vector.items()) for label in self.classes}
        peak=max(scores.values()); values={k:math.exp(v-peak) for k,v in scores.items()}; total=sum(values.values())
        return {k:v/total for k,v in values.items()}
    def predict_proba(self,vectors): return [self.predict_proba_one(v) for v in vectors]

class LogisticRegression:
    name="logistic_regression"
    def __init__(self,learning_rate=.25,epochs=120,l2=.001,seed=17):
        if learning_rate<=0 or epochs<1 or l2<0: raise ValueError("Invalid logistic regression hyperparameters")
        self.learning_rate,self.epochs,self.l2,self.seed=learning_rate,epochs,l2,seed
        self.classes=[]; self.weights={}; self.bias={}
    def fit(self,vectors,labels):
        if not vectors or len(vectors)!=len(labels): raise ValueError("Training vectors and labels must be non-empty and aligned")
        self.classes=sorted(set(labels)); self.weights={l:{} for l in self.classes}; self.bias={l:0.0 for l in self.classes}
        rng=random.Random(self.seed)
        for epoch in range(self.epochs):
            order=list(range(len(labels))); rng.shuffle(order); rate=self.learning_rate/(1+epoch*.015)
            for idx in order:
                vector,target=vectors[idx],labels[idx]; probs=self._probabilities(vector)
                for label in self.classes:
                    error=probs[label]-(1.0 if target==label else 0.0); weights=self.weights[label]
                    for feature,value in vector.items():
                        weights[feature]=weights.get(feature,0.0)-rate*(error*value+self.l2*weights.get(feature,0.0))
                    self.bias[label]-=rate*error
        return self
    def _probabilities(self,vector):
        logits={l:self.bias[l]+sum(w*vector.get(i,0.0) for i,w in self.weights[l].items()) for l in self.classes}
        peak=max(logits.values()); values={l:math.exp(max(-60.0,s-peak)) for l,s in logits.items()}; total=sum(values.values())
        return {l:v/total for l,v in values.items()}
    def predict_proba(self,vectors): return [self._probabilities(v) for v in vectors]

def build_model(name,seed=17):
    if name=="multinomial_nb": return MultinomialNB()
    if name=="logistic_regression": return LogisticRegression(seed=seed)
    if name=="mlp_classifier": return MLPClassifier(seed=seed)
    raise ValueError(f"Unknown model {name!r}; choose multinomial_nb, logistic_regression, or mlp_classifier")
