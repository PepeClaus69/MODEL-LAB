import math
import random

class MLPClassifier:
    """One-hidden-layer ReLU classifier trained with mini-batch Adam."""
    name="mlp_classifier"
    def __init__(self,hidden_units=24,epochs=80,learning_rate=0.01,batch_size=16,l2=1e-4,seed=17):
        if hidden_units<2 or epochs<1 or learning_rate<=0 or batch_size<1 or l2<0:
            raise ValueError("Invalid MLP hyperparameters")
        self.hidden_units=hidden_units; self.epochs=epochs; self.learning_rate=learning_rate
        self.batch_size=batch_size; self.l2=l2; self.seed=seed
        self.classes=[]; self.input_dim=0; self.w1=[]; self.b1=[]; self.w2=[]; self.b2=[]
        self.training_history=[]
    def _forward(self,vector):
        hidden=[]
        for j in range(self.hidden_units):
            z=self.b1[j]+sum(self.w1[j].get(i,0.0)*v for i,v in vector.items())
            hidden.append(max(0.0,z))
        logits=[self.b2[k]+sum(self.w2[k][j]*hidden[j] for j in range(self.hidden_units)) for k in range(len(self.classes))]
        peak=max(logits); exps=[math.exp(max(-60.0,x-peak)) for x in logits]; total=sum(exps)
        return hidden,[x/total for x in exps]
    def fit(self,vectors,labels):
        if not vectors or len(vectors)!=len(labels): raise ValueError("Training vectors and labels must be non-empty and aligned")
        if len(set(labels))<2: raise ValueError("MLP requires at least two classes")
        self.classes=sorted(set(labels)); self.input_dim=max((max(v,default=-1) for v in vectors),default=-1)+1
        if self.input_dim>10000: raise ValueError("MLP safety limit is 10,000 input features")
        rng=random.Random(self.seed); scale=math.sqrt(2/max(1,self.input_dim))
        self.w1=[{i:rng.uniform(-scale,scale) for i in range(self.input_dim)} for _ in range(self.hidden_units)]
        self.b1=[0.0]*self.hidden_units
        out_scale=math.sqrt(2/(self.hidden_units+len(self.classes)))
        self.w2=[[rng.uniform(-out_scale,out_scale) for _ in range(self.hidden_units)] for _ in self.classes]
        self.b2=[0.0]*len(self.classes)
        params={}
        def adam(key,grad,step):
            m,v=params.get(key,(0.0,0.0))
            m=.9*m+.1*grad; v=.999*v+.001*grad*grad
            params[key]=(m,v)
            return self.learning_rate*(m/(1-.9**step))/(math.sqrt(v/(1-.999**step))+1e-8)
        step=0; self.training_history=[]
        for epoch in range(1,self.epochs+1):
            order=list(range(len(labels))); rng.shuffle(order); epoch_loss=0.0
            for start in range(0,len(order),self.batch_size):
                batch=order[start:start+self.batch_size]; grads1=[{} for _ in range(self.hidden_units)]
                gb1=[0.0]*self.hidden_units; grads2=[[0.0]*self.hidden_units for _ in self.classes]; gb2=[0.0]*len(self.classes)
                for idx in batch:
                    vector=vectors[idx]; hidden,probs=self._forward(vector); target=self.classes.index(labels[idx])
                    epoch_loss-=math.log(max(1e-15,probs[target]))
                    delta2=[probs[k]-(1.0 if k==target else 0.0) for k in range(len(self.classes))]
                    delta1=[sum(delta2[k]*self.w2[k][j] for k in range(len(self.classes)))*(1.0 if hidden[j]>0 else 0.0) for j in range(self.hidden_units)]
                    for k,d in enumerate(delta2):
                        gb2[k]+=d
                        for j,h in enumerate(hidden): grads2[k][j]+=d*h
                    for j,d in enumerate(delta1):
                        gb1[j]+=d
                        for i,x in vector.items(): grads1[j][i]=grads1[j].get(i,0.0)+d*x
                step+=1; scale_batch=1.0/len(batch)
                for j in range(self.hidden_units):
                    self.b1[j]-=adam(("b1",j),gb1[j]*scale_batch,step)
                    for i,g in grads1[j].items():
                        self.w1[j][i]-=adam(("w1",j,i),g*scale_batch+self.l2*self.w1[j][i],step)
                for k in range(len(self.classes)):
                    self.b2[k]-=adam(("b2",k),gb2[k]*scale_batch,step)
                    for j,g in enumerate(grads2[k]):
                        self.w2[k][j]-=adam(("w2",k,j),g*scale_batch+self.l2*self.w2[k][j],step)
            self.training_history.append({"epoch":epoch,"cross_entropy":epoch_loss/len(labels)})
        return self
    def predict_proba_one(self,vector):
        _,probs=self._forward(vector)
        return {label:probs[i] for i,label in enumerate(self.classes)}
    def predict_proba(self,vectors):
        return [self.predict_proba_one(v) for v in vectors]
