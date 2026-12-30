import numpy as np
STRATEGIES=["direct","decompose","count","guess"]
# success[difficulty][strategy], steps[strategy]: transparent simulator constants
SUCCESS=np.array([[0.90,0.92,0.95,0.25],[0.55,0.85,0.70,0.10],[0.25,0.75,0.40,0.03]])
STEPS=np.array([1,3,5,1],dtype=float)
def softmax(x):
    x=x-np.max(x); e=np.exp(x); return e/e.sum()
def make_task(rng):
    difficulty=int(rng.integers(0,3)); op=str(rng.choice(["+","*"]))
    hi=[9,49,99][difficulty]; a=int(rng.integers(2,hi)); b=int(rng.integers(2,hi if op=="+" else 12))
    answer=a+b if op=="+" else a*b
    return {"difficulty":difficulty,"prompt":f"What is {a} {op} {b}?","answer":answer,"a":a,"b":b,"op":op}
def execute(task,strategy,rng):
    """Run a strategy; returns (given_answer, correct, reward)."""
    p=SUCCESS[task["difficulty"],strategy]; correct=bool(rng.random()<p)
    given=task["answer"] if correct else task["answer"]+int(rng.choice([-2,-1,1,2,10]))
    reward=(1.0 if correct else -0.2) + (0.05 if STEPS[strategy]<=1 else 0.0) - 0.02*STEPS[strategy]
    return given,correct,float(reward)
def group_advantages(rewards,eps=1e-4):
    r=np.asarray(rewards,dtype=float); return (r-r.mean())/(r.std()+eps)
class GRPOPolicy:
    def __init__(self,seed=0):
        self.theta=np.zeros((3,len(STRATEGIES)))  # logits per difficulty
        self.ref=self.theta.copy(); self.rng=np.random.default_rng(seed)
    def probs(self,difficulty): return softmax(self.theta[difficulty])
    def kl_to_ref(self,difficulty):
        p=self.probs(difficulty); q=softmax(self.ref[difficulty])
        return float(np.sum(p*np.log((p+1e-12)/(q+1e-12))))
    def train_step(self,group_size=8,lr=0.25,clip=0.2,beta_kl=0.02,inner_epochs=2):
        task=make_task(self.rng); d=task["difficulty"]; old_probs=self.probs(d).copy()
        actions=[]; rewards=[]; corrects=[]
        for _ in range(group_size):
            a=int(self.rng.choice(len(STRATEGIES),p=old_probs)); _,c,r=execute(task,a,self.rng)
            actions.append(a); rewards.append(r); corrects.append(c)
        adv=group_advantages(rewards)
        for _ in range(inner_epochs):
            probs=self.probs(d); grad=np.zeros_like(self.theta[d])
            for a,A in zip(actions,adv):
                ratio=probs[a]/max(old_probs[a],1e-12)
                clipped=np.clip(ratio,1-clip,1+clip)
                # Gradient flows only when the unclipped objective is the active min.
                active=1.0 if ratio*A<=clipped*A else 0.0
                onehot=np.zeros_like(probs); onehot[a]=1.0
                grad+=active*A*ratio*(onehot-probs)/group_size
            # KL gradient approximation: pull logits toward reference distribution.
            grad-=beta_kl*(probs-softmax(self.ref[d]))
            self.theta[d]+=lr*grad
        return {"task":task,"mean_reward":float(np.mean(rewards)),"accuracy":float(np.mean(corrects)),
                "advantages":adv,"actions":actions,"rewards":rewards}
    def train(self,steps=400,**kw):
        history=[]; window=[]
        for step in range(1,steps+1):
            out=self.train_step(**kw); window.append(out)
            if step%50==0 or step==steps:
                history.append((step,float(np.mean([w["mean_reward"] for w in window[-50:]])),
                                float(np.mean([w["accuracy"] for w in window[-50:]]))))
        return history
    def greedy_strategy(self,difficulty): return STRATEGIES[int(np.argmax(self.probs(difficulty)))]
