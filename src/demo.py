import os,sys
sys.path.insert(0,os.path.dirname(__file__))
from grpo import GRPOPolicy,STRATEGIES
def main(steps=600):
    pol=GRPOPolicy(seed=4)
    print("initial greedy:",[pol.greedy_strategy(d) for d in range(3)])
    hist=pol.train(steps=steps)
    for s,r,a in hist: print(f"step {s:4d} mean_reward {r:+.3f} accuracy {a:.2f} "+"#"*max(1,int((r+0.3)*30)))
    print(f"reward {hist[0][1]:+.3f} -> {hist[-1][1]:+.3f}; accuracy {hist[0][2]:.2f} -> {hist[-1][2]:.2f}")
    for d,label in enumerate(["easy","medium","hard"]):
        print(label,"greedy:",pol.greedy_strategy(d),"probs:",{STRATEGIES[i]:round(float(p),3) for i,p in enumerate(pol.probs(d))},"KL",round(pol.kl_to_ref(d),4))
    return hist
if __name__=="__main__": main()
