import os,sys,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
import numpy as np
from grpo import GRPOPolicy,group_advantages,make_task,execute,softmax,STRATEGIES
class TestGRPO(unittest.TestCase):
    def test_advantages_zero_mean(self): self.assertAlmostEqual(float(group_advantages([1,0,1,0]).mean()),0.0,places=9)
    def test_advantages_sign(self):
        a=group_advantages([1.0,0.0]); self.assertGreater(a[0],0); self.assertLess(a[1],0)
    def test_identical_rewards_zero_advantage(self): np.testing.assert_allclose(group_advantages([0.5,0.5,0.5]),0,atol=1e-9)
    def test_softmax_valid(self): self.assertAlmostEqual(float(softmax(np.array([0.,1.,2.])).sum()),1.0,places=9)
    def test_task_answer_correct(self):
        rng=np.random.default_rng(0)
        for _ in range(20):
            t=make_task(rng); expected=t["a"]+t["b"] if t["op"]=="+" else t["a"]*t["b"]; self.assertEqual(t["answer"],expected)
    def test_reward_prefers_correct(self):
        task={"difficulty":0,"answer":10}; rng=np.random.default_rng(1)
        rewards=[execute(task,2,rng)[2] for _ in range(50)]; self.assertGreater(np.mean(rewards),0.5)
    def test_training_improves_reward(self):
        pol=GRPOPolicy(seed=4); h=pol.train(steps=600); self.assertGreater(h[-1][1],h[0][1])
    def test_hard_tasks_learn_decompose(self):
        pol=GRPOPolicy(seed=4); pol.train(steps=800); self.assertEqual(pol.greedy_strategy(2),"decompose")
    def test_kl_nonnegative(self):
        pol=GRPOPolicy(seed=1); pol.train(steps=100); self.assertGreaterEqual(pol.kl_to_ref(2),-1e-9)
if __name__=="__main__": unittest.main()
