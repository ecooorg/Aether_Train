"""Seeded held-out rule-learning benchmark; random legal action is baseline."""
import random
from dataclasses import dataclass
from .agent import TrainAgent

@dataclass
class BenchmarkResult:
    train_accuracy:float
    random_accuracy:float
    train_hits:int
    random_hits:int
    trials:int
    seeds:int
    def to_dict(self):
        d=self.__dict__.copy(); d["absolute_gain"]=self.train_accuracy-self.random_accuracy
        return d

class RuleTask:
    ACTIONS=("a","b","c")
    def __init__(self,family,seed):
        self.family=family; self.rng=random.Random(seed)
        labels=("even","odd") if family=="parity" else ("r0","r1","r2")
        self.mapping={x:self.rng.choice(self.ACTIONS) for x in labels}
    def sample(self):
        n=self.rng.randrange(1,10**7)
        label=("even" if n%2==0 else "odd") if self.family=="parity" else f"r{n%3}"
        return label
    def correct(self,label): return self.mapping[label]

def run_benchmark(episodes=300,seeds=20,eval_per_family=100):
    if episodes<1 or seeds<1 or eval_per_family<1: raise ValueError("all benchmark sizes must be positive")
    train_hits=random_hits=trials=0
    for seed in range(seeds):
        agent=TrainAgent(seed=seed); base_rng=random.Random(seed+900000)
        for family,offset in (("parity",0),("mod3",1)):
            train=RuleTask(family,seed*31+offset)
            for _ in range(episodes):
                state=train.sample(); key=family+":"+state
                action=agent.learner.choose(key,train.ACTIONS,True)
                reward=1. if action==train.correct(state) else -.2
                agent.learn(key,action,reward,done=True,family=family)
            # New observations and RNG stream; mapping is the hidden task rule.
            heldout=RuleTask(family,seed*31+100001+offset); heldout.mapping=dict(train.mapping)
            for _ in range(eval_per_family):
                state=heldout.sample(); key=family+":"+state
                action=agent.learner.choose(key,heldout.ACTIONS,False)
                baseline=base_rng.choice(heldout.ACTIONS); target=heldout.correct(state)
                train_hits+=int(action==target); random_hits+=int(baseline==target); trials+=1
    return BenchmarkResult(train_hits/trials,random_hits/trials,train_hits,random_hits,trials,seeds)
