"""Population-based search over bounded numeric policy parameters only."""
from dataclasses import dataclass
import math
import random

@dataclass(frozen=True)
class PolicyGenome:
    alpha:float=.2
    gamma:float=.9
    epsilon:float=.15
    risk_penalty:float=1.

class PolicyPopulation:
    def __init__(self,seed=0,size=12):
        if size<2: raise ValueError("population size must be at least 2")
        self.rng=random.Random(seed); self.size=size
        self.members=[PolicyGenome()]+[self.mutate(PolicyGenome()) for _ in range(size-1)]

    def mutate(self,p):
        r=self.rng
        return PolicyGenome(max(.02,min(.8,p.alpha+r.uniform(-.08,.08))),
            max(.1,min(.99,p.gamma+r.uniform(-.08,.08))),
            max(.01,min(.5,p.epsilon+r.uniform(-.06,.06))),
            max(.1,min(3.,p.risk_penalty+r.uniform(-.25,.25))))

    def evolve(self,fitness):
        scored=[]
        for genome in self.members:
            score=float(fitness(genome))
            if not math.isfinite(score):
                raise ValueError("candidate fitness must be finite")
            scored.append((score,genome))
        ranked=[genome for _,genome in sorted(scored,key=lambda row:row[0],reverse=True)]
        elite=ranked[:max(1,self.size//4)]
        self.members=list(elite)
        while len(self.members)<self.size:
            self.members.append(self.mutate(self.rng.choice(elite)))
        return ranked[0]
