from collections import defaultdict,deque
import random

class QLearner:
    def __init__(self,alpha=.2,gamma=.9,epsilon=.15,seed=0):
        self.alpha,self.gamma,self.epsilon=alpha,gamma,epsilon
        self.rng=random.Random(seed); self.q=defaultdict(float); self.replay_buffer=deque(maxlen=5000)
    def key(self,state): return str(state)
    def values(self,state,actions): return {a:self.q[(self.key(state),a)] for a in actions}
    def choose(self,state,actions,explore=True):
        if not actions: raise ValueError("actions cannot be empty")
        if explore and self.rng.random()<self.epsilon: return self.rng.choice(list(actions))
        values=self.values(state,actions); best=max(values.values())
        return self.rng.choice([a for a,v in values.items() if v==best])
    def update(self,state,action,reward,next_state=None,next_actions=(),done=False):
        k=self.key(state); future=0 if done or not next_actions else max(self.values(next_state,next_actions).values())
        old=self.q[(k,action)]; self.q[(k,action)]=old+self.alpha*(float(reward)+self.gamma*future-old)
        self.replay_buffer.append((state,action,float(reward),next_state,tuple(next_actions),bool(done)))
    def replay(self,steps=8):
        batch=[self.rng.choice(tuple(self.replay_buffer)) for _ in range(min(steps,len(self.replay_buffer)))]
        for s,a,r,ns,na,d in batch:
            k=self.key(s); future=0 if d or not na else max(self.values(ns,na).values())
            self.q[(k,a)]+=self.alpha*(r+self.gamma*future-self.q[(k,a)])
        return len(batch)
    def export_policy(self): return {s+"\t"+a:v for (s,a),v in self.q.items()}
    def import_policy(self,policy):
        for key,value in policy.items():
            s,a=key.split("\t",1); self.q[(s,a)]=float(value)

class CurriculumScheduler:
    def __init__(self): self.stats=defaultdict(lambda:[0,0.])
    def record(self,family,reward):
        n,total=self.stats[family]; self.stats[family]=[n+1,total+float(reward)]
    def difficulty(self,family):
        n,total=self.stats[family]; return max(.1,min(1.,1-total/n)) if n else 1.
    def next_family(self,families): return max(families,key=lambda f:(self.difficulty(f),f)) if families else None
