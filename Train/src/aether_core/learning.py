from collections import defaultdict,deque
import json
import math
import random

class QLearner:
    def __init__(self,alpha=.2,gamma=.9,epsilon=.15,seed=0):
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1 or not 0 <= epsilon <= 1:
            raise ValueError("alpha, gamma and epsilon are outside valid ranges")
        self.alpha,self.gamma,self.epsilon=alpha,gamma,epsilon
        self.rng=random.Random(seed); self.q=defaultdict(float); self.replay_buffer=deque(maxlen=5000)

    def key(self,state): return str(state)
    def values(self,state,actions): return {a:self.q[(self.key(state),a)] for a in actions}

    def choose(self,state,actions,explore=True):
        actions=tuple(actions)
        if not actions: raise ValueError("actions cannot be empty")
        if explore and self.rng.random()<self.epsilon: return self.rng.choice(actions)
        values=self.values(state,actions); best=max(values.values())
        return self.rng.choice([a for a,v in values.items() if v==best])

    def choose_ucb(self,state,actions,counts,exploration_weight=.7):
        """Upper-confidence action choice using externally tracked real attempts."""
        actions=tuple(actions)
        if not actions: raise ValueError("actions cannot be empty")
        if exploration_weight < 0 or not math.isfinite(exploration_weight):
            raise ValueError("exploration_weight must be finite and non-negative")
        total=sum(max(0,int(counts.get(a,0))) for a in actions)
        values=self.values(state,actions)
        scored={a:values[a]+exploration_weight*math.sqrt(math.log(total+2)/(max(0,int(counts.get(a,0)))+1)) for a in actions}
        best=max(scored.values())
        return self.rng.choice([a for a,v in scored.items() if abs(v-best)<1e-12])

    def update(self,state,action,reward,next_state=None,next_actions=(),done=False):
        reward=float(reward)
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        next_actions=tuple(next_actions)
        k=self.key(state); future=0 if done or not next_actions else max(self.values(next_state,next_actions).values())
        old=self.q[(k,action)]; self.q[(k,action)]=old+self.alpha*(reward+self.gamma*future-old)
        self.replay_buffer.append((state,action,reward,next_state,next_actions,bool(done)))

    def replay(self,steps=8):
        if steps < 0: raise ValueError("replay steps cannot be negative")
        batch=[self.rng.choice(tuple(self.replay_buffer)) for _ in range(min(steps,len(self.replay_buffer)))]
        for s,a,r,ns,na,d in batch:
            k=self.key(s); future=0 if d or not na else max(self.values(ns,na).values())
            self.q[(k,a)]+=self.alpha*(r+self.gamma*future-self.q[(k,a)])
        return len(batch)

    @staticmethod
    def _freeze_action(action):
        if isinstance(action, list):
            return tuple(QLearner._freeze_action(item) for item in action)
        if isinstance(action, dict):
            return tuple(sorted((key, QLearner._freeze_action(value))
                                for key, value in action.items()))
        return action

    def export_policy(self):
        # JSON preserves tuple/list action structure across checkpoints; the legacy
        # tab-separated representation remains readable by import_policy.
        return {json.dumps([state, action], separators=(",", ":"), ensure_ascii=False): value
                for (state, action), value in self.q.items()}

    @staticmethod
    def parse_policy(policy):
        """(state, action) -> value of an exported policy, in the JSON or the legacy tab-separated form."""
        parsed = {}
        for key, value in policy.items():
            if not isinstance(key, str):
                raise ValueError("invalid policy key")
            try:
                decoded = json.loads(key)
            except (TypeError, ValueError):
                decoded = None
            if (isinstance(decoded, list) and len(decoded) == 2
                    and isinstance(decoded[0], str)):
                state, action = decoded
                action = QLearner._freeze_action(action)
            elif "\t" in key:
                state, action = key.split("\t", 1)
            else:
                raise ValueError("invalid policy key")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("policy values must be finite")
            parsed[(state, action)] = numeric
        return parsed

    def import_policy(self, policy):
        self.q.update(self.parse_policy(policy))

class CurriculumScheduler:
    def __init__(self): self.stats=defaultdict(lambda:[0,0.])
    def record(self,family,reward):
        n,total=self.stats[family]; self.stats[family]=[n+1,total+float(reward)]
    def difficulty(self,family):
        n,total=self.stats[family]; return max(.1,min(1.,1-total/n)) if n else 1.
    def next_family(self,families): return max(families,key=lambda f:(self.difficulty(f),f)) if families else None
