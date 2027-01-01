"""World model, hypothesis engine and transparent risk-aware planner."""
from collections import defaultdict
from .models import Hypothesis

class WorldModel:
    def __init__(self): self._values = defaultdict(list)
    def ingest(self, obs): self._values[(obs.subject, obs.predicate)].append(obs.value)
    def latest(self, subject, predicate, default=None):
        values = self._values[(subject, predicate)]; return values[-1] if values else default
    def observations(self, subject, predicate): return tuple(self._values[(subject, predicate)])

class HypothesisEngine:
    def __init__(self): self._items = {}
    def propose(self, statement):
        for h in self._items.values():
            if h.statement == statement: return h
        h = Hypothesis(statement); self._items[h.id] = h; return h
    def assess(self, hypothesis_id, observation, supports):
        h = self._items[hypothesis_id]; h.update(supports, observation.id); return h
    def rank(self): return sorted(self._items.values(), key=lambda h: (h.confidence, h.support), reverse=True)

class StrategicPlanner:
    def __init__(self, information_weight=.35, risk_weight=1., cost_weight=.2):
        self.iw, self.rw, self.cw = information_weight, risk_weight, cost_weight
    def score(self, a): return a.expected_value + self.iw*a.information_gain - self.rw*a.risk - self.cw*a.cost
    def choose(self, actions):
        safe = [a for a in actions if 0 <= a.risk <= 1]
        return max(safe, key=self.score) if safe else None
