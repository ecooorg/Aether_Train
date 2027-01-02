"""World model, hypothesis engine and transparent risk-aware planner."""
from collections import defaultdict
import math
from .models import Hypothesis, canonical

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

    def search(self, initial_state, actions_fn, transition_fn, goal_fn,
               horizon=8, beam_width=64, max_risk=0.25):
        """Risk-bounded beam search over an explicit learned/simulated transition model.

        transition_fn(state, action) returns a mapping with next_state and optional
        reward, information_gain, risk, cost and confidence fields.
        """
        if horizon < 1 or beam_width < 1 or not 0 <= max_risk <= 1:
            raise ValueError("invalid planning horizon, beam width or risk budget")
        initial = (initial_state, [], 0.0, 1.0, 0.0, 0.0, [initial_state])
        if goal_fn(initial_state):
            return {"actions": [], "score": 0.0, "confidence": 1.0,
                    "risk": 0.0, "cost": 0.0, "goal_reached": True,
                    "depth": 0, "states": [initial_state], "expansions": 0}
        frontier = [initial]
        best_partial = initial
        best_goal = None
        best_seen = {}
        expansions = 0
        for depth in range(1, horizon + 1):
            following = []
            for state, plan, score, confidence, cumulative_risk, cumulative_cost, states in frontier:
                for action in actions_fn(state):
                    transition = transition_fn(state, action)
                    if not isinstance(transition, dict) or "next_state" not in transition:
                        continue
                    try:
                        next_state = transition["next_state"]
                        reward = float(transition.get("reward", 0.0))
                        information = float(transition.get("information_gain", 0.0))
                        risk = float(transition.get("risk", 0.0))
                        cost = float(transition.get("cost", 0.0))
                        certainty = float(transition.get("confidence", 1.0))
                    except (TypeError, ValueError):
                        continue
                    if (not all(map(math.isfinite, (reward, information, risk, cost, certainty)))
                            or not 0 <= risk <= 1 or not 0 <= certainty <= 1 or cost < 0):
                        continue
                    # Union bound is conservative when step risks may be dependent.
                    total_risk = min(1.0, cumulative_risk + risk)
                    if total_risk > max_risk:
                        continue
                    total_cost = cumulative_cost + cost
                    total_confidence = confidence * certainty
                    total_score = score + reward + self.iw * information - self.rw * risk - self.cw * cost
                    next_plan = plan + [action]
                    node = (next_state, next_plan, total_score, total_confidence,
                            total_risk, total_cost, states + [next_state])
                    expansions += 1
                    if total_score > best_partial[2]:
                        best_partial = node
                    if goal_fn(next_state):
                        if best_goal is None or total_score > best_goal[2]:
                            best_goal = node
                        continue
                    key = (depth, _state_key(next_state))
                    if total_score <= best_seen.get(key, float("-inf")):
                        continue
                    best_seen[key] = total_score
                    following.append(node)
            if not following:
                break
            following.sort(key=lambda node: node[2], reverse=True)
            frontier = following[:beam_width]
        chosen = best_goal if best_goal is not None else best_partial
        return {"actions": chosen[1], "score": chosen[2],
                "confidence": chosen[3], "risk": chosen[4], "cost": chosen[5],
                "goal_reached": best_goal is not None, "depth": len(chosen[1]),
                "states": chosen[6], "expansions": expansions}


def _state_key(value):
    """Stable hashable representation for planner state de-duplication."""
    return canonical(value)
