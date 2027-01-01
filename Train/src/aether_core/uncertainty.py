"""Belief tracking, categorical shift detection and conservative abstention."""
from collections import Counter, defaultdict, deque
import math


class BeliefState:
    """A lightweight categorical belief store for partially observed environments."""
    def __init__(self, prior=1.0):
        if prior <= 0:
            raise ValueError("prior must be positive")
        self.prior = float(prior)
        self._counts = defaultdict(Counter)

    def observe(self, key, value):
        self._counts[str(key)][str(value)] += 1

    def distribution(self, key):
        counts = self._counts[str(key)]
        if not counts:
            return {}
        labels = sorted(counts)
        total = sum(counts.values()) + self.prior * len(labels)
        return {label: (counts[label] + self.prior) / total for label in labels}

    def most_likely(self, key):
        dist = self.distribution(key)
        return max(dist, key=dist.get) if dist else None


class DistributionShiftDetector:
    """Jensen-Shannon divergence between a reference and a recent window."""
    def __init__(self, window_size=100, threshold=.15, min_samples=20):
        if window_size < 2 or min_samples < 2 or min_samples > window_size:
            raise ValueError("invalid window or minimum sample size")
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.window_size = window_size
        self.threshold = threshold
        self.min_samples = min_samples
        self.reference = Counter()
        self.window = deque(maxlen=window_size)

    def fit(self, values):
        values = list(values)
        if not values:
            raise ValueError("reference distribution cannot be empty")
        self.reference = Counter(map(str, values))
        self.window.clear()
        return self

    @staticmethod
    def _js(p, q):
        labels = set(p) | set(q)
        if not labels:
            return 0.0
        mid = {x: (p.get(x, 0.) + q.get(x, 0.)) / 2 for x in labels}
        def kl(a, b):
            return sum(v * math.log(v / b[k], 2) for k, v in a.items() if v > 0 and b.get(k, 0) > 0)
        return (kl(p, mid) + kl(q, mid)) / 2

    def observe(self, value):
        self.window.append(str(value))
        return self.report()

    def report(self):
        if not self.reference or len(self.window) < self.min_samples:
            return {"score": None, "shifted": False, "samples": len(self.window)}
        labels = set(self.reference) | set(self.window)
        ref_total, cur_total = sum(self.reference.values()), len(self.window)
        p = {k: self.reference.get(k, 0) / ref_total for k in labels}
        current = Counter(self.window)
        q = {k: current.get(k, 0) / cur_total for k in labels}
        score = self._js(p, q)
        return {"score": score, "shifted": score >= self.threshold, "samples": cur_total}


class OutcomeTracker:
    """Tracks empirical action outcomes and abstains without sufficient evidence."""
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])

    def record(self, state, action, success):
        row = self.counts[(str(state), str(action))]
        row[0] += 1
        row[1] += int(bool(success))

    @staticmethod
    def lower_bound(successes, trials, z=1.96):
        if not trials:
            return 0.0
        p = successes / trials
        den = 1 + z*z/trials
        center = (p + z*z/(2*trials)) / den
        margin = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / den
        return max(0.0, center-margin)

    def choose(self, state, actions, min_lower_bound=.0):
        if not 0 <= min_lower_bound <= 1:
            raise ValueError("min_lower_bound must be in [0, 1]")
        eligible = []
        for action in actions:
            n, s = self.counts[(str(state), str(action))]
            bound = self.lower_bound(s, n)
            if n and bound >= min_lower_bound:
                eligible.append((bound, s/n, str(action), action))
        return max(eligible)[3] if eligible else None
