"""Confidence calibration and randomized, preregistered experiments."""
from dataclasses import dataclass, field
import random
from collections import defaultdict
from .models import new_id


@dataclass
class Entry:
    confidence: float
    correct: bool


class SelfModel:
    def __init__(self):
        self.entries = []

    def record(self, prediction, correct):
        if not 0 <= prediction.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        self.entries.append(Entry(float(prediction.confidence), bool(correct)))

    @property
    def count(self):
        return len(self.entries)

    def brier_score(self):
        return sum((e.confidence-float(e.correct))**2 for e in self.entries)/len(self.entries) if self.entries else None

    def accuracy(self):
        return sum(e.correct for e in self.entries)/len(self.entries) if self.entries else None

    def calibration_gap(self, bins=5):
        if bins < 1:
            raise ValueError("bins must be positive")
        if not self.entries:
            return None
        gap, n = 0., len(self.entries)
        for i in range(bins):
            lo, hi = i/bins, (i+1)/bins
            group = [e for e in self.entries if lo <= e.confidence < hi or (i == bins-1 and e.confidence == 1)]
            if group:
                c = sum(e.confidence for e in group)/len(group)
                a = sum(e.correct for e in group)/len(group)
                gap += len(group)/n*abs(c-a)
        return gap


@dataclass
class Experiment:
    question: str
    hypothesis_id: str
    control: str
    treatment: str
    success_metric: str
    preregistered: bool = False
    id: str = field(default_factory=new_id)
    outcomes: list[dict] = field(default_factory=list)
    assignments: list[dict] = field(default_factory=list)


class ExperimentEngine:
    """Balanced randomized assignment within observed context strata."""
    def __init__(self, seed=0):
        self.items = {}
        self.rng = random.Random(seed)

    def design(self, question, hypothesis_id, control, treatment, success_metric):
        e = Experiment(question, hypothesis_id, control, treatment, success_metric)
        self.items[e.id] = e
        return e

    def preregister(self, eid):
        e = self.items[eid]
        if e.outcomes or e.assignments:
            raise ValueError("Cannot preregister after assignments or outcomes")
        e.preregistered = True
        return e

    def assign(self, eid, context):
        """Randomize control/treatment, balancing counts separately within each context."""
        e = self.items[eid]
        if not e.preregistered:
            raise ValueError("Preregister before assigning interventions")
        key = repr(context)
        counts = defaultdict(int)
        for row in e.assignments:
            if row["context_key"] == key:
                counts[row["arm"]] += 1
        if counts[e.control] < counts[e.treatment]:
            arm = e.control
        elif counts[e.treatment] < counts[e.control]:
            arm = e.treatment
        else:
            arm = self.rng.choice((e.control, e.treatment))
        assignment = {"index": len(e.assignments), "context": context,
                      "context_key": key, "arm": arm}
        e.assignments.append(assignment)
        return arm

    def record_trial(self, eid, context, outcome):
        e = self.items[eid]
        arm = self.assign(eid, context)
        e.outcomes.append({"assignment_index": len(e.assignments) - 1,
                           "context": context, "arm": arm, "outcome": dict(outcome)})
        return arm

    def record(self, eid, outcome):
        e = self.items[eid]
        if not e.preregistered:
            raise ValueError("Preregister before recording outcomes")
        e.outcomes.append(dict(outcome))

    def summary(self, eid):
        """Return arm means and an approximate independent-samples 95% interval."""
        e = self.items[eid]
        groups = {e.control: [], e.treatment: []}
        for row in e.outcomes:
            if "arm" in row and "outcome" in row:
                value = row["outcome"].get(e.success_metric)
                if isinstance(value, (int, float)):
                    groups[row["arm"]].append(float(value))
        import math
        result = {"control_n": len(groups[e.control]),
                  "treatment_n": len(groups[e.treatment])}
        if not groups[e.control] or not groups[e.treatment]:
            return result | {"ready": False}
        means = {arm: sum(values)/len(values) for arm, values in groups.items()}
        def variance(values):
            mean = sum(values)/len(values)
            return sum((x-mean)**2 for x in values)/(len(values)-1) if len(values)>1 else 0.0
        difference = means[e.treatment] - means[e.control]
        se = math.sqrt(variance(groups[e.treatment])/len(groups[e.treatment]) +
                       variance(groups[e.control])/len(groups[e.control]))
        return result | {"ready": True, "control_mean": means[e.control],
                         "treatment_mean": means[e.treatment],
                         "difference": difference,
                         "approx_95_interval": [difference-1.96*se, difference+1.96*se],
                         "interpretation": "randomized estimate within recorded context strata; check balance and sample size"}
