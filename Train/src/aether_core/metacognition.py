"""Confidence calibration and preregistered experiments."""
from dataclasses import dataclass, field
from .models import new_id

@dataclass
class Entry:
    confidence: float
    correct: bool

class SelfModel:
    def __init__(self): self.entries = []
    def record(self, prediction, correct):
        if not 0 <= prediction.confidence <= 1: raise ValueError("confidence must be in [0,1]")
        self.entries.append(Entry(float(prediction.confidence), bool(correct)))
    @property
    def count(self): return len(self.entries)
    def brier_score(self):
        return sum((e.confidence-float(e.correct))**2 for e in self.entries)/len(self.entries) if self.entries else None
    def accuracy(self): return sum(e.correct for e in self.entries)/len(self.entries) if self.entries else None
    def calibration_gap(self, bins=5):
        if bins < 1: raise ValueError("bins must be positive")
        if not self.entries: return None
        gap, n = 0., len(self.entries)
        for i in range(bins):
            lo, hi = i/bins, (i+1)/bins
            group = [e for e in self.entries if lo <= e.confidence < hi or (i == bins-1 and e.confidence == 1)]
            if group:
                c = sum(e.confidence for e in group)/len(group); a = sum(e.correct for e in group)/len(group)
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

class ExperimentEngine:
    def __init__(self): self.items = {}
    def design(self, question, hypothesis_id, control, treatment, success_metric):
        e = Experiment(question, hypothesis_id, control, treatment, success_metric); self.items[e.id] = e; return e
    def preregister(self, eid):
        e = self.items[eid]
        if e.outcomes: raise ValueError("Cannot preregister after outcomes")
        e.preregistered = True; return e
    def record(self, eid, outcome):
        e = self.items[eid]
        if not e.preregistered: raise ValueError("Preregister before recording outcomes")
        e.outcomes.append(dict(outcome))
