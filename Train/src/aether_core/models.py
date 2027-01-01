from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any
import json, time, uuid

def new_id(): return uuid.uuid4().hex
def canonical(value): return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

@dataclass(frozen=True)
class Observation:
    subject: str
    predicate: str
    value: Any
    context: dict[str, Any] = field(default_factory=dict)
    source: str = "environment"
    observed_at: float = field(default_factory=time.time)
    id: str = field(default_factory=new_id)
    def to_dict(self): return asdict(self)

@dataclass
class Hypothesis:
    statement: str
    support: int = 0
    contradiction: int = 0
    provenance: list[str] = field(default_factory=list)
    confidence: float = 0.5
    status: str = "provisional"
    id: str = field(default_factory=new_id)
    def update(self, supports: bool, evidence_id: str):
        if evidence_id in self.provenance:
            return self
        self.support += int(bool(supports))
        self.contradiction += int(not bool(supports))
        self.provenance.append(evidence_id)
        self.confidence = (self.support + 1) / (self.support + self.contradiction + 2)
        self.status = "supported" if self.confidence >= .8 else ("refuted" if self.confidence <= .2 else "provisional")
        return self

@dataclass(frozen=True)
class Action:
    name: str
    expected_value: float = 0.0
    information_gain: float = 0.0
    risk: float = 0.0
    cost: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class Prediction:
    action: str
    expected_outcome: str
    confidence: float
    created_at: float = field(default_factory=time.time)
    id: str = field(default_factory=new_id)

@dataclass
class Evaluation:
    candidate: str
    baseline: str
    metric_deltas: dict[str, float]
    lower_bounds: dict[str, float]
    regressions: list[str] = field(default_factory=list)
    independent: bool = False
    sample_size: int = 0
