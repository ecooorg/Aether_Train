"""Append-only, hash-chained episodic memory; integrity, not encryption."""
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import json
from .models import Observation, canonical

@dataclass(frozen=True)
class MemoryRecord:
    sequence: int
    payload: dict
    previous_hash: str
    digest: str

class EpisodicMemory:
    GENESIS = "0" * 64
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._records = []
        if self.path and self.path.exists(): self._load()
    def append(self, observation: Observation):
        payload = observation.to_dict()
        prev = self._records[-1].digest if self._records else self.GENESIS
        body = {"sequence": len(self._records), "payload": payload, "previous_hash": prev}
        digest = sha256(canonical(body).encode()).hexdigest()
        rec = MemoryRecord(body["sequence"], payload, prev, digest); self._records.append(rec)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f: f.write(canonical({**body, "digest": digest}) + "\n")
        return rec
    def records(self): return tuple(self._records)
    def find(self, subject=None, predicate=None):
        return [r for r in self._records if (subject is None or r.payload["subject"] == subject) and (predicate is None or r.payload["predicate"] == predicate)]
    def verify(self):
        prev = self.GENESIS
        for i, r in enumerate(self._records):
            body = {"sequence": i, "payload": r.payload, "previous_hash": prev}
            if r.sequence != i or r.previous_hash != prev or r.digest != sha256(canonical(body).encode()).hexdigest(): return False
            prev = r.digest
        return True
    def _load(self):
        for line in self.path.read_text(encoding="utf-8").splitlines():
            x = json.loads(line); self._records.append(MemoryRecord(x["sequence"], x["payload"], x["previous_hash"], x["digest"]))
        if not self.verify(): raise ValueError("Episodic memory integrity check failed")

class SemanticMemory:
    def __init__(self): self.hypotheses = {}
    def add(self, hypothesis): self.hypotheses[hypothesis.id] = hypothesis
    def supported(self): return [h for h in self.hypotheses.values() if h.status == "supported"]
