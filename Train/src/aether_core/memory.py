"""Append-only, hash-chained episodic memory; integrity, not encryption."""
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import json
import os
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
        if not isinstance(observation, Observation):
            raise TypeError("observation must be an Observation")
        payload = observation.to_dict()
        prev = self._records[-1].digest if self._records else self.GENESIS
        body = {"sequence": len(self._records), "payload": payload, "previous_hash": prev}
        digest = sha256(canonical(body).encode()).hexdigest()
        rec = MemoryRecord(body["sequence"], payload, prev, digest)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Persist before mutating memory so failed writes cannot create a
            # false in-memory success that disappears on restart.
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(canonical({**body, "digest": digest}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        self._records.append(rec)
        return rec

    def records(self): return tuple(self._records)

    def find(self, subject=None, predicate=None):
        return [r for r in self._records if
                (subject is None or r.payload["subject"] == subject) and
                (predicate is None or r.payload["predicate"] == predicate)]

    def verify(self):
        prev = self.GENESIS
        for i, r in enumerate(self._records):
            body = {"sequence": i, "payload": r.payload, "previous_hash": prev}
            if r.sequence != i or r.previous_hash != prev:
                return False
            if r.digest != sha256(canonical(body).encode()).hexdigest():
                return False
            if not isinstance(r.payload, dict) or not {"subject", "predicate", "value"} <= r.payload.keys():
                return False
            prev = r.digest
        return True

    def _load(self):
        loaded = []
        with self.path.open("r", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f"Blank memory record at line {number}")
                try:
                    x = json.loads(line)
                    loaded.append(MemoryRecord(x["sequence"], x["payload"],
                                               x["previous_hash"], x["digest"]))
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid memory record at line {number}") from exc
        self._records = loaded
        if not self.verify():
            raise ValueError("Episodic memory integrity check failed")

class SemanticMemory:
    def __init__(self): self.hypotheses = {}
    def add(self, hypothesis): self.hypotheses[hypothesis.id] = hypothesis
    def supported(self): return [h for h in self.hypotheses.values() if h.status == "supported"]
