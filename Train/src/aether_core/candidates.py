"""Append-only, hash-chained registry for bounded numeric policy candidates."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import json
from .models import canonical
from .population import PolicyGenome


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    parent_id: str | None
    generation: int
    genome: dict
    evaluation: dict
    previous_hash: str
    digest: str


class CandidateRegistry:
    GENESIS = "0" * 64

    def __init__(self, path):
        self.path = Path(path)
        self._records: list[CandidateRecord] = []
        if self.path.exists():
            self._load()

    def records(self):
        return tuple(self._records)

    @staticmethod
    def _validate_genome(genome):
        values = asdict(genome)
        bounds = {"alpha": (.02, .8), "gamma": (.1, .99),
                  "epsilon": (.01, .5), "risk_penalty": (.1, 3.)}
        if set(values) != set(bounds):
            raise ValueError("unexpected policy genome schema")
        for name, (low, high) in bounds.items():
            value = values[name]
            if not isinstance(value, (int, float)) or not low <= value <= high:
                raise ValueError(f"policy parameter {name} outside allowed bounds")
        return values

    def register(self, candidate_id: str, parent_id: str | None, generation: int,
                 genome: PolicyGenome, evaluation: dict):
        if not candidate_id or generation < 0:
            raise ValueError("candidate_id and non-negative generation are required")
        if any(r.candidate_id == candidate_id for r in self._records):
            raise ValueError("candidate_id already exists")
        if parent_id is not None and not any(r.candidate_id == parent_id for r in self._records):
            raise ValueError("parent candidate is not registered")
        if parent_id is not None:
            parent = next(r for r in self._records if r.candidate_id == parent_id)
            if generation != parent.generation + 1:
                raise ValueError("child generation must immediately follow parent")
        values = self._validate_genome(genome)
        previous = self._records[-1].digest if self._records else self.GENESIS
        body = {"candidate_id": candidate_id, "parent_id": parent_id, "generation": generation,
                "genome": values, "evaluation": dict(evaluation), "previous_hash": previous}
        digest = sha256(canonical(body).encode()).hexdigest()
        record = CandidateRecord(**body, digest=digest)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(canonical(asdict(record)) + "\n")
        self._records.append(record)
        return record

    def verify(self):
        previous = self.GENESIS
        seen = set()
        for record in self._records:
            body = {"candidate_id": record.candidate_id, "parent_id": record.parent_id,
                    "generation": record.generation, "genome": record.genome,
                    "evaluation": record.evaluation, "previous_hash": previous}
            if record.previous_hash != previous or record.digest != sha256(canonical(body).encode()).hexdigest():
                return False
            if record.candidate_id in seen:
                return False
            if record.parent_id is not None and record.parent_id not in seen:
                return False
            try:
                values = record.genome
                for key, (low, high) in {"alpha": (.02,.8), "gamma": (.1,.99),
                                         "epsilon": (.01,.5), "risk_penalty": (.1,3.)}.items():
                    if not low <= float(values[key]) <= high:
                        return False
            except (KeyError, TypeError, ValueError):
                return False
            seen.add(record.candidate_id)
            previous = record.digest
        return True

    def _load(self):
        for line in self.path.read_text(encoding="utf-8").splitlines():
            data = json.loads(line)
            self._records.append(CandidateRecord(**data))
        if not self.verify():
            raise ValueError("Candidate registry integrity check failed")
