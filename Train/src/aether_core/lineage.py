"""Atomic, checksummed generation snapshots with validated inheritance."""
import json
import os
from hashlib import sha256
from pathlib import Path
from .skills import Skill
from .models import Observation, canonical

class LineageStore:
    """Versioned inheritance of policy, skills and episodic evidence."""
    SCHEMA_VERSION = 2

    def __init__(self, path): self.path = Path(path)

    def save(self, generation, parent, learner, skills, metrics, episodic=None):
        if generation < 0:
            raise ValueError("generation must be non-negative")
        episodes = [r.payload for r in episodic.records()] if episodic else []
        body = {"schema_version": self.SCHEMA_VERSION, "generation": generation,
                "parent": parent, "policy": learner.export_policy(),
                "skills": skills.export(), "episodes": episodes, "metrics": dict(metrics)}
        envelope = {"record": body, "digest": sha256(canonical(body).encode()).hexdigest()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps(envelope, sort_keys=True, indent=2))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return body

    def _read(self):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if "record" not in data:  # read-only compatibility with v1 snapshots
            return data
        record = data["record"]
        if data.get("digest") != sha256(canonical(record).encode()).hexdigest():
            raise ValueError("Lineage snapshot integrity check failed")
        if record.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("Unsupported lineage schema version")
        return record

    def inherit(self, learner, skills, episodic=None):
        if not self.path.exists(): return False
        record = self._read()
        policy = record.get("policy", {})
        skill_rows = record.get("skills", [])
        episode_rows = record.get("episodes", [])
        # Validate the complete snapshot before mutating any destination object.
        if not isinstance(policy, dict) or not isinstance(skill_rows, list) or not isinstance(episode_rows, list):
            raise ValueError("Invalid lineage snapshot structure")
        parsed_skills = [Skill(**row) for row in skill_rows]
        parsed_episodes = [Observation(**payload) for payload in episode_rows]
        parsed_policy = {}
        for key, value in policy.items():
            if not isinstance(key, str) or "\t" not in key:
                raise ValueError("Invalid policy key in lineage snapshot")
            parsed_policy[key] = float(value)
        learner.import_policy(parsed_policy)
        for skill in parsed_skills:
            skills.skills[skill.name] = skill
        if episodic is not None:
            for observation in parsed_episodes:
                episodic.append(observation)
        return True
