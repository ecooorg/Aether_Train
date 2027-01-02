"""Atomic, checksummed generation snapshots with validated multi-parent inheritance."""
import copy
import json
import os
from math import isfinite
from hashlib import sha256
from pathlib import Path
from .skills import Skill
from .models import Observation, canonical
from .memory import EpisodicMemory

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
        if "record" not in data:
            return data
        record = data["record"]
        if data.get("digest") != sha256(canonical(record).encode()).hexdigest():
            raise ValueError("Lineage snapshot integrity check failed")
        if record.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("Unsupported lineage schema version")
        return record

    @staticmethod
    def _validated(record):
        policy = record.get("policy", {})
        skill_rows = record.get("skills", [])
        episode_rows = record.get("episodes", [])
        if not isinstance(policy, dict) or not isinstance(skill_rows, list) or not isinstance(episode_rows, list):
            raise ValueError("Invalid lineage snapshot structure")
        parsed_skills = [Skill(**row) for row in skill_rows]
        for skill in parsed_skills:
            for stats in skill.evidence_stats.values():
                if (not isinstance(stats, list) or len(stats) != 2
                        or int(stats[0]) < 0 or int(stats[1]) < 0
                        or int(stats[1]) > int(stats[0])):
                    raise ValueError("Invalid lineage skill evidence statistics")
        parsed_episodes = [Observation(**payload) for payload in episode_rows]
        parsed_policy = {}
        for key, value in policy.items():
            if not isinstance(key, str) or "\t" not in key:
                raise ValueError("Invalid policy key in lineage snapshot")
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError("Non-finite policy value in lineage snapshot")
            parsed_policy[key] = numeric
        return parsed_policy, parsed_skills, parsed_episodes

    def inherit(self, learner, skills, episodic=None):
        if not self.path.exists(): return False
        policy, parsed_skills, parsed_episodes = self._validated(self._read())
        # Inherit only missing Q entries; a child's local experience takes precedence.
        for key, value in policy.items():
            if not isinstance(key, str) or "\t" not in key:
                raise ValueError("invalid lineage policy key")
            numeric = float(value)
            if not isfinite(numeric):
                raise ValueError("lineage policy values must be finite")
            state, action = key.split("\t", 1)
            learner.q.setdefault((state, action), numeric)
        for skill in parsed_skills:
            current = skills.skills.get(skill.name)
            if current is None:
                skills.skills[skill.name] = skill
                continue
            if (current.preconditions, current.action, current.effects) != (
                    skill.preconditions, skill.action, skill.effects):
                # A parent's conflicting definition must never overwrite local knowledge.
                continue
            if (not current.provenance or not skill.provenance
                    or set(current.provenance).intersection(skill.provenance)):
                # Missing or shared evidence cannot establish independent replication.
                continue
            current.attempts += skill.attempts
            current.successes += skill.successes
            current.provenance = list(dict.fromkeys(current.provenance + skill.provenance))
            current.evidence_domains = list(dict.fromkeys(
                current.evidence_domains + skill.evidence_domains))
            for source, stats in skill.evidence_stats.items():
                current_stats = current.evidence_stats.setdefault(source, [0, 0])
                current_stats[0] += stats[0]
                current_stats[1] += stats[1]
            if current.scope != "global" or skill.scope != "global":
                current.scope = "local"
            if current.domain != skill.domain:
                current.scope, current.domain = "local", None
        if episodic is not None:
            existing = {r.payload.get("id") for r in episodic.records()}
            for observation in parsed_episodes:
                if observation.id not in existing:
                    episodic.append(observation)
                    existing.add(observation.id)
        return True

    def merge(self, parent_paths, learner, skills, episodic=None, metrics=None):
        """Merge validated parents: average shared policy values and combine evidence."""
        if len(parent_paths) < 2:
            raise ValueError("multi-parent merge requires at least two parents")
        records = [LineageStore(path)._read() for path in parent_paths]
        validated = [self._validated(record) for record in records]
        policy_values = {}
        for policy, _, _ in validated:
            for key, value in policy.items():
                policy_values.setdefault(key, []).append(value)
        merged_policy = {key: sum(values)/len(values) for key, values in policy_values.items()}
        # Preserve child-local policy values while filling entries from parent consensus.
        for key, value in merged_policy.items():
            if not isinstance(key, str) or "\t" not in key:
                raise ValueError("invalid merged lineage policy key")
            state, action = key.split("\t", 1)
            learner.q.setdefault((state, action), value)

        merged_skills = {name: copy.deepcopy(skill) for name, skill in skills.skills.items()}
        conflicts = []
        for _, skill_rows, _ in validated:
            for skill in skill_rows:
                current = merged_skills.get(skill.name)
                if current is None:
                    merged_skills[skill.name] = Skill(
                        skill.name, dict(skill.preconditions), skill.action,
                        dict(skill.effects), skill.attempts, skill.successes,
                        list(dict.fromkeys(skill.provenance)), skill.scope, skill.domain,
                        list(dict.fromkeys(skill.evidence_domains)),
                        {source: list(stats) for source, stats in skill.evidence_stats.items()})
                elif (current.preconditions, current.action, current.effects) == (skill.preconditions, skill.action, skill.effects):
                    overlap = set(current.provenance).intersection(skill.provenance)
                    if not current.provenance or not skill.provenance or overlap:
                        # Missing or shared evidence cannot establish independent replication.
                        current.scope, current.domain = "local", None
                        conflicts.append(skill.name)
                    else:
                        current.attempts += skill.attempts
                        current.successes += skill.successes
                        current.provenance = list(dict.fromkeys(current.provenance + skill.provenance))
                        current.evidence_domains = list(dict.fromkeys(
                            current.evidence_domains + skill.evidence_domains))
                        for source, stats in skill.evidence_stats.items():
                            current_stats = current.evidence_stats.setdefault(source, [0, 0])
                            current_stats[0] += stats[0]
                            current_stats[1] += stats[1]
                        if current.scope != "global" or skill.scope != "global":
                            current.scope = "local"
                        if current.domain != skill.domain:
                            current.scope, current.domain = "local", None
                else:
                    conflicts.append(skill.name)
        skills.skills.clear()
        skills.skills.update(merged_skills)

        target_memory = episodic if episodic is not None else EpisodicMemory()
        existing = {r.payload.get("id") for r in target_memory.records()}
        for _, _, episodes in validated:
            for observation in episodes:
                if observation.id not in existing:
                    target_memory.append(observation)
                    existing.add(observation.id)
        generation = max(int(r.get("generation", 0)) for r in records) + 1
        result = self.save(generation, [str(p) for p in parent_paths], learner, skills,
                           dict(metrics or {}), target_memory)
        return {"generation": generation, "parents": [str(p) for p in parent_paths],
                "merged_policy_entries": len(merged_policy), "merged_skills": len(merged_skills),
                "skill_conflicts": sorted(set(conflicts)), "snapshot": result}
