"""Checksummed, atomic persistence for Train's core learning state."""
from __future__ import annotations
import json, os
from hashlib import sha256
from pathlib import Path
from .models import Observation, canonical
from .skills import Skill

SCHEMA_VERSION = 1


def _tuplify(value):
    if isinstance(value, list):
        return tuple(_tuplify(item) for item in value)
    if isinstance(value, dict):
        return {key: _tuplify(item) for key, item in value.items()}
    return value


def save_agent_checkpoint(agent, path, metadata=None):
    body = {
        "schema_version": SCHEMA_VERSION, "metadata": dict(metadata or {}),
        "learner": {"alpha": agent.learner.alpha, "gamma": agent.learner.gamma,
                    "epsilon": agent.learner.epsilon, "policy": agent.learner.export_policy(),
                    "replay": [[s, a, r, ns, list(na), done]
                               for s, a, r, ns, na, done in agent.learner.replay_buffer]},
        "episodes": [record.payload for record in agent.episodic.records()],
        "skills": agent.skills.export(),
        "outcomes": [[state, action, n, success]
                     for (state, action), (n, success) in agent.outcomes.counts.items()],
        "causal": [[group, action, n, success]
                   for (group, action), (n, success) in agent.causal.groups.items()],
        "curriculum": {key: [int(value[0]), float(value[1])]
                       for key, value in agent.curriculum.stats.items()},
        "counters": {"episodes_run": agent.episodes_run, "learning_steps": agent.learning_steps},
    }
    envelope = {"record": body, "digest": sha256(canonical(body).encode()).hexdigest()}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(envelope, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"path": str(target), "digest": envelope["digest"],
            "episodes": len(body["episodes"]), "policy_entries": len(body["learner"]["policy"]),
            "replay_entries": len(body["learner"]["replay"])}


def load_agent_checkpoint(agent, path):
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    body = envelope.get("record")
    if not isinstance(body, dict) or envelope.get("digest") != sha256(canonical(body).encode()).hexdigest():
        raise ValueError("Agent checkpoint integrity check failed")
    if body.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported agent checkpoint schema")
    learner = body.get("learner", {})
    policy, replay = learner.get("policy", {}), learner.get("replay", [])
    episodes, skill_rows = body.get("episodes", []), body.get("skills", [])
    if not isinstance(policy, dict) or not all(
            isinstance(row, list) and len(row) == 4 for row in body.get("outcomes", [])):
        raise ValueError("Invalid checkpoint structure")
    probe = type(agent.learner)(alpha=float(learner["alpha"]), gamma=float(learner["gamma"]),
                                epsilon=float(learner["epsilon"]), seed=0)
    probe.import_policy(policy)
    parsed_replay = []
    for row in replay:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("Invalid replay entry")
        state, action, reward, next_state, next_actions, done = row
        parsed_replay.append((_tuplify(state), _tuplify(action), float(reward),
                              _tuplify(next_state), tuple(_tuplify(next_actions)), bool(done)))
    parsed_episodes = [Observation(**row) for row in episodes]
    parsed_skills = [Skill(
        row["name"], _tuplify(row["preconditions"]), row["action"], _tuplify(row["effects"]),
        int(row.get("attempts", 0)), int(row.get("successes", 0)),
        list(row.get("provenance", [])), row.get("scope", "local"), row.get("domain"))
        for row in skill_rows]
    for row in body.get("outcomes", []) + body.get("causal", []):
        if len(row) != 4 or int(row[2]) < 0 or not 0 <= int(row[3]) <= int(row[2]):
            raise ValueError("Invalid checkpoint statistics")

    # Mutate the live agent only after all persisted components have been parsed.
    agent.learner.alpha, agent.learner.gamma, agent.learner.epsilon = probe.alpha, probe.gamma, probe.epsilon
    agent.learner.q = probe.q
    agent.learner.replay_buffer.clear()
    agent.learner.replay_buffer.extend(parsed_replay)
    from .memory import EpisodicMemory
    agent.episodic = EpisodicMemory()
    for observation in parsed_episodes:
        agent.episodic.append(observation)
    agent.skills.skills = {skill.name: skill for skill in parsed_skills}
    agent.outcomes.counts.clear()
    for state, action, n, success in body.get("outcomes", []):
        agent.outcomes.counts[(str(state), str(action))] = [int(n), int(success)]
    agent.causal.groups.clear()
    agent.causal.interventions.clear()
    for group, action, n, success in body.get("causal", []):
        agent.causal.groups[(str(group), str(action))] = [int(n), int(success)]
        total = agent.causal.interventions[str(action)]
        total[0] += int(n)
        total[1] += int(success)
    agent.curriculum.stats.clear()
    for key, value in body.get("curriculum", {}).items():
        agent.curriculum.stats[key] = [int(value[0]), float(value[1])]
    counters = body.get("counters", {})
    agent.episodes_run = int(counters.get("episodes_run", 0))
    agent.learning_steps = int(counters.get("learning_steps", 0))
    return {"loaded": True, "episodes": len(parsed_episodes), "policy_entries": len(probe.q),
            "replay_entries": len(parsed_replay), "skills": len(parsed_skills),
            "metadata": body.get("metadata", {})}
