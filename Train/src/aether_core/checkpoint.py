"""Checksummed, atomic persistence for Train's durable learning and reasoning state."""
from __future__ import annotations

import json
import os
import random
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path

from .models import Observation, Hypothesis, canonical
from .skills import Skill
from .metacognition import Entry, Experiment
from .population import PolicyGenome, PolicyPopulation
from .uncertainty import DistributionShiftDetector

SCHEMA_VERSION = 2


def _tuplify(value):
    if isinstance(value, list):
        return tuple(_tuplify(x) for x in value)
    if isinstance(value, dict):
        return {k: _tuplify(v) for k, v in value.items()}
    return value


def save_agent_checkpoint(agent, path, metadata=None):
    body = {
        "schema_version": SCHEMA_VERSION,
        "metadata": dict(metadata or {}),
        "learner": {
            "alpha": agent.learner.alpha,
            "gamma": agent.learner.gamma,
            "epsilon": agent.learner.epsilon,
            "policy": agent.learner.export_policy(),
            "rng_state": agent.learner.rng.getstate(),
            "replay": [[s, a, r, ns, list(na), d]
                       for s, a, r, ns, na, d in agent.learner.replay_buffer],
        },
        "episodes": [r.payload for r in agent.episodic.records()],
        "skills": agent.skills.export(),
        "outcomes": [[s, a, n, success]
                     for (s, a), (n, success) in agent.outcomes.counts.items()],
        "causal": [[g, a, n, s] for (g, a), (n, s) in agent.causal.groups.items()],
        "curriculum": {k: [int(v[0]), float(v[1])]
                       for k, v in agent.curriculum.stats.items()},
        "world": [[subject, predicate, values]
                  for (subject, predicate), values in agent.world._values.items()],
        "beliefs": {
            "prior": agent.beliefs.prior,
            "counts": [[key, dict(counts)] for key, counts in agent.beliefs._counts.items()],
        },
        "hypotheses": [
            {"statement": h.statement, "support": h.support,
             "contradiction": h.contradiction, "provenance": list(h.provenance),
             "confidence": h.confidence, "status": h.status, "id": h.id}
            for h in agent.hypotheses._items.values()
        ],
        "semantic": {
            "sources": [[key, list(value)] for key, value in agent.semantic.sources.items()],
            "evidence_ids": sorted(agent.semantic._evidence_ids),
        },
        "self_model": [
            {"confidence": entry.confidence, "correct": entry.correct}
            for entry in agent.self_model.entries
        ],
        "experiments": [
            {"question": e.question, "hypothesis_id": e.hypothesis_id,
             "control": e.control, "treatment": e.treatment,
             "success_metric": e.success_metric, "preregistered": e.preregistered,
             "id": e.id, "outcomes": list(e.outcomes),
             "assignments": list(e.assignments)}
            for e in agent.experiments.items.values()
        ],
        "experiment_rng_state": agent.experiments.rng.getstate(),
        "counters": {"episodes_run": agent.episodes_run,
                    "learning_steps": agent.learning_steps},
        "active_plan": list(agent.active_plan),
        "plan_states": list(agent.plan_states),
        "plan_index": agent.plan_index,
        "population": {
            "size": agent.population.size,
            "members": [vars(member) for member in agent.population.members],
            "rng_state": agent.population.rng.getstate(),
        },
        "shift_detectors": {
            key: {
                "window_size": detector.window_size,
                "threshold": detector.threshold,
                "min_samples": detector.min_samples,
                "reference": dict(detector.reference),
                "window": list(detector.window),
            }
            for key, detector in agent.shift_detectors.items()
        },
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
            "episodes": len(body["episodes"]),
            "policy_entries": len(body["learner"]["policy"]),
            "replay_entries": len(body["learner"]["replay"])}


def load_agent_checkpoint(agent, path):
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    body = envelope.get("record")
    if (not isinstance(body, dict)
            or envelope.get("digest") != sha256(canonical(body).encode()).hexdigest()):
        raise ValueError("Agent checkpoint integrity check failed")
    version = body.get("schema_version")
    if version == 1:
        # Schema 1 stored the core policy/memory state but not the newer reasoning fields.
        body = dict(body)
        body["schema_version"] = SCHEMA_VERSION
        body.setdefault("world", [])
        body.setdefault("beliefs", {"prior": 1.0, "counts": []})
        body.setdefault("hypotheses", [])
        body.setdefault("semantic", {"sources": [], "evidence_ids": []})
        body.setdefault("self_model", [])
        body["experiments"] = [
            dict(row, assignments=row.get("assignments", []))
            for row in body.get("experiments", [])
        ]
    elif version != SCHEMA_VERSION:
        raise ValueError("Unsupported agent checkpoint schema")

    learner = body.get("learner", {})
    policy, replay = learner.get("policy", {}), learner.get("replay", [])
    episodes, skill_rows = body.get("episodes", []), body.get("skills", [])
    if not isinstance(policy, dict):
        raise ValueError("Invalid checkpoint policy")
    for row in body.get("outcomes", []) + body.get("causal", []):
        if len(row) != 4 or int(row[2]) < 0 or not 0 <= int(row[3]) <= int(row[2]):
            raise ValueError("Invalid checkpoint statistics")

    probe = type(agent.learner)(
        alpha=float(learner["alpha"]), gamma=float(learner["gamma"]),
        epsilon=float(learner["epsilon"]), seed=0)
    probe.import_policy(policy)
    if "rng_state" in learner:
        probe.rng.setstate(_tuplify(learner["rng_state"]))

    parsed_replay = []
    for row in replay:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("Invalid replay entry")
        state, action, reward, next_state, next_actions, done = row
        parsed_replay.append((_tuplify(state), _tuplify(action), float(reward),
                              _tuplify(next_state), tuple(_tuplify(next_actions)), bool(done)))

    parsed_episodes = [Observation(**row) for row in episodes]
    parsed_skills = []
    for row in skill_rows:
        raw_stats = row.get("evidence_stats", {})
        if not isinstance(raw_stats, dict):
            raise ValueError("Invalid checkpoint skill evidence statistics")
        evidence_stats = {}
        for source, stats in raw_stats.items():
            if (not isinstance(stats, list) or len(stats) != 2
                    or int(stats[0]) < 0 or int(stats[1]) < 0
                    or int(stats[1]) > int(stats[0])):
                raise ValueError("Invalid checkpoint skill evidence statistics")
            evidence_stats[str(source)] = [int(stats[0]), int(stats[1])]
        parsed_skills.append(Skill(
            row["name"], _tuplify(row["preconditions"]), row["action"],
            _tuplify(row["effects"]), int(row.get("attempts", 0)),
            int(row.get("successes", 0)), list(row.get("provenance", [])),
            row.get("scope", "local"), row.get("domain"),
            list(row.get("evidence_domains", [])), evidence_stats))
    parsed_active_plan = [_tuplify(action) for action in body.get("active_plan", [])]
    parsed_plan_states = [_tuplify(state) for state in body.get("plan_states", [])]
    parsed_plan_index = int(body.get("plan_index", 0))
    if ((parsed_active_plan and len(parsed_plan_states) != len(parsed_active_plan) + 1)
            or (not parsed_active_plan and parsed_plan_states)
            or parsed_plan_index < 0
            or (parsed_active_plan and parsed_plan_index >= len(parsed_active_plan))
            or (not parsed_active_plan and parsed_plan_index != 0)):
        raise ValueError("Invalid checkpoint plan state")
    parsed_population = None
    population_row = body.get("population")
    if population_row is not None:
        population_size = int(population_row["size"])
        members = [PolicyGenome(**row) for row in population_row["members"]]
        if population_size < 2 or len(members) != population_size:
            raise ValueError("Invalid policy population checkpoint")
        population_rng = random.Random()
        population_rng.setstate(_tuplify(population_row["rng_state"]))
        parsed_population = PolicyPopulation(seed=0, size=population_size)
        parsed_population.members = members
        parsed_population.rng.setstate(population_rng.getstate())

    parsed_shift_detectors = None
    if "shift_detectors" in body:
        parsed_shift_detectors = {}
        for key, row in body["shift_detectors"].items():
            detector = DistributionShiftDetector(
                int(row["window_size"]), float(row["threshold"]), int(row["min_samples"]))
            reference = Counter({str(label): int(count)
                                 for label, count in row["reference"].items()})
            window = [str(value) for value in row["window"]]
            if len(window) > detector.window_size or any(count < 0 for count in reference.values()):
                raise ValueError("Invalid distribution-shift checkpoint")
            detector.reference = reference
            detector.window = deque(window, maxlen=detector.window_size)
            parsed_shift_detectors[key] = detector

    parsed_hypotheses = [Hypothesis(**row) for row in body.get("hypotheses", [])]
    parsed_experiments = []
    for row in body.get("experiments", []):
        experiment_row = dict(row)
        experiment_row["control"] = _tuplify(experiment_row["control"])
        experiment_row["treatment"] = _tuplify(experiment_row["treatment"])
        experiment_row["assignments"] = [
            _tuplify(item) for item in experiment_row.get("assignments", [])]
        experiment_row["outcomes"] = [
            _tuplify(item) for item in experiment_row.get("outcomes", [])]
        parsed_experiments.append(Experiment(**experiment_row))

    # All parsing and integrity checks happen before the live agent is mutated.
    agent.learner.alpha = probe.alpha
    agent.learner.gamma = probe.gamma
    agent.learner.epsilon = probe.epsilon
    agent.learner.q = probe.q
    agent.learner.rng.setstate(probe.rng.getstate())
    agent.learner.replay_buffer.clear()
    agent.learner.replay_buffer.extend(parsed_replay)

    from .memory import EpisodicMemory
    agent.episodic = EpisodicMemory()
    for observation in parsed_episodes:
        agent.episodic.append(observation)

    agent.skills.skills = {skill.name: skill for skill in parsed_skills}
    agent.outcomes.counts.clear()
    for state, action, trials, successes in body.get("outcomes", []):
        agent.outcomes.counts[(str(state), str(action))] = [int(trials), int(successes)]

    agent.causal.groups.clear()
    agent.causal.interventions.clear()
    for group, action, trials, successes in body.get("causal", []):
        agent.causal.groups[(str(group), str(action))] = [int(trials), int(successes)]
        total = agent.causal.interventions[str(action)]
        total[0] += int(trials)
        total[1] += int(successes)

    agent.curriculum.stats.clear()
    for key, value in body.get("curriculum", {}).items():
        agent.curriculum.stats[key] = [int(value[0]), float(value[1])]

    agent.world._values.clear()
    for subject, predicate, values in body.get("world", []):
        agent.world._values[(subject, predicate)] = list(values)

    from collections import Counter
    agent.beliefs.prior = float(body.get("beliefs", {}).get("prior", 1.0))
    agent.beliefs._counts.clear()
    for key, counts in body.get("beliefs", {}).get("counts", []):
        agent.beliefs._counts[key] = Counter(counts)

    agent.hypotheses._items = {h.id: h for h in parsed_hypotheses}
    agent.semantic.hypotheses = dict(agent.hypotheses._items)
    agent.semantic.sources.clear()
    for key, value in body.get("semantic", {}).get("sources", []):
        agent.semantic.sources[key] = [int(value[0]), int(value[1])]
    agent.semantic._evidence_ids = set(body.get("semantic", {}).get("evidence_ids", []))

    agent.self_model.entries = [
        Entry(float(row["confidence"]), bool(row["correct"]))
        for row in body.get("self_model", [])
    ]
    agent.experiments.items = {e.id: e for e in parsed_experiments}
    if "experiment_rng_state" in body:
        agent.experiments.rng.setstate(_tuplify(body["experiment_rng_state"]))
    agent.active_plan = parsed_active_plan
    agent.plan_states = parsed_plan_states
    agent.plan_index = parsed_plan_index
    if parsed_population is not None:
        agent.population.size = parsed_population.size
        agent.population.members = parsed_population.members
        agent.population.rng.setstate(parsed_population.rng.getstate())
    if parsed_shift_detectors is not None:
        agent.shift_detectors = parsed_shift_detectors

    counters = body.get("counters", {})
    agent.episodes_run = int(counters.get("episodes_run", 0))
    agent.learning_steps = int(counters.get("learning_steps", 0))
    return {"loaded": True, "episodes": len(parsed_episodes),
            "policy_entries": len(probe.q), "replay_entries": len(parsed_replay),
            "skills": len(parsed_skills), "hypotheses": len(parsed_hypotheses),
            "metadata": body.get("metadata", {})}
