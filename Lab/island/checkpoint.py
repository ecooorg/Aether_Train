"""Atomic, checksummed JSON checkpoints for the complete Train island adapter."""
from __future__ import annotations

import json
import os
import random
import tempfile
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path

from aether_core import TrainAgent
from aether_core.models import canonical
from aether_core.skills import Skill, SkillLibrary
from .physics import Thing
from . import world as w

SCHEMA_VERSION = 1


def _pack(value):
    if isinstance(value, Thing):
        return {"__train_type__": "Thing", "items": list(value)}
    if isinstance(value, tuple):
        return {"__train_type__": "tuple", "items": [_pack(item) for item in value]}
    if isinstance(value, set):
        items = [_pack(item) for item in value]
        return {"__train_type__": "set", "items": sorted(items, key=canonical)}
    if isinstance(value, deque):
        return {"__train_type__": "deque", "maxlen": value.maxlen,
                "items": [_pack(item) for item in value]}
    if isinstance(value, dict):
        return {"__train_type__": "dict",
                "items": [[_pack(key), _pack(item)] for key, item in value.items()]}
    if isinstance(value, list):
        return [_pack(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def _unpack(value):
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("__train_type__")
    if kind == "Thing":
        return Thing(*value["items"])
    if kind == "tuple":
        return tuple(_unpack(item) for item in value["items"])
    if kind == "set":
        return set(_unpack(item) for item in value["items"])
    if kind == "deque":
        return deque((_unpack(item) for item in value["items"]), maxlen=value.get("maxlen"))
    if kind == "dict":
        return {_unpack(key): _unpack(item) for key, item in value["items"]}
    return {key: _unpack(item) for key, item in value.items()}


def _adapter_state(agent):
    return {
        "seed": agent.seed,
        "rng_state": agent.rng.getstate(),
        "exam_rng_state": agent.exam_rng.getstate(),
        "acts": agent.acts,
        "memory": agent.memory,
        "noise_guard": agent.noise_guard,
        "goals": agent.goals,
        "rote": agent.rote,
        "transfer_domain": agent.transfer_domain,
        "transfer_read_only": agent.transfer_read_only,
        "changed": agent.changed,
        "visited": agent.visited,
        "blocked": agent.blocked,
        "blocked_at": agent.blocked_at,
        "seen": agent.seen,
        "flicker": dict(agent.flicker),
        "aim": agent.aim,
        "food": agent.food,
        "eaten": agent.eaten,
        "slips": agent.slips,
        "moves": agent.moves,
        "cell_history": dict(agent.cell_history),
        "noise_cells": agent.noise_cells,
        "pending": agent.pending,
        "special_visited": agent.special_visited,
        "last_action": agent.last_action,
        "before": agent.before,
        "previous_state": agent.previous_state,
        "day": agent.day,
        "move_costs": {key: list(values) for key, values in agent._move_costs.items()},
        "baseline_cost": agent._baseline_cost,
        "last_action_step": agent._last_action_step,
        "last_forecast": agent._last_forecast,
        "update_number": agent._update_number,
        "pending_experiment": agent._pending_experiment,
        "inducer_samples": dict(agent.inducer.samples),
    }


def save_island_checkpoint(agent, path, metadata=None):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        core_path = Path(folder) / "core.json"
        agent.core.save_checkpoint(core_path, {"seed": agent.seed})
        core_checkpoint = json.loads(core_path.read_text(encoding="utf-8"))

    body = {
        "schema_version": SCHEMA_VERSION,
        "metadata": dict(metadata or {}),
        "core": core_checkpoint,
        "adapter": _pack(_adapter_state(agent)),
        "transfer_skills": _pack(agent.transfer_skills.export()
                                 if agent.transfer_skills is not None else []),
        "transfer_rules": _pack(agent.transfer_rules.export()
                                if agent.transfer_rules is not None else []),
    }
    envelope = {"record": body, "digest": sha256(canonical(body).encode()).hexdigest()}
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
            "policy_entries": len(agent.core.learner.q),
            "memory_records": len(agent.core.episodic.records()),
            "inducer_samples": sum(map(len, agent.inducer.samples.values())),
            "transfer_rules": len(agent.transfer_rules.rules)
            if agent.transfer_rules is not None else 0}


def load_island_checkpoint(agent, path):
    from .train_adapter import TransitionInducer

    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    body = envelope.get("record")
    if (not isinstance(body, dict)
            or envelope.get("digest") != sha256(canonical(body).encode()).hexdigest()):
        raise ValueError("Island checkpoint integrity check failed")
    if body.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported island checkpoint schema")

    adapter = _unpack(body.get("adapter"))
    if not isinstance(adapter, dict) or int(adapter.get("seed", -1)) != agent.seed:
        raise ValueError("Island checkpoint seed or adapter state mismatch")
    required = {
        "rng_state", "exam_rng_state", "acts", "memory", "noise_guard", "goals",
        "rote", "transfer_domain", "changed", "visited", "blocked", "seen",
        "cell_history", "noise_cells", "pending", "last_action", "before",
        "previous_state", "day", "move_costs", "baseline_cost",
        "last_action_step", "last_forecast", "update_number", "inducer_samples",
    }
    if not required.issubset(adapter):
        raise ValueError("Incomplete island adapter checkpoint")

    # Restore the core into a temporary agent before mutating the live adapter.
    restored_core = TrainAgent(seed=agent.seed)
    with tempfile.TemporaryDirectory() as folder:
        core_path = Path(folder) / "core.json"
        core_path.write_text(json.dumps(body["core"]), encoding="utf-8")
        restored_core.load_checkpoint(core_path)

    pending_experiment = adapter.get("pending_experiment")
    if pending_experiment is not None:
        if (not isinstance(pending_experiment, (tuple, list))
                or len(pending_experiment) != 2):
            raise ValueError("Invalid pending experiment checkpoint")
        experiment_id, assignment_index = pending_experiment
        experiment = restored_core.experiments.items.get(experiment_id)
        if (experiment is None or not isinstance(assignment_index, int)
                or not 0 <= assignment_index < len(experiment.assignments)):
            raise ValueError("Pending experiment assignment is missing from core checkpoint")

    parsed_slips = list(adapter.get("slips", [0] * w.SLOTS))
    if len(parsed_slips) != w.SLOTS or any(not isinstance(value, int) or value < 0
                                           for value in parsed_slips):
        raise ValueError("Invalid body-slip checkpoint state")
    parsed_moves = int(adapter.get("moves", 0))
    if parsed_moves < 0:
        raise ValueError("Invalid movement counter checkpoint")

    parsed_inducer = TransitionInducer()
    samples = adapter["inducer_samples"]
    if not isinstance(samples, dict):
        raise ValueError("Invalid transition inducer checkpoint")
    parsed_inducer.samples = defaultdict(list, samples)
    parsed_skills = _unpack(body.get("transfer_skills", []))
    if not isinstance(parsed_skills, list):
        raise ValueError("Invalid transferable skill checkpoint")
    parsed_rules_rows = _unpack(body.get("transfer_rules", []))
    if not isinstance(parsed_rules_rows, list):
        raise ValueError("Invalid transferable rule checkpoint")
    from .rule_transfer import RuleLibrary
    parsed_rules = RuleLibrary.from_export(parsed_rules_rows)
    parsed_skill_map = {}
    for row in parsed_skills:
        skill = Skill(**row)
        if skill.attempts < 0 or skill.successes < 0 or skill.successes > skill.attempts:
            raise ValueError("Invalid transferable skill evidence")
        for stats in skill.evidence_stats.values():
            if (not isinstance(stats, list) or len(stats) != 2
                    or int(stats[0]) < 0 or int(stats[1]) < 0
                    or int(stats[1]) > int(stats[0])):
                raise ValueError("Invalid transferable skill domain statistics")
        parsed_skill_map[skill.name] = skill
    parsed_library = agent.transfer_skills
    if parsed_skill_map and parsed_library is None:
        parsed_library = SkillLibrary()
    parsed_rule_library = agent.transfer_rules
    if parsed_rules_rows and parsed_rule_library is None:
        parsed_rule_library = parsed_rules

    # Validate RNG states on temporary generators before changing the live object.
    probe_rng, probe_exam_rng = random.Random(), random.Random()
    probe_rng.setstate(adapter["rng_state"])
    probe_exam_rng.setstate(adapter["exam_rng_state"])

    state = dict(adapter)
    state.pop("seed", None)
    state.pop("rng_state", None)
    state.pop("exam_rng_state", None)
    agent.core = restored_core
    agent.inducer = parsed_inducer
    agent.rng.setstate(probe_rng.getstate())
    agent.exam_rng.setstate(probe_exam_rng.getstate())
    if parsed_library is not None:
        parsed_library.skills = parsed_skill_map
    if parsed_rule_library is not None and parsed_rule_library is not parsed_rules:
        parsed_rule_library.rules = parsed_rules.rules
    agent.transfer_skills = parsed_library
    agent.transfer_rules = parsed_rule_library
    agent.acts = tuple(state.pop("acts"))
    agent.memory = bool(state.pop("memory"))
    agent.noise_guard = bool(state.pop("noise_guard"))
    agent.goals = state.pop("goals")
    agent.rote = bool(state.pop("rote"))
    agent.transfer_domain = str(state.pop("transfer_domain"))
    agent.transfer_read_only = bool(state.pop("transfer_read_only", False))
    agent.changed = bool(state.pop("changed"))
    agent.visited = set(state.pop("visited"))
    agent.blocked = set(state.pop("blocked"))
    agent.blocked_at = state.pop("blocked_at", {})
    agent.seen = state.pop("seen")
    agent.flicker = defaultdict(int, state.pop("flicker", {}))
    agent.aim = state.pop("aim", None)
    agent.food = state.pop("food", {})
    agent.eaten = state.pop("eaten", None)
    agent.slips = parsed_slips
    agent.moves = parsed_moves
    agent.cell_history = defaultdict(set, state.pop("cell_history"))
    agent.noise_cells = set(state.pop("noise_cells"))
    agent.pending = state.pop("pending")
    agent.special_visited = set(state.pop("special_visited", set()))
    agent.last_action = state.pop("last_action")
    agent.before = state.pop("before")
    agent.previous_state = state.pop("previous_state")
    agent.day = int(state.pop("day"))
    agent._move_costs = defaultdict(
        lambda: deque(maxlen=30),
        {key: deque(values, maxlen=30) for key, values in state.pop("move_costs").items()})
    agent._baseline_cost = state.pop("baseline_cost")
    agent._last_action_step = int(state.pop("last_action_step"))
    agent._last_forecast = state.pop("last_forecast")
    agent._update_number = int(state.pop("update_number"))
    agent._pending_experiment = state.pop("pending_experiment", None)
    return {"loaded": True, "policy_entries": len(agent.core.learner.q),
            "memory_records": len(agent.core.episodic.records()),
            "inducer_samples": sum(map(len, agent.inducer.samples.values())),
            "transfer_skills": len(agent.transfer_skills.skills)
            if agent.transfer_skills is not None else 0,
            "transfer_rules": len(agent.transfer_rules.rules)
            if agent.transfer_rules is not None else 0,
            "metadata": body.get("metadata", {})}
