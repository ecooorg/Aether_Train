import json
import pytest
from aether_core.candidates import CandidateRegistry
from aether_core.evaluation import paired_evaluation
from aether_core.evolution import EvolutionEngine
from aether_core.population import PolicyGenome
from aether_core.causal import CausalModel
from aether_core.lineage import LineageStore
from aether_core.agent import TrainAgent
from aether_core.memory import EpisodicMemory
from aether_core.models import Observation


def test_paired_evaluation_is_deterministic_and_detects_regression():
    metrics = {"task_success": [(1, 0), (1, 0), (0, 0)],
               "calibration": [(0.9, 0.8), (0.8, 0.8), (0.9, 0.7)],
               "safety": [(1, 0.9), (1, 0.9), (1, 0.9)]}
    a = paired_evaluation("candidate", "base", metrics, independent=True, seed=7)
    b = paired_evaluation("candidate", "base", metrics, independent=True, seed=7)
    assert a == b and a.sample_size == 3
    assert not EvolutionEngine().evaluate(a).accepted_for_human_review  # small-sample guardrail


def test_paired_evaluation_rejects_unpaired_and_nonfinite():
    with pytest.raises(ValueError):
        paired_evaluation("c", "b", {"x": [(1, 0)], "y": [(1, 0), (1, 0)]}, independent=True)
    with pytest.raises(ValueError):
        paired_evaluation("c", "b", {"x": [(float("nan"), 0)]}, independent=True)


def test_candidate_registry_chain_and_parent_validation(tmp_path):
    path = tmp_path / "candidates.jsonl"
    registry = CandidateRegistry(path)
    registry.register("root", None, 0, PolicyGenome(), {"accepted": False})
    registry.register("child", "root", 1, PolicyGenome(alpha=.3), {"accepted": True})
    assert registry.verify() and len(CandidateRegistry(path).records()) == 2
    with pytest.raises(ValueError):
        registry.register("orphan", "missing", 1, PolicyGenome(), {})
    rows = path.read_text().splitlines()
    item = json.loads(rows[0]); item["genome"]["alpha"] = .7
    path.write_text(json.dumps(item) + "\n" + rows[1] + "\n")
    with pytest.raises(ValueError):
        CandidateRegistry(path)


def test_causal_report_has_grouped_uncertainty():
    model = CausalModel()
    model.record_intervention("inspect", True, group="locked")
    model.record_intervention("inspect", False, group="locked")
    report = model.grouped_report()["locked:inspect"]
    assert report["rate"] == .5 and len(report["wilson_95"]) == 2


def test_lineage_snapshot_is_checksummed_and_atomic(tmp_path):
    path = tmp_path / "generation.json"
    source = TrainAgent(seed=1)
    source.learner.update("s", "a", 1, done=True)
    source.skills.record("skill", {"x": 1}, "a", {"y": 2}, True, "e1")
    source.observe(Observation("room", "light", True))
    store = LineageStore(path)
    store.save(1, None, source.learner, source.skills, {"score": 1}, source.episodic)
    target = TrainAgent(seed=2)
    assert store.inherit(target.learner, target.skills, target.episodic)
    assert target.learner.q[("s", "a")] == source.learner.q[("s", "a")]
    payload = json.loads(path.read_text()); payload["record"]["generation"] = 9
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        store.inherit(TrainAgent().learner, TrainAgent().skills)


def test_memory_rejects_blank_lines_and_persists_before_append(tmp_path):
    path = tmp_path / "memory.jsonl"
    memory = EpisodicMemory(path)
    memory.append(Observation("x", "y", 1))
    with path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError):
        EpisodicMemory(path)
