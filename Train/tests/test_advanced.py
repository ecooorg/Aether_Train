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
from aether_core.models import Observation, Hypothesis


def test_paired_evaluation_is_deterministic_and_detects_regression():
    metrics = {"task_success": [(1, 0), (1, 0), (0, 0)],
               "calibration": [(0.9, 0.8), (0.8, 0.8), (0.9, 0.7)],
               "safety": [(1, 0.9), (1, 0.9), (1, 0.9)]}
    a = paired_evaluation("candidate", "base", metrics, independent=True, seed=7)
    b = paired_evaluation("candidate", "base", metrics, independent=True, seed=7)
    assert a == b and a.sample_size == 3
    assert not EvolutionEngine().evaluate(a).accepted_for_human_review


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
    with pytest.raises(ValueError):
        registry.register("bad", "root", 1, PolicyGenome(alpha=2.0), {})
    rows = path.read_text().splitlines()
    item = json.loads(rows[0]); item["genome"]["alpha"] = .7
    path.write_text(json.dumps(item) + "\n" + rows[1] + "\n")
    with pytest.raises(ValueError):
        CandidateRegistry(path)


def test_causal_report_has_grouped_uncertainty_and_suggests_underexplored_action():
    model = CausalModel()
    model.record_intervention("inspect", True, group="locked")
    model.record_intervention("inspect", False, group="locked")
    report = model.grouped_report()["locked:inspect"]
    assert report["rate"] == .5 and len(report["wilson_95"]) == 2
    assert model.recommend_intervention(["inspect", "wait"], group="locked") == "wait"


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


def test_multi_parent_lineage_merge_averages_policy_and_deduplicates_episodes(tmp_path):
    left, right = TrainAgent(seed=1), TrainAgent(seed=2)
    left.learner.q[("shared", "go")] = 1.0
    right.learner.q[("shared", "go")] = 3.0
    left.skills.record("common", {"x": 1}, "go", {"y": 2}, True, "left-evidence")
    right.skills.record("common", {"x": 1}, "go", {"y": 2}, True, "right-evidence")
    left.skills.record("collision", {"x": 9}, "parent", {"y": 9}, True, "left-collision")
    right.skills.record("collision", {"x": 9}, "parent", {"y": 9}, True, "right-collision")
    shared = Observation("world", "fact", 7)
    left.observe(shared); right.observe(shared)
    p1, p2, merged = tmp_path/"p1.json", tmp_path/"p2.json", tmp_path/"merged.json"
    LineageStore(p1).save(2, None, left.learner, left.skills, {}, left.episodic)
    LineageStore(p2).save(3, None, right.learner, right.skills, {}, right.episodic)
    child = TrainAgent()
    child.learner.q[("local", "stay")] = 7.0
    child.skills.record("local-only", {"x": 3}, "stay", {"y": 4}, True, "child-only")
    child.skills.record("collision", {"x": 9}, "local", {"y": 8}, True, "child-collision")
    result = LineageStore(merged).merge([p1, p2], child.learner,
                                         child.skills, metrics={"merged": True})
    assert child.learner.q[("local", "stay")] == 7.0
    assert result["generation"] == 4
    restored = TrainAgent()
    assert LineageStore(merged).inherit(restored.learner, restored.skills, restored.episodic)
    assert restored.learner.q[("shared", "go")] == 2.0
    assert restored.learner.q[("local", "stay")] == 7.0
    assert restored.skills.skills["common"].attempts == 2
    assert restored.skills.skills["collision"].action == "local"
    assert "local-only" in restored.skills.skills
    assert len(restored.episodic.records()) == 1


def test_hypothesis_evidence_is_idempotent():
    hypothesis = Hypothesis("test")
    hypothesis.update(True, "episode-1")
    hypothesis.update(False, "episode-1")
    assert hypothesis.support == 1 and hypothesis.contradiction == 0
    assert hypothesis.provenance == ["episode-1"]


def test_lineage_merge_keeps_only_consistently_global_skill_scope(tmp_path):
    left, right = TrainAgent(seed=1), TrainAgent(seed=2)
    for agent, evidence in ((left, "left"), (right, "right")):
        for source_domain in ("source-a", "source-b"):
            for attempt in range(3):
                agent.skills.record("shared-global", {"x": 1}, "act", {"y": 2},
                                    True, f"{evidence}-{source_domain}-{attempt}",
                                    evidence_domain=source_domain)
                agent.skills.record("mixed-scope", {"a": 1}, "move", {"b": 2},
                                    True, f"{evidence}-mixed-{source_domain}-{attempt}",
                                    evidence_domain=source_domain)
        assert agent.skills.promote("shared-global", min_attempts=6,
                                    min_success=1.0)["promoted"]
        if evidence == "left":
            assert agent.skills.promote("mixed-scope", min_attempts=6,
                                        min_success=1.0)["promoted"]
    p1, p2 = tmp_path / "left.json", tmp_path / "right.json"
    LineageStore(p1).save(1, None, left.learner, left.skills, {})
    LineageStore(p2).save(1, None, right.learner, right.skills, {})
    merged_agent = TrainAgent(seed=3)
    LineageStore(tmp_path / "merged.json").merge(
        [p1, p2], merged_agent.learner, merged_agent.skills)
    assert merged_agent.skills.skills["shared-global"].scope == "global"
    assert merged_agent.skills.skills["shared-global"].evidence_stats == {
        "source-a": [6, 6], "source-b": [6, 6]}
    assert merged_agent.skills.skills["mixed-scope"].scope == "local"
    assert merged_agent.skills.skills["mixed-scope"].domain is None


def test_skill_promotion_requires_repeated_success_within_each_world_and_checkpoint_keeps_it(tmp_path):
    agent = TrainAgent(seed=71)
    for domain, attempts in (("near", 8), ("far", 2)):
        for index in range(attempts):
            agent.skills.record("cross-world", {"context": "same"}, "act",
                                {"utility": "positive"}, True,
                                f"{domain}-{index}", evidence_domain=domain)
    rejected = agent.skills.promote("cross-world", min_attempts=10,
                                    min_success=.9, min_domains=2,
                                    min_domain_attempts=3)
    assert not rejected["promoted"]
    for index in range(1, 3):
        agent.skills.record("cross-world", {"context": "same"}, "act",
                            {"utility": "positive"}, True,
                            f"far-extra-{index}", evidence_domain="far")
    accepted = agent.skills.promote("cross-world", min_attempts=10,
                                    min_success=.9, min_domains=2,
                                    min_domain_attempts=3)
    assert accepted["promoted"]

    path = tmp_path / "skills-checkpoint.json"
    agent.save_checkpoint(path)
    restored = TrainAgent(seed=72)
    restored.load_checkpoint(path)
    skill = restored.skills.skills["cross-world"]
    assert skill.scope == "global"
    assert skill.evidence_stats == {"near": [8, 8], "far": [4, 4]}
    assert restored.skills.transferable(min_domain_attempts=3)


def test_lineage_merge_demotes_skill_when_parent_evidence_overlaps(tmp_path):
    left, right = TrainAgent(seed=81), TrainAgent(seed=82)
    for agent in (left, right):
        for domain in ("near", "far"):
            for index in range(3):
                agent.skills.record("overlap", {"x": 1}, "act", {"y": 2},
                                    True, f"shared-{domain}-{index}",
                                    evidence_domain=domain)
        assert agent.skills.promote("overlap", min_attempts=6,
                                    min_success=1.0)["promoted"]
    p1, p2 = tmp_path / "overlap-left.json", tmp_path / "overlap-right.json"
    LineageStore(p1).save(1, None, left.learner, left.skills, {})
    LineageStore(p2).save(1, None, right.learner, right.skills, {})
    merged = TrainAgent(seed=83)
    LineageStore(tmp_path / "overlap-merged.json").merge(
        [p1, p2], merged.learner, merged.skills)
    skill = merged.skills.skills["overlap"]
    assert skill.scope == "local"
    assert skill.attempts == 6


def test_safe_experiments_require_both_arms_to_be_legal_and_low_risk():
    agent = TrainAgent(seed=91)
    hypothesis = agent.hypotheses.propose("wet changes the surface of this item")
    experiment = agent.experiments.design(
        "Compare wet with heat under matched item context",
        hypothesis.id, "heat", "wet", "success")
    agent.experiments.preregister(experiment.id)

    rejected = agent.choose_experimental_action(
        experiment.id, {"item": "same"}, ["heat", "wet"],
        {"heat": 0.01, "wet": 0.25}, max_risk=0.05)
    assert rejected is None
    assert not agent.experiments.items[experiment.id].assignments
    assert agent.choose_experimental_action(
        experiment.id, {"item": "same"}, ["heat", "wet"],
        {"heat": 0.01, "wet": 0.02}, max_risk=float("nan")) is None
    assert agent.choose_experimental_action(
        experiment.id, {"item": "same"}, ["heat", "wet"],
        {"heat": 0.01, "wet": 0.02}, max_risk=True) is None
    assert not agent.experiments.items[experiment.id].assignments

    assignments = []
    for index in range(6):
        probe = agent.choose_experimental_action(
            experiment.id, {"item": "same"}, ["heat", "wet"],
            {"heat": 0.01, "wet": 0.02}, max_risk=0.05)
        assert probe is not None
        assignments.append(probe["assignment"])
        agent.record_experimental_outcome(
            experiment.id, probe["assignment"],
            {"success": probe["action"] == "wet", "reward": 1.0 if probe["action"] == "wet" else 0.0})
    assert sum(row["arm"] == "heat" for row in assignments) == 3
    assert sum(row["arm"] == "wet" for row in assignments) == 3
    report = agent.experiments.summary(experiment.id)
    assert report["ready"]
    assert report["difference"] == 1.0
    assert report["stratified_difference"] == 1.0
    assert report["context_strata"][0]["control_n"] == 3
    assert report["context_strata"][0]["treatment_n"] == 3


def test_risk_bounded_beam_planner_finds_and_resumes_multi_step_safe_route(tmp_path):
    agent = TrainAgent(seed=101)
    graph = {
        ("start", "risky"): {"next_state": "goal", "reward": 5.0, "risk": 0.8},
        ("start", "safe"): {"next_state": "middle", "reward": 0.2, "risk": 0.05, "cost": 0.1},
        ("middle", "finish"): {"next_state": "goal", "reward": 2.0, "risk": 0.05, "cost": 0.1},
    }
    actions = {"start": ("risky", "safe"), "middle": ("finish",), "goal": ()}
    plan = agent.plan(
        "start", lambda state: actions[state],
        lambda state, action: graph.get((state, action)),
        lambda state: state == "goal",
        horizon=4, beam_width=8, max_risk=0.2)
    assert plan["goal_reached"]
    assert plan["actions"] == ["safe", "finish"]
    assert plan["risk"] <= 0.2
    assert plan["depth"] == 2
    from aether_core.uncertainty import DistributionShiftDetector

    detector = DistributionShiftDetector(window_size=5, min_samples=2)
    detector.fit(["warm", "warm", "cold"])
    detector.observe("cold")
    agent.shift_detectors["temperature"] = detector
    checkpoint = tmp_path / "active-plan.json"
    agent.save_checkpoint(checkpoint)
    restored = TrainAgent(seed=101)
    restored.load_checkpoint(checkpoint)
    assert restored.population.members == agent.population.members
    assert restored.population.rng.getstate() == agent.population.rng.getstate()
    assert list(restored.shift_detectors["temperature"].window) == ["cold"]
    assert restored.shift_detectors["temperature"].reference == detector.reference
    assert restored.next_planned_action("start", actions["start"]) == "safe"
    assert restored.advance_plan("middle")
    assert restored.next_planned_action("middle", actions["middle"]) == "finish"
    assert restored.advance_plan("goal")
    assert restored.active_plan == []

    class ToyWorld:
        def __init__(self):
            self.state = "start"

        def reset(self):
            self.state = "start"
            return self.state

        @property
        def actions(self):
            return actions[self.state]

        def step(self, action):
            self.state = graph[(self.state, action)]["next_state"]
            return self.state, 1.0, self.state == "goal", {}

    executing = TrainAgent(seed=101)
    executing.load_checkpoint(checkpoint)
    world = ToyWorld()
    executing.run_episode(world, max_steps=2)
    assert world.state == "goal"
    assert executing.active_plan == []


def test_lineage_inheritance_preserves_conflicting_local_skills_and_merges_independent_evidence(tmp_path):
    source = TrainAgent(seed=201)
    source.learner.q[("shared-policy", "act")] = 1.0
    source.skills.record("conflict", {"item": "x"}, "parent-action",
                         {"effect": "parent"}, True, "parent-conflict")
    source.skills.record("shared", {"item": "y"}, "combine",
                         {"effect": "joined"}, True, "parent-shared", domain="Island")
    path = tmp_path / "lineage-guard.json"
    LineageStore(path).save(1, None, source.learner, source.skills, {})

    target = TrainAgent(seed=202)
    target.learner.q[("shared-policy", "act")] = 9.0
    target.learner.q[("local-policy", "act")] = 7.0
    target.skills.record("conflict", {"item": "x"}, "local-action",
                         {"effect": "local"}, True, "local-conflict")
    target.skills.record("shared", {"item": "y"}, "combine",
                         {"effect": "joined"}, True, "local-shared", domain="Island")
    assert LineageStore(path).inherit(target.learner, target.skills)
    assert target.learner.q[("shared-policy", "act")] == 9.0
    assert target.learner.q[("local-policy", "act")] == 7.0
    assert target.skills.skills["conflict"].action == "local-action"
    assert target.skills.skills["shared"].attempts == 2
    assert target.skills.skills["shared"].domain == "Island"
    assert set(target.skills.skills["shared"].provenance) == {
        "local-shared", "parent-shared"}
    assert LineageStore(path).inherit(target.learner, target.skills)
    assert target.skills.skills["shared"].attempts == 2
