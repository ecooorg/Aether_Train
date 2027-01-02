import pytest
from aether_core.agent import TrainAgent
from aether_core.learning import QLearner,CurriculumScheduler
from aether_core.causal import CausalModel
from aether_core.skills import SkillLibrary
from aether_core.lineage import LineageStore
from aether_core.memory import EpisodicMemory
from aether_core.models import Observation
from aether_core.benchmark import run_benchmark

def test_q_learning_and_replay():
    q=QLearner(seed=3); q.update("state","go",1,done=True)
    assert q.q[("state","go")]>0 and q.replay(2)==1

def test_q_learning_rejects_nonfinite_values():
    q=QLearner()
    with pytest.raises(ValueError): q.update("s","a",float("nan"),done=True)
    with pytest.raises(ValueError): QLearner(alpha=2)

def test_curriculum_prioritises_weak_family():
    c=CurriculumScheduler(); c.record("easy",1); c.record("hard",-1)
    assert c.next_family(["easy","hard"])=="hard"

def test_intervention_rates():
    c=CausalModel(); c.record_intervention("a",True); c.record_intervention("a",False)
    assert c.intervention_rate("a")==.5

def test_skill_provenance():
    s=SkillLibrary(); skill=s.record("open",{"door":"locked"},"inspect",{"door":"known"},True,"episode-1")
    assert s.retrieve({"door":"locked"})[0] is skill and skill.provenance==["episode-1"]

def test_lineage_transfers_policy_skills_and_episodes(tmp_path):
    a=TrainAgent(seed=1); a.learner.update("s","a",1,done=True)
    a.skills.record("skill",{"x":1},"a",{"y":2},True,"e1")
    a.observe(Observation("world","fact",42))
    store=LineageStore(tmp_path/"gen.json")
    store.save(1,None,a.learner,a.skills,{"score":1},a.episodic)
    b=TrainAgent(seed=2); assert store.inherit(b.learner,b.skills,b.episodic)
    assert b.learner.q[("s","a")]==a.learner.q[("s","a")]
    assert "skill" in b.skills.skills
    assert len(b.episodic.records())==1 and b.episodic.verify()

def test_prediction_calibration():
    a=TrainAgent(); p=a.predict("inspect","ok",.9); a.score_prediction(p,True)
    assert a.self_model.brier_score()==pytest.approx(.01)

def test_independent_seeded_benchmark():
    x=run_benchmark(100,6,50).to_dict(); y=run_benchmark(100,6,50).to_dict()
    assert x==y and x["train_accuracy"]>x["random_accuracy"]
    assert x["trials"]==1200 and x["delayed_chain_trials"]==300
    assert "gain_vs_no_replay" in x and "delayed_chain_gain" in x

def test_run_episode_uses_next_states_available_actions_and_counts_episodes():
    class DelayedChain:
        def reset(self):
            self.state = 0
            self.actions = ["advance"]
            return self.state
        def step(self, action):
            if self.state == 0:
                assert action == "advance"
                self.state = 1
                self.actions = ["finish"]
                return 1, 0.0, False, {}
            assert action == "finish"
            self.state = 2
            self.actions = []
            return 2, 1.0, True, {}
    agent = TrainAgent(seed=5)
    for _ in range(8):
        result = agent.run_episode(DelayedChain(), max_steps=4, family="delayed")
        assert result["steps"] == 2 and result["return"] == 1.0
    assert agent.learner.q[("0", "advance")] > 0
    assert agent.status()["episodes"] == 8
    assert agent.status()["memory_records"] == 16


def test_ucb_prefers_underexplored_action_then_uses_policy():
    q=QLearner(seed=2)
    q.q[("s","known")]=.2
    assert q.choose_ucb("s",["known","unknown"],{"known":100,"unknown":0},.7)=="unknown"
    q.q[("s","known")]=2
    assert q.choose_ucb("s",["known","unknown"],{"known":100,"unknown":0},.7)=="known"


def test_full_agent_checkpoint_round_trip(tmp_path):
    source=TrainAgent(seed=11)
    source.learn(("room",1),"inspect",1.0,done=True,family="island")
    source.save_checkpoint(tmp_path/"agent.json",{"world":"near"})
    restored=TrainAgent(seed=99)
    result=restored.load_checkpoint(tmp_path/"agent.json")
    assert result["loaded"] and result["metadata"]=={"world":"near"}
    assert restored.learner.export_policy()==source.learner.export_policy()
    assert len(restored.learner.replay_buffer)==len(source.learner.replay_buffer)
    assert restored.episodic.verify() and len(restored.episodic.records())==1
    assert restored.skills.export()==source.skills.export()
    assert restored.outcomes.counts==source.outcomes.counts
    assert restored.causal.groups==source.causal.groups


def test_checkpoint_detects_tampering_before_mutating_agent(tmp_path):
    import json
    source=TrainAgent(seed=1)
    source.learn("s","a",1,done=True)
    path=tmp_path/"agent.json"
    source.save_checkpoint(path)
    data=json.loads(path.read_text())
    data["record"]["learner"]["policy"]["s\\ta"]=999
    path.write_text(json.dumps(data))
    target=TrainAgent(seed=2)
    with pytest.raises(ValueError): target.load_checkpoint(path)
    assert not target.learner.q

def test_skill_transfer_requires_explicit_global_scope_evidence_and_legal_action():
    source = SkillLibrary()
    for index in range(6):
        source.record("portable", {"resource": "raw"}, "combine",
                      {"resource": "refined"}, index < 5, f"proof-{index}",
                      evidence_domain="island-a" if index < 3 else "island-b")
    assert source.promote("portable", min_attempts=5, min_success=.8)["promoted"]
    for index in range(8):
        source.record("island-only", {"tile": "bog"}, "dig",
                      {"tile": "pit"}, True, f"local-{index}")
    target = SkillLibrary()
    result = target.import_transferable(source, domain="new-island",
                                        legal_actions={"combine", "rest"},
                                        min_attempts=5, min_success=.8)
    assert result == {"imported": ["portable"], "skipped_conflicts": []}
    assert target.skills["portable"].success_rate == pytest.approx(5 / 6)
    assert "island-only" not in target.skills


def test_skill_transfer_refuses_incompatible_collision():
    source, target = SkillLibrary(), SkillLibrary()
    for index in range(5):
        source.record("portable", {"resource": "raw"}, "combine",
                      {"resource": "refined"}, True, f"proof-{index}",
                      evidence_domain="island-a" if index < 3 else "island-b")
    assert source.promote("portable", min_attempts=5)["promoted"]
    target.record("portable", {"resource": "ore"}, "smelt",
                  {"resource": "metal"}, True, "target-proof")
    result = target.import_transferable(source, legal_actions={"combine"})
    assert result["skipped_conflicts"] == ["portable"]
    assert target.skills["portable"].action == "smelt"


def test_checkpoint_preserves_skill_transfer_metadata(tmp_path):
    source = TrainAgent(seed=7)
    for index in range(5):
        source.skills.record("portable", {"resource": "raw"}, "combine",
                             {"resource": "refined"}, True, f"proof-{index}",
                             evidence_domain="island-a" if index < 3 else "island-b")
    assert source.skills.promote("portable", min_attempts=5)["promoted"]
    path = tmp_path / "transfer.json"
    source.save_checkpoint(path)
    restored = TrainAgent(seed=8)
    restored.load_checkpoint(path)
    skill = restored.skills.skills["portable"]
    assert skill.scope == "global" and skill.domain is None



def test_checkpoint_restores_reasoning_beliefs_and_rng(tmp_path):
    source = TrainAgent(seed=41)
    observation = Observation("weather", "phase", {"wind": "north"})
    source.observe(observation)
    source.learn(("state", 1), "probe", 0.5, done=True, family="world-a")
    prediction = source.predict("probe", "success", 0.8)
    source.score_prediction(prediction, True)
    experiment = source.experiments.design(
        "Does probing help?", next(iter(source.hypotheses._items)),
        "wait", "probe", "positive reward")
    source.experiments.preregister(experiment.id)
    source.experiments.record_trial(experiment.id, {"weather": "clear"},
                                    {"positive reward": 1.0})

    path = tmp_path / "reasoning.json"
    source.save_checkpoint(path, {"purpose": "resume"})
    expected_next_random = source.learner.rng.random()
    expected_experiment_random = source.experiments.rng.random()

    restored = TrainAgent(seed=999)
    result = restored.load_checkpoint(path)
    assert result["loaded"]
    assert restored.world.latest("weather", "phase") == {"wind": "north"}
    assert restored.beliefs.most_likely("weather:phase") is not None
    assert len(restored.hypotheses._items) == len(source.hypotheses._items)
    assert restored.semantic.source_report() == source.semantic.source_report()
    assert restored.self_model.brier_score() == source.self_model.brier_score()
    assert len(restored.experiments.items) == 1
    restored_experiment = restored.experiments.items[experiment.id]
    assert len(restored_experiment.assignments) == 1
    assert restored.learner.rng.random() == expected_next_random
    assert restored.experiments.rng.random() == expected_experiment_random


def test_preregistered_experiment_balances_randomized_arms_within_context():
    from aether_core.metacognition import ExperimentEngine

    engine = ExperimentEngine(seed=12)
    experiment = engine.design("probe vs wait", "h1", "wait", "probe", "gain")
    with pytest.raises(ValueError):
        engine.assign(experiment.id, {"weather": "clear"})
    engine.preregister(experiment.id)
    arms = [engine.record_trial(experiment.id, {"weather": "clear"},
                                {"gain": float(index % 2)})
            for index in range(10)]
    assert arms.count("wait") == arms.count("probe") == 5
    summary = engine.summary(experiment.id)
    assert summary["ready"] and summary["control_n"] == summary["treatment_n"] == 5
    assert len(summary["approx_95_interval"]) == 2
    with pytest.raises(ValueError):
        engine.preregister(experiment.id)

def test_skill_promotion_is_evidence_gated_and_explicit():
    library = SkillLibrary()
    for index in range(9):
        library.record("candidate", {"x": 1}, "act", {"y": 2},
                       True, f"trial-{index}",
                       evidence_domain="island-a" if index < 5 else "island-b")
    assert not library.promote("candidate", min_attempts=10)["promoted"]
    assert library.skills["candidate"].scope == "local"
    library.record("candidate", {"x": 1}, "act", {"y": 2}, True, "trial-9",
                   evidence_domain="island-b")
    assert library.promote("candidate", min_attempts=10)["promoted"]
    assert library.skills["candidate"].scope == "global"


def test_promoted_skill_keeps_global_scope_when_more_evidence_arrives():
    library = SkillLibrary()
    for index in range(5):
        library.record("portable", {"x": 1}, "act", {"y": 2}, True, f"e-{index}",
                       evidence_domain="island-a" if index < 3 else "island-b")
    assert library.promote("portable", min_attempts=5)["promoted"]
    library.record("portable", {"x": 1}, "act", {"y": 2}, True, "e-5")
    assert library.skills["portable"].scope == "global"
    assert library.skills["portable"].attempts == 6


def test_checkpoint_migrates_legacy_schema_one(tmp_path):
    import json
    from hashlib import sha256
    from aether_core.models import canonical

    source = TrainAgent(seed=5)
    source.learn("legacy-state", "legacy-action", 1.0, done=True)
    path = tmp_path / "legacy.json"
    source.save_checkpoint(path)
    envelope = json.loads(path.read_text())
    body = envelope["record"]
    body["schema_version"] = 1
    for key in ("world", "beliefs", "hypotheses", "semantic", "self_model",
                "experiment_rng_state"):
        body.pop(key, None)
    for row in body.get("experiments", []):
        row.pop("assignments", None)
    for row in body.get("skills", []):
        row.pop("scope", None)
        row.pop("domain", None)
        row.pop("evidence_domains", None)
    envelope["digest"] = sha256(canonical(body).encode()).hexdigest()
    path.write_text(json.dumps(envelope))

    restored = TrainAgent(seed=99)
    result = restored.load_checkpoint(path)
    assert result["loaded"]
    assert restored.learner.export_policy() == source.learner.export_policy()
    assert restored.skills.export()[0]["scope"] == "local"
    assert restored.beliefs.prior == 1.0


def test_skill_evidence_id_is_idempotent():
    library = SkillLibrary()
    first = library.record("skill", {"x": 1}, "act", {"y": 2},
                           True, "same-evidence", evidence_domain="seed-1")
    retry = library.record("skill", {"x": 1}, "act", {"y": 2},
                           False, "same-evidence", evidence_domain="seed-2")
    assert retry is first
    assert first.attempts == 1 and first.successes == 1
    assert first.evidence_domains == ["seed-1"]
