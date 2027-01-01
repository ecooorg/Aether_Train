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
