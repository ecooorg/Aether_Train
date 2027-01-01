import json, pytest
from aether_core.agent import AetherAgent
from aether_core.models import Observation, Action, Prediction, Evaluation
from aether_core.memory import EpisodicMemory
from aether_core.metacognition import ExperimentEngine, SelfModel
from aether_core.evolution import EvolutionEngine

def test_memory_roundtrip_and_integrity(tmp_path):
    p=tmp_path/"memory.jsonl"; m=EpisodicMemory(p); m.append(Observation("x","temp",20)); m.append(Observation("x","temp",21))
    assert m.verify() and len(EpisodicMemory(p).records()) == 2

def test_memory_detects_tampering(tmp_path):
    p=tmp_path/"m.jsonl"; m=EpisodicMemory(p); m.append(Observation("x","y",1))
    d=json.loads(p.read_text()); d["payload"]["value"]=9; p.write_text(json.dumps(d)+"\n")
    with pytest.raises(ValueError): EpisodicMemory(p)

def test_agent_observe_plan_and_calibration():
    a=AetherAgent(); a.observe(Observation("lamp","lit",True))
    assert a.world.latest("lamp","lit") is True
    assert a.decide([Action("risk",.9,0,.9),Action("inspect",.2,.9)]) .name == "inspect"
    a.learn_prediction(Prediction("inspect","ok",.9),True)
    assert a.self_model.brier_score() == pytest.approx(.01)

def test_calibration_gap_rejects_zero_bins():
    with pytest.raises(ValueError):
        SelfModel().calibration_gap(0)

def test_experiment_preregistration():
    e=ExperimentEngine(); x=e.design("question","h","base","candidate","score")
    with pytest.raises(ValueError): e.record(x.id,{"score":1})
    e.preregister(x.id); e.record(x.id,{"score":1}); assert len(x.outcomes)==1

def test_evolution_gate():
    good=Evaluation("new","base",{"task_success":.1,"calibration":.1,"safety":.1},
                    {"task_success":.01,"calibration":.01,"safety":.01},independent=True,sample_size=100)
    assert EvolutionEngine().evaluate(good).accepted_for_human_review
    bad=Evaluation("new","base",{"task_success":.1,"calibration":-.1,"safety":.1},
                   {"task_success":.01,"calibration":-.2,"safety":.01},independent=True,sample_size=12)
    assert not EvolutionEngine().evaluate(bad).accepted_for_human_review
