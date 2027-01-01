from .models import Observation, Prediction
from .memory import EpisodicMemory, SemanticMemory
from .cognition import WorldModel, HypothesisEngine, StrategicPlanner
from .metacognition import SelfModel, ExperimentEngine
from .evolution import EvolutionEngine

class AetherAgent:
    def __init__(self, memory=None):
        self.episodic = memory or EpisodicMemory()
        self.semantic = SemanticMemory(); self.world = WorldModel()
        self.hypotheses = HypothesisEngine(); self.planner = StrategicPlanner()
        self.self_model = SelfModel(); self.experiments = ExperimentEngine()
        self.evolution = EvolutionEngine()
    def observe(self, observation):
        record = self.episodic.append(observation); self.world.ingest(observation); return record
    def decide(self, actions): return self.planner.choose(actions)
    def predict(self, action, outcome, confidence): return Prediction(action.name, outcome, confidence)
    def learn_prediction(self, prediction, correct): self.self_model.record(prediction, correct)
    def status(self):
        return {"version":"0.1.0", "episodes":len(self.episodic.records()),
                "memory_integrity":self.episodic.verify(), "hypotheses":len(self.hypotheses.rank()),
                "prediction_count":self.self_model.count, "brier_score":self.self_model.brier_score()}
