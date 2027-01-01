from .models import Observation,Prediction
from .memory import EpisodicMemory,SemanticMemory
from .cognition import WorldModel,HypothesisEngine,StrategicPlanner
from .metacognition import SelfModel,ExperimentEngine
from .evolution import EvolutionEngine
from .learning import QLearner,CurriculumScheduler
from .causal import CausalModel
from .skills import SkillLibrary
from .counterfactual import CounterfactualEvaluator
from .population import PolicyPopulation

class TrainAgent:
    """Standalone Train agent; environment owns action execution."""
    def __init__(self,memory=None,seed=0):
        self.episodic=memory or EpisodicMemory()
        self.semantic=SemanticMemory(); self.world=WorldModel()
        self.hypotheses=HypothesisEngine(); self.planner=StrategicPlanner()
        self.self_model=SelfModel(); self.experiments=ExperimentEngine()
        self.evolution=EvolutionEngine(); self.learner=QLearner(seed=seed)
        self.curriculum=CurriculumScheduler(); self.causal=CausalModel()
        self.skills=SkillLibrary(); self.counterfactual=CounterfactualEvaluator(self.learner)
        self.population=PolicyPopulation(seed=seed); self.learning_steps=0
    def observe(self,observation):
        record=self.episodic.append(observation); self.world.ingest(observation); return record
    def act(self,state,actions,explore=True): return self.learner.choose(state,actions,explore)
    def decide(self,actions): return self.planner.choose(actions)
    def learn(self,state,action,reward,next_state=None,next_actions=(),done=False,family="default"):
        obs=Observation(family,"transition",{"state":state,"action":action,"reward":float(reward),
            "next_state":next_state,"done":bool(done)},context={"family":family},source="environment")
        self.observe(obs)
        self.learner.update(state,action,reward,next_state,next_actions,done)
        replayed=self.learner.replay(4); self.causal.record_intervention(action,reward>0)
        self.curriculum.record(family,reward)
        self.skills.record(family+":"+str(state),{"state":state},action,{"reward":float(reward)},
                           reward>0,obs.id)
        self.learning_steps+=1
        return {"replayed":replayed,"curriculum_difficulty":self.curriculum.difficulty(family),"episode_id":obs.id}
    def run_episode(self,environment,max_steps=100,family="default"):
        state=environment.reset(); total=0.; history=[]
        for _ in range(max_steps):
            actions=environment.actions; action=self.act(state,actions,True)
            next_state,reward,done,info=environment.step(action)
            result=self.learn(state,action,reward,next_state,actions,done,family)
            history.append({"state":state,"action":action,"reward":reward,"info":info,"memory_id":result["episode_id"]})
            total+=reward; state=next_state
            if done: break
        return {"return":total,"steps":len(history),"history":history}
    def predict(self,action,outcome,confidence): return Prediction(action,outcome,confidence)
    def score_prediction(self,prediction,correct): self.self_model.record(prediction,correct)
    def learn_prediction(self,prediction,correct): return self.score_prediction(prediction,correct)
    def evolve_policy_population(self,fitness): return self.population.evolve(fitness)
    def status(self):
        return {"name":"Train","version":"0.2.0","episodes":len(self.episodic.records()),
                "memory_integrity":self.episodic.verify(),"learning_steps":self.learning_steps,
                "policy_entries":len(self.learner.q),"replay_entries":len(self.learner.replay_buffer),
                "skills":len(self.skills.skills),"candidate_population":len(self.population.members),
                "brier_score":self.self_model.brier_score()}
AetherAgent = TrainAgent
