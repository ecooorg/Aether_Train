from math import isfinite
from .models import canonical, Observation,Prediction
from .memory import EpisodicMemory,SemanticMemory
from .cognition import WorldModel,HypothesisEngine,StrategicPlanner
from .metacognition import SelfModel,ExperimentEngine
from .evolution import EvolutionEngine
from .learning import QLearner,CurriculumScheduler
from .causal import CausalModel
from .skills import SkillLibrary
from .counterfactual import CounterfactualEvaluator
from .population import PolicyPopulation
from .uncertainty import BeliefState,OutcomeTracker,DistributionShiftDetector
from .checkpoint import save_agent_checkpoint, load_agent_checkpoint


def _same_state(left, right):
    try:
        return canonical(left) == canonical(right)
    except (TypeError, ValueError):
        return repr(left) == repr(right)


class TrainAgent:
    """Standalone Train agent; environment owns action execution."""
    def __init__(self,memory=None,seed=0):
        self.episodic=memory or EpisodicMemory()
        self.semantic=SemanticMemory(); self.world=WorldModel()
        self.beliefs=BeliefState(); self.outcomes=OutcomeTracker(); self.shift_detectors={}
        self.hypotheses=HypothesisEngine(); self.planner=StrategicPlanner()
        self.self_model=SelfModel(); self.experiments=ExperimentEngine(seed=seed)
        self.evolution=EvolutionEngine(); self.learner=QLearner(seed=seed)
        self.curriculum=CurriculumScheduler(); self.causal=CausalModel()
        self.skills=SkillLibrary(); self.counterfactual=CounterfactualEvaluator(self.learner)
        self.population=PolicyPopulation(seed=seed); self.learning_steps=0
        self.episodes_run=0
        self.active_plan=[]; self.plan_states=[]; self.plan_index=0

    def observe(self,observation):
        if not isinstance(observation, Observation):
            raise TypeError("observe expects an Observation")
        record=self.episodic.append(observation)
        self.world.ingest(observation)
        key=observation.subject+":"+observation.predicate
        self.beliefs.observe(key, observation.value)
        if key in self.shift_detectors:
            self.shift_detectors[key].observe(observation.value)
        return record

    def fit_shift_reference(self,key,values,window_size=100,threshold=.15,min_samples=20):
        detector=DistributionShiftDetector(window_size,threshold,min_samples)
        detector.fit(values)
        self.shift_detectors[str(key)]=detector
        return detector.report()

    def shift_report(self):
        return {key:detector.report() for key,detector in self.shift_detectors.items()}

    def recommend_intervention(self,actions,family="default"):
        return self.causal.recommend_intervention(actions,group=family)

    def act(self,state,actions,explore=True): return self.learner.choose(state,actions,explore)

    def act_exploratory(self,state,actions,exploration_weight=.7):
        counts={action:self.outcomes.counts[(str(state),str(action))][0] for action in actions}
        return self.learner.choose_ucb(state,actions,counts,exploration_weight)

    def save_checkpoint(self,path,metadata=None):
        return save_agent_checkpoint(self,path,metadata or {})

    def load_checkpoint(self,path):
        return load_agent_checkpoint(self,path)

    def act_with_abstention(self,state,actions,min_lower_bound=.0):
        """Return an evidenced action, or None when evidence is insufficient."""
        return self.outcomes.choose(state,actions,min_lower_bound)

    def act_hierarchical(self,state,actions,family="default",min_attempts=3,min_success=.7):
        """Prefer a sufficiently reliable learned skill, otherwise use the Q policy."""
        legal=set(actions)
        skills=self.skills.retrieve({"state":state})
        for skill in skills:
            if skill.name.startswith(str(family)+":") and skill.attempts>=min_attempts and skill.success_rate>=min_success and skill.action in legal:
                return skill.action
        return self.act(state,actions,explore=False)

    def decide(self,actions): return self.planner.choose(actions)

    def plan(self, initial_state, actions_fn, transition_fn, goal_fn, **kwargs):
        result = self.planner.search(initial_state, actions_fn, transition_fn, goal_fn, **kwargs)
        if result["goal_reached"] and result["actions"]:
            self.active_plan = list(result["actions"])
            self.plan_states = list(result["states"])
            self.plan_index = 0
        else:
            self.clear_plan()
        return result

    def clear_plan(self):
        self.active_plan, self.plan_states, self.plan_index = [], [], 0

    def next_planned_action(self, state, legal_actions):
        if not self.active_plan:
            return None
        if (self.plan_index >= len(self.active_plan)
                or not _same_state(state, self.plan_states[self.plan_index])):
            self.clear_plan()
            return None
        action = self.active_plan[self.plan_index]
        if not any(_same_state(action, legal) for legal in legal_actions):
            self.clear_plan()
            return None
        return action

    def advance_plan(self, next_state):
        if not self.active_plan:
            return False
        if not _same_state(next_state, self.plan_states[self.plan_index + 1]):
            self.clear_plan()
            return False
        self.plan_index += 1
        if self.plan_index >= len(self.active_plan):
            self.clear_plan()
        return True

    def choose_experimental_action(self, experiment_id, context, legal_actions,
                                   safe_actions, max_risk=0.05):
        """Return a randomized action only when both arms are explicitly safe and legal."""
        assignment = self.experiments.assign_safe(
            experiment_id, context, legal_actions, safe_actions, max_risk)
        if assignment is None:
            return None
        experiment = self.experiments.items[experiment_id]
        action = experiment.control if assignment["arm"] == experiment.control else experiment.treatment
        return {"action": action, "assignment": assignment}

    def record_experimental_outcome(self, experiment_id, assignment, outcome):
        return self.experiments.record_assignment_outcome(experiment_id, assignment, outcome)

    def learn(self,state,action,reward,next_state=None,next_actions=(),done=False,family="default",evidence_domain=None):
        reward=float(reward)
        if not isfinite(reward):
            raise ValueError("reward must be finite")
        obs=Observation(family,"transition",{"state":state,"action":action,"reward":reward,
            "next_state":next_state,"done":bool(done)},context={"family":family},source="environment")
        self.observe(obs)
        self.learner.update(state,action,reward,next_state,next_actions,done)
        replayed=self.learner.replay(4)
        success=reward>0
        self.outcomes.record(state,action,success)
        self.causal.record_intervention(action,success,group=family)
        self.curriculum.record(family,reward)
        self.skills.record(family+":"+str(state)+":"+repr(action)+":"+repr(reward),{"state":state},action,{"reward":reward},
                           success,obs.id,evidence_domain=evidence_domain)
        hypothesis=self.hypotheses.propose(
            f"action {action!r} receives positive reward in task family {family!r}")
        self.hypotheses.assess(hypothesis.id,obs,success)
        self.semantic.add(hypothesis,source=obs.source,supports=success,evidence_id=obs.id)
        self.learning_steps+=1
        return {"replayed":replayed,"curriculum_difficulty":self.curriculum.difficulty(family),
                "episode_id":obs.id,"hypothesis_id":hypothesis.id}

    def run_episode(self,environment,max_steps=100,family="default",explore=True,hierarchical=False):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        state=environment.reset(); total=0.; history=[]
        for _ in range(max_steps):
            actions=environment.actions
            planned_action = self.next_planned_action(state, actions)
            if planned_action is not None:
                action = planned_action
            else:
                action=self.act_hierarchical(state,actions,family) if hierarchical else self.act(state,actions,explore)
            next_state,reward,done,info=environment.step(action)
            if planned_action is not None:
                self.advance_plan(next_state)
            next_actions=getattr(environment,"actions",actions)
            result=self.learn(state,action,reward,next_state,next_actions,done,family)
            history.append({"state":state,"action":action,"reward":reward,"info":info,
                            "memory_id":result["episode_id"]})
            total+=reward; state=next_state
            if done: break
        self.episodes_run+=1
        return {"return":total,"steps":len(history),"history":history}

    def predict(self,action,outcome,confidence): return Prediction(action,outcome,confidence)
    def score_prediction(self,prediction,correct): return self.self_model.record(prediction,correct)
    def learn_prediction(self,prediction,correct): return self.score_prediction(prediction,correct)
    def evolve_policy_population(self,fitness): return self.population.evolve(fitness)

    def status(self):
        return {"name":"Train","version":"0.3.7","episodes":self.episodes_run,
                "memory_records":len(self.episodic.records()),"memory_integrity":self.episodic.verify(),
                "learning_steps":self.learning_steps,"policy_entries":len(self.learner.q),
                "replay_entries":len(self.learner.replay_buffer),"skills":len(self.skills.skills),
                "hypotheses":len(self.hypotheses._items),"candidate_population":len(self.population.members),
                "intervention_groups":len(self.causal.groups),"experiments":len(self.experiments.items),
                "source_reliability":self.semantic.source_report(),"belief_keys":len(self.beliefs._counts),
                "shift_monitors":len(self.shift_detectors),"outcome_estimates":len(self.outcomes.counts),
                "brier_score":self.self_model.brier_score()}
AetherAgent = TrainAgent
