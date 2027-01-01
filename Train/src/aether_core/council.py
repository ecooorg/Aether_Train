"""Isolated specialist agents and a transparent voting coordinator."""
from dataclasses import dataclass
from .learning import QLearner
from .memory import EpisodicMemory
from .models import Observation


@dataclass(frozen=True)
class SpecialistVote:
    specialist: str
    action: object
    confidence: float
    values: dict


class Specialist:
    """A bounded specialist with private policy and episodic memory."""
    def __init__(self, name, focus, seed=0):
        if not name or not focus:
            raise ValueError("specialist name and focus are required")
        self.name = name
        self.focus = focus
        self.learner = QLearner(seed=seed)
        self.memory = EpisodicMemory()

    def observe(self, observation):
        self.memory.append(observation)

    def learn(self, state, action, reward, next_state=None, next_actions=(), done=False):
        self.learner.update(state, action, reward, next_state, next_actions, done)

    def vote(self, state, actions):
        if not actions:
            raise ValueError("actions cannot be empty")
        values = self.learner.values(state, actions)
        chosen = self.learner.choose(state, actions, explore=False)
        ranked = sorted(values.values(), reverse=True)
        margin = (ranked[0] - ranked[1]) if len(ranked) > 1 else abs(ranked[0])
        confidence = margin / (1 + abs(ranked[0]) + abs(ranked[1] if len(ranked) > 1 else 0))
        return SpecialistVote(self.name, chosen, max(0., min(1., confidence)), values)


class MultiAgentCouncil:
    """Coordinates votes without sharing specialist memories or policy tables."""
    def __init__(self, specialists):
        self.specialists = list(specialists)
        if not self.specialists:
            raise ValueError("at least one specialist is required")
        names = [s.name for s in self.specialists]
        if len(names) != len(set(names)):
            raise ValueError("specialist names must be unique")

    def observe(self, observation):
        for specialist in self.specialists:
            specialist.observe(observation)

    def learn(self, state, action, reward, next_state=None, next_actions=(), done=False):
        for specialist in self.specialists:
            specialist.learn(state, action, reward, next_state, next_actions, done)

    def deliberate(self, state, actions):
        votes = [specialist.vote(state, actions) for specialist in self.specialists]
        counts = {}
        for vote in votes:
            counts[vote.action] = counts.get(vote.action, 0) + 1
        winner = max(counts, key=lambda action: (counts[action], str(action)))
        agreement = counts[winner] / len(votes)
        return {"action": winner, "agreement": agreement, "votes": votes,
                "dissent": [v.specialist for v in votes if v.action != winner],
                "unanimous": agreement == 1.0}
