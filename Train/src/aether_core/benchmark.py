"""Seeded multi-family rule-learning benchmark with paired baselines."""
import random
from dataclasses import dataclass
from collections import Counter
from .agent import TrainAgent
from .evaluation import paired_evaluation

@dataclass
class BenchmarkResult:
    train_accuracy: float
    random_accuracy: float
    majority_accuracy: float
    train_hits: int
    random_hits: int
    majority_hits: int
    trials: int
    seeds: int
    families: int
    paired_gain_lower_95: float

    def to_dict(self):
        data = self.__dict__.copy()
        data["absolute_gain"] = self.train_accuracy - self.random_accuracy
        data["gain_vs_majority"] = self.train_accuracy - self.majority_accuracy
        return data

class RuleTask:
    ACTIONS = ("a", "b", "c")
    LABELS = {"parity": ("even", "odd"), "mod3": ("r0", "r1", "r2"),
              "mod5": ("r0", "r1", "r2", "r3", "r4"),
              "threshold": ("low", "high")}

    def __init__(self, family, seed):
        if family not in self.LABELS:
            raise ValueError(f"unknown task family: {family}")
        self.family = family
        self.rng = random.Random(seed)
        self.mapping = {label: self.rng.choice(self.ACTIONS) for label in self.LABELS[family]}

    def sample(self):
        n = self.rng.randrange(1, 10**7)
        if self.family == "parity": return "even" if n % 2 == 0 else "odd"
        if self.family == "mod3": return f"r{n % 3}"
        if self.family == "mod5": return f"r{n % 5}"
        return "low" if n < 5_000_000 else "high"

    def correct(self, label): return self.mapping[label]


def run_benchmark(episodes=300, seeds=20, eval_per_family=100):
    if episodes < 1 or seeds < 1 or eval_per_family < 1:
        raise ValueError("all benchmark sizes must be positive")
    families = tuple(RuleTask.LABELS)
    train_hits = random_hits = majority_hits = trials = 0
    paired = {"task_success": []}
    for seed in range(seeds):
        agent = TrainAgent(seed=seed)
        base_rng = random.Random(seed + 900000)
        for offset, family in enumerate(families):
            train = RuleTask(family, seed * 31 + offset)
            observed_actions = []
            for _ in range(episodes):
                state = train.sample()
                key = family + ":" + state
                action = agent.learner.choose(key, train.ACTIONS, True)
                observed_actions.append(action)
                reward = 1. if action == train.correct(state) else -.2
                agent.learn(key, action, reward, done=True, family=family)
            majority_action = Counter(observed_actions).most_common(1)[0][0]
            heldout = RuleTask(family, seed * 31 + 100001 + offset)
            heldout.mapping = dict(train.mapping)
            for _ in range(eval_per_family):
                state = heldout.sample()
                key = family + ":" + state
                action = agent.learner.choose(key, heldout.ACTIONS, False)
                baseline = base_rng.choice(heldout.ACTIONS)
                target = heldout.correct(state)
                hit = int(action == target)
                train_hits += hit
                random_hits += int(baseline == target)
                majority_hits += int(majority_action == target)
                paired["task_success"].append((hit, int(baseline == target)))
                trials += 1
    paired_eval = paired_evaluation("Train", "random", paired, independent=True,
                                    seed=2027, bootstrap_samples=4000)
    return BenchmarkResult(train_hits/trials, random_hits/trials, majority_hits/trials,
                           train_hits, random_hits, majority_hits, trials, seeds,
                           len(families), paired_eval.lower_bounds["task_success"])
