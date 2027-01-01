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
    # Bootstrap independent seed-level clusters, not individual correlated
    # samples from the same hidden mapping.
    paired_seed_scores = []
    for seed in range(seeds):
        agent = TrainAgent(seed=seed)
        base_rng = random.Random(seed + 900000)
        seed_train = seed_random = seed_majority = seed_trials = 0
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
                random_hit = int(baseline == target)
                majority_hit = int(majority_action == target)
                seed_train += hit
                seed_random += random_hit
                seed_majority += majority_hit
                seed_trials += 1
        train_hits += seed_train
        random_hits += seed_random
        majority_hits += seed_majority
        trials += seed_trials
        paired_seed_scores.append((seed_train/seed_trials, seed_random/seed_trials))
    paired_eval = paired_evaluation("Train", "random", {"task_success": paired_seed_scores},
                                    independent=True, seed=2027, bootstrap_samples=4000)
    return BenchmarkResult(train_hits/trials, random_hits/trials, majority_hits/trials,
                           train_hits, random_hits, majority_hits, trials, seeds,
                           len(families), paired_eval.lower_bounds["task_success"])
