"""Seeded multi-family benchmark with paired random and ablation baselines."""
import random
from dataclasses import dataclass
from collections import Counter
from .agent import TrainAgent
from .learning import QLearner
from .evaluation import paired_evaluation

@dataclass
class BenchmarkResult:
    train_accuracy: float
    random_accuracy: float
    majority_accuracy: float
    no_replay_accuracy: float
    train_hits: int
    random_hits: int
    majority_hits: int
    no_replay_hits: int
    trials: int
    seeds: int
    families: int
    paired_gain_lower_95: float
    replay_gain_lower_95: float

    def to_dict(self):
        data = self.__dict__.copy()
        data["absolute_gain"] = self.train_accuracy - self.random_accuracy
        data["gain_vs_majority"] = self.train_accuracy - self.majority_accuracy
        data["gain_vs_no_replay"] = self.train_accuracy - self.no_replay_accuracy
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
    train_hits = random_hits = majority_hits = no_replay_hits = trials = 0
    paired_random, paired_no_replay = [], []
    for seed in range(seeds):
        agent = TrainAgent(seed=seed)
        no_replay = QLearner(seed=seed + 200000)
        base_rng = random.Random(seed + 900000)
        seed_train = seed_random = seed_majority = seed_no_replay = seed_trials = 0
        for offset, family in enumerate(families):
            train = RuleTask(family, seed * 31 + offset)
            observed_actions = []
            for _ in range(episodes):
                state = train.sample()
                key = family + ":" + state
                target = train.correct(state)
                action = agent.learner.choose(key, train.ACTIONS, True)
                ablation_action = no_replay.choose(key, train.ACTIONS, True)
                observed_actions.append(action)
                agent.learn(key, action, 1. if action == target else -.2, done=True, family=family)
                no_replay.update(key, ablation_action, 1. if ablation_action == target else -.2, done=True)
            majority_action = Counter(observed_actions).most_common(1)[0][0]
            heldout = RuleTask(family, seed * 31 + 100001 + offset)
            heldout.mapping = dict(train.mapping)
            for _ in range(eval_per_family):
                state = heldout.sample()
                key = family + ":" + state
                target = heldout.correct(state)
                action = agent.learner.choose(key, heldout.ACTIONS, False)
                ablation_action = no_replay.choose(key, heldout.ACTIONS, False)
                random_action = base_rng.choice(heldout.ACTIONS)
                seed_train += int(action == target)
                seed_random += int(random_action == target)
                seed_majority += int(majority_action == target)
                seed_no_replay += int(ablation_action == target)
                seed_trials += 1
        train_hits += seed_train
        random_hits += seed_random
        majority_hits += seed_majority
        no_replay_hits += seed_no_replay
        trials += seed_trials
        paired_random.append((seed_train/seed_trials, seed_random/seed_trials))
        paired_no_replay.append((seed_train/seed_trials, seed_no_replay/seed_trials))
    random_eval = paired_evaluation("Train", "random", {"task_success": paired_random},
                                    independent=True, seed=2027, bootstrap_samples=4000)
    replay_eval = paired_evaluation("Train", "tabular_no_replay", {"task_success": paired_no_replay},
                                    independent=True, seed=2028, bootstrap_samples=4000)
    return BenchmarkResult(train_hits/trials, random_hits/trials, majority_hits/trials,
                           no_replay_hits/trials, train_hits, random_hits, majority_hits,
                           no_replay_hits, trials, seeds, len(families),
                           random_eval.lower_bounds["task_success"],
                           replay_eval.lower_bounds["task_success"])
