"""Seeded rule and delayed-reward benchmarks with paired ablations."""
import random
from dataclasses import dataclass
from collections import Counter
from .agent import TrainAgent
from .learning import QLearner
from .evaluation import paired_evaluation
from .council import Specialist, MultiAgentCouncil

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
    delayed_chain_accuracy: float
    delayed_chain_no_replay_accuracy: float
    delayed_chain_trials: int
    delayed_chain_gain_lower_95: float

    def to_dict(self):
        data = self.__dict__.copy()
        data["absolute_gain"] = self.train_accuracy - self.random_accuracy
        data["gain_vs_majority"] = self.train_accuracy - self.majority_accuracy
        data["gain_vs_no_replay"] = self.train_accuracy - self.no_replay_accuracy
        data["delayed_chain_gain"] = self.delayed_chain_accuracy - self.delayed_chain_no_replay_accuracy
        return data

@dataclass
class CouncilBenchmarkResult:
    council_accuracy: float
    selected_specialist_accuracy: float
    mean_specialist_accuracy: float
    trials: int
    seeds: int
    specialists: int
    paired_gain_lower_95: float

    def to_dict(self):
        return {**self.__dict__,
                "gain_vs_selected_specialist": self.council_accuracy - self.selected_specialist_accuracy}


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


def _chain_episode(learner, train_agent=None, length=6):
    state = 0
    actions = ("advance", "reset")
    for _ in range(length):
        action = learner.choose(state, actions, True)
        next_state = state + 1 if action == "advance" else 0
        done = action == "reset" or next_state == length
        reward = 1.0 if next_state == length else 0.0
        next_actions = () if done else actions
        if train_agent is not None:
            train_agent.learn(state, action, reward, next_state, next_actions, done, "delayed_chain")
        else:
            learner.update(state, action, reward, next_state, next_actions, done)
        state = next_state
        if done:
            break


def _chain_evaluate(learner, episodes=50, length=6):
    actions = ("advance", "reset")
    hits = 0
    for _ in range(episodes):
        state = 0
        success = True
        for _ in range(length):
            action = learner.choose(state, actions, False)
            if action != "advance":
                success = False
                break
            state += 1
        hits += int(success)
    return hits / episodes


def run_benchmark(episodes=300, seeds=20, eval_per_family=100, chain_eval_episodes=50):
    if min(episodes, seeds, eval_per_family, chain_eval_episodes) < 1:
        raise ValueError("all benchmark sizes must be positive")
    families = tuple(RuleTask.LABELS)
    train_hits = random_hits = majority_hits = no_replay_hits = trials = 0
    paired_random, paired_no_replay = [], []
    chain_train_scores, chain_baseline_scores = [], []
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

        chain_agent = TrainAgent(seed=seed + 100000)
        chain_baseline = QLearner(seed=seed + 300000)
        for _ in range(episodes):
            _chain_episode(chain_agent.learner, chain_agent, length=6)
            _chain_episode(chain_baseline, None, length=6)
        chain_train_scores.append(_chain_evaluate(chain_agent.learner, chain_eval_episodes))
        chain_baseline_scores.append(_chain_evaluate(chain_baseline, chain_eval_episodes))

    random_eval = paired_evaluation("Train", "random", {"task_success": paired_random},
                                    independent=True, seed=2027, bootstrap_samples=4000)
    replay_eval = paired_evaluation("Train", "tabular_no_replay", {"task_success": paired_no_replay},
                                    independent=True, seed=2028, bootstrap_samples=4000)
    chain_eval = paired_evaluation("Train_delayed_chain", "tabular_no_replay",
        {"task_success": list(zip(chain_train_scores, chain_baseline_scores))},
        independent=True, seed=2029, bootstrap_samples=4000)
    return BenchmarkResult(train_hits/trials, random_hits/trials, majority_hits/trials,
        no_replay_hits/trials, train_hits, random_hits, majority_hits, no_replay_hits,
        trials, seeds, len(families), random_eval.lower_bounds["task_success"],
        replay_eval.lower_bounds["task_success"], sum(chain_train_scores)/seeds,
        sum(chain_baseline_scores)/seeds, seeds*chain_eval_episodes,
        chain_eval.lower_bounds["task_success"])


def run_council_benchmark(episodes=300, seeds=20, eval_per_family=100, specialists=3):
    """Select a specialist on validation, then compare council and selected specialist on holdout."""
    if min(episodes, seeds, eval_per_family, specialists) < 1:
        raise ValueError("all benchmark sizes must be positive")
    council_scores, selected_scores, individual_scores = [], [], []
    trials = 0
    families = tuple(RuleTask.LABELS)
    for seed in range(seeds):
        members = [Specialist(f"specialist-{i}", f"independent-{i}", seed=seed*101+i)
                   for i in range(specialists)]
        council = MultiAgentCouncil(members)
        for offset, family in enumerate(families):
            task = RuleTask(family, seed*31+offset)
            for _ in range(episodes):
                state = task.sample()
                key = family + ":" + state
                target = task.correct(state)
                for specialist in members:
                    action = specialist.learner.choose(key, task.ACTIONS, True)
                    reward = 1. if action == target else -.2
                    specialist.learn(key, action, reward, done=True)

        validation = [0] * specialists
        validation_n = 0
        for offset, family in enumerate(families):
            task = RuleTask(family, seed*31+200001+offset)
            task.mapping = dict(RuleTask(family, seed*31+offset).mapping)
            for _ in range(eval_per_family):
                state = task.sample()
                key = family + ":" + state
                target = task.correct(state)
                for i, specialist in enumerate(members):
                    validation[i] += int(specialist.learner.choose(key, task.ACTIONS, False) == target)
                validation_n += 1
        selected = max(range(specialists), key=lambda i: (validation[i], -i))

        council_hits = selected_hits = 0
        per_specialist = [0] * specialists
        test_n = 0
        for offset, family in enumerate(families):
            task = RuleTask(family, seed*31+300001+offset)
            task.mapping = dict(RuleTask(family, seed*31+offset).mapping)
            for _ in range(eval_per_family):
                state = task.sample()
                key = family + ":" + state
                target = task.correct(state)
                decision = council.deliberate(key, task.ACTIONS)
                council_hits += int(decision["action"] == target)
                for i, specialist in enumerate(members):
                    hit = int(specialist.learner.choose(key, task.ACTIONS, False) == target)
                    per_specialist[i] += hit
                    if i == selected:
                        selected_hits += hit
                test_n += 1
        council_scores.append(council_hits/test_n)
        selected_scores.append(selected_hits/test_n)
        individual_scores.append(sum(per_specialist)/(specialists*test_n))
        trials += test_n
    paired = paired_evaluation("council", "validation_selected_specialist",
        {"task_success": list(zip(council_scores, selected_scores))},
        independent=True, seed=3031, bootstrap_samples=4000)
    return CouncilBenchmarkResult(sum(council_scores)/seeds, sum(selected_scores)/seeds,
        sum(individual_scores)/seeds, trials, seeds, specialists,
        paired.lower_bounds["task_success"])
