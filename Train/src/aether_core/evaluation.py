"""Paired, reproducible evaluation utilities for candidate policies."""
from __future__ import annotations
import math
import random
from statistics import mean
from .models import Evaluation


def paired_evaluation(candidate: str, baseline: str, paired_metrics: dict[str, list[tuple[float, float]]],
                      *, independent: bool, seed: int = 0, bootstrap_samples: int = 4000) -> Evaluation:
    """Compare candidate/baseline on matched cases; positive deltas mean improvement.

    Each metric contains (candidate_score, baseline_score) pairs from the same
    cases. The caller is responsible for keeping the evaluation set untouched
    during training and for orienting every metric so larger is better.
    """
    if bootstrap_samples < 200:
        raise ValueError("bootstrap_samples must be at least 200")
    if not paired_metrics:
        raise ValueError("at least one metric is required")
    rng = random.Random(seed)
    deltas, lower = {}, {}
    sample_sizes = set()
    for name, pairs in sorted(paired_metrics.items()):
        if not pairs:
            raise ValueError(f"metric {name!r} has no paired observations")
        clean = []
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError("each paired observation must contain candidate and baseline")
            c, b = map(float, pair)
            if not math.isfinite(c) or not math.isfinite(b):
                raise ValueError("evaluation values must be finite")
            clean.append(c - b)
        sample_sizes.add(len(clean))
        deltas[name] = mean(clean)
        boot = []
        for _ in range(bootstrap_samples):
            boot.append(mean(rng.choice(clean) for _ in range(len(clean))))
        boot.sort()
        lower[name] = boot[max(0, int(.025 * len(boot)))]
    if len(sample_sizes) != 1:
        raise ValueError("all metrics must use the same paired evaluation cases")
    return Evaluation(candidate, baseline, deltas, lower, independent=independent,
                      sample_size=next(iter(sample_sizes)))
