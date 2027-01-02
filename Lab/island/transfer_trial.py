"""Paired cross-world transfer experiment for Train.

The shared libraries are trained on near and far worlds, then evaluated on held-out
late-world seeds against both no-transfer Train and the pinned Aether agent.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean

from aether_core.skills import SkillLibrary
from .rule_transfer import RuleLibrary
from . import far_run, late_run, run


def _numbers(value: str) -> list[int]:
    result = []
    for part in value.split(","):
        first, separator, last = part.partition("-")
        result.extend(range(int(first), int(last or first) + 1))
    if len(set(result)) != len(result):
        raise ValueError("seed lists must not contain duplicates")
    return result


def _late_score(life: dict) -> float:
    day = max(life["exams"])
    return float(life["exams"][day]["late"])


def _judge_record(life, learner_name):
    return life | {"learner": learner_name,
                   "exams": {str(day): exam for day, exam in life["exams"].items()}}


def _paired_stats(deltas):
    if not deltas:
        return {"mean_delta": None, "bootstrap_95_interval": None,
                "wins": 0, "ties": 0, "losses": 0, "deltas": []}
    rng = random.Random(20270102)
    samples = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    low = samples[int(.025 * len(samples))]
    high = samples[min(len(samples) - 1, int(.975 * len(samples)))]
    return {
        "mean_delta": mean(deltas),
        "bootstrap_95_interval": [low, high],
        "wins": sum(value > 0 for value in deltas),
        "ties": sum(value == 0 for value in deltas),
        "losses": sum(value < 0 for value in deltas),
        "deltas": deltas,
    }


def run_transfer_trial(source_seeds, target_seeds, days=7):
    """Train a shared skill library on two worlds and compare late-world target lives."""
    source_seeds = list(map(int, source_seeds))
    target_seeds = list(map(int, target_seeds))
    if not source_seeds or not target_seeds or days < 1:
        raise ValueError("source seeds, target seeds and positive days are required")
    if set(source_seeds) & set(target_seeds):
        raise ValueError("source and target seeds must be disjoint")

    run.set_transfer_library(None, None)
    baseline = [late_run.life("learner", seed, days=days, learner="train")
                for seed in target_seeds]
    baseline_forgetful = [late_run.life("forgetful", seed, days=days, learner="train")
                          for seed in target_seeds]
    aether = [late_run.life("learner", seed, days=days, learner=run.AETHER_LEARNER)
              for seed in target_seeds]
    aether_forgetful = [late_run.life("forgetful", seed, days=days,
                                      learner=run.AETHER_LEARNER)
                        for seed in target_seeds]

    library = SkillLibrary()
    rules = RuleLibrary()
    sources = []
    run.set_transfer_library(library, rules)
    try:
        for seed in source_seeds:
            sources.append(run.life("learner", seed, days=days, learner="train"))
            sources.append(far_run.life("learner", seed, days=days, learner="train"))
        # Freeze source evidence before any target life to prevent evaluation leakage.
        run.set_transfer_library(library, rules, read_only=True)
        frozen_skills, frozen_rules = library.export(), rules.export()
        transferred = [late_run.life("learner", seed, days=days, learner="train")
                       for seed in target_seeds]
        transfer_forgetful = [late_run.life("forgetful", seed, days=days, learner="train")
                              for seed in target_seeds]
        if library.export() != frozen_skills or rules.export() != frozen_rules:
            raise RuntimeError("transfer evidence changed during held-out target evaluation")
    finally:
        run.set_transfer_library(None, None)

    baseline_scores = [_late_score(row) for row in baseline]
    aether_scores = [_late_score(row) for row in aether]
    transferred_scores = [_late_score(row) for row in transferred]
    deltas = [after - before for before, after in
              zip(baseline_scores, transferred_scores, strict=True)]
    aether_deltas = [after - baseline_score for baseline_score, after in
                     zip(aether_scores, transferred_scores, strict=True)]
    exported = library.export()
    promoted = [row for row in exported if row.get("scope") == "global"]
    official_judges = None
    if days == 7 and target_seeds == list(range(6001, 6017)):
        from . import late_judge
        official_judges = {
            "train_no_transfer": late_judge.marks(
                [_judge_record(row, "train") for row in baseline]
                + [_judge_record(row, "train") for row in baseline_forgetful]),
            "train_transfer": late_judge.marks(
                [_judge_record(row, "train") for row in transferred]
                + [_judge_record(row, "train") for row in transfer_forgetful]),
            "aether": late_judge.marks(
                [_judge_record(row, run.AETHER_LEARNER) for row in aether]
                + [_judge_record(row, run.AETHER_LEARNER) for row in aether_forgetful]),
        }
    return {
        "design": {
            "source_worlds": ["Island", "FarIsland"],
            "target_world": "LateIsland",
            "source_seeds": source_seeds,
            "target_seeds": target_seeds,
            "days": days,
            "judges_changed": False,
        },
        "baseline": baseline,
        "baseline_forgetful": baseline_forgetful,
        "aether": aether,
        "aether_forgetful": aether_forgetful,
        "source_training": sources,
        "transfer": transferred,
        "transfer_forgetful": transfer_forgetful,
        "official_late_judges": official_judges,
        "transfer_library": exported,
        "transfer_rules": rules.export(),
        "summary": {
            "baseline_late_mean": mean(baseline_scores),
            "aether_late_mean": mean(aether_scores),
            "transfer_late_mean": mean(transferred_scores),
            "transfer_vs_baseline": _paired_stats(deltas),
            "transfer_vs_aether": _paired_stats(aether_deltas),
            "promoted_skill_count": len(promoted),
            "promoted_skills": [row["name"] for row in promoted],
            "transfer_rule_count": len(rules.rules),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-seeds", required=True,
                        help="training seeds, e.g. 1001-1008")
    parser.add_argument("--target-seeds", required=True,
                        help="held-out late-world seeds, e.g. 2001-2016")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = run_transfer_trial(_numbers(args.source_seeds),
                                _numbers(args.target_seeds), args.days)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    summary = result["summary"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
