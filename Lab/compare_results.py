"""Judge and compare paired Train/Aether island runs without changing the upstream judges."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean

from agent import passport
from island import far_judge, judge, late_judge

EXPECTED = {"near": 288, "far": 80, "late": 80}


def _day7(row):
    exams = row.get("exams", {})
    return exams.get("7", exams.get(7))


def _metrics(exam):
    out = {}
    if not exam:
        return out
    for key, value in exam.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = float(value)
        elif key == "depth" and isinstance(value, list):
            for index, item in enumerate(value, 1):
                if isinstance(item, (int, float)):
                    out[f"depth_{index}"] = float(item)
    return out


def _bootstrap(values, seed, draws=10000):
    if not values:
        return [None, None]
    rng = random.Random(seed)
    samples = sorted(mean([rng.choice(values) for _ in values]) for _ in range(draws))
    return [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]]


def paired_comparison(train_rows, aether_rows, world):
    train = {row["seed"]: _metrics(_day7(row)) for row in train_rows
             if row.get("arm") == "learner" and not row.get("change") and _day7(row)}
    aether = {row["seed"]: _metrics(_day7(row)) for row in aether_rows
              if row.get("arm") == "learner" and not row.get("change") and _day7(row)}
    common = sorted(set(train) & set(aether))
    names = sorted(set.intersection(*(set(train[s]) & set(aether[s]) for s in common))) if common else []
    results = {}
    for name in names:
        differences = [train[s][name] - aether[s][name] for s in common]
        wins = sum(value > 1e-12 for value in differences)
        losses = sum(value < -1e-12 for value in differences)
        results[name] = {
            "paired_seeds": len(differences),
            "train_mean": mean(train[s][name] for s in common),
            "aether_mean": mean(aether[s][name] for s in common),
            "train_minus_aether": mean(differences),
            "bootstrap_95_percentile_interval": _bootstrap(differences, 20270101 + len(world) + len(name)),
            "train_wins": wins,
            "aether_wins": losses,
            "ties": len(differences) - wins - losses,
        }
    return results


def run(joined_path, outdir):
    lives = json.loads(Path(joined_path).read_text(encoding="utf-8"))
    failures = [row for row in lives if "failed" in row]
    if failures:
        raise RuntimeError(f"{len(failures)} island lives failed; first failure: {failures[0]}")
    aether_name = passport()["learner"]
    contestants = {"train": "train", "aether": aether_name}
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "world_snapshot": "0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881",
        "aether_passport_commit": "49ff0fefe8297ac8169683664c1236cb443f411c",
        "paired_seed_protocol": {"near": "200001-200032", "far": "5001-5016", "late": "6001-6016"},
        "failed_lives": 0,
        "worlds": {},
    }
    for world in ("near", "far", "late"):
        rows = [row for row in lives if row.get("island", "near") == world]
        by_name = {name: [row for row in rows if row.get("learner") == learner]
                   for name, learner in contestants.items()}
        for name, selected in by_name.items():
            if len(selected) != EXPECTED[world]:
                raise ValueError(f"{world}/{name}: expected {EXPECTED[world]} lives, got {len(selected)}")
            (out / f"{name}-{world}-lives.json").write_text(json.dumps(selected, indent=1), encoding="utf-8")
        if world == "near":
            judged = {name: judge.marks(selected) for name, selected in by_name.items()}
        elif world == "far":
            judged = {name: far_judge.marks(selected) for name, selected in by_name.items()}
        else:
            judged = {name: late_judge.marks(selected) for name, selected in by_name.items()}
        for name, result in judged.items():
            (out / f"{name}-{world}-judge.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        summary["worlds"][world] = {
            "life_counts": {name: len(selected) for name, selected in by_name.items()},
            "judges": judged,
            "paired_day7_exam_metrics_train_minus_aether": paired_comparison(
                by_name["train"], by_name["aether"], world),
        }
    (out / "comparison-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("joined")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    run(args.joined, args.out)


if __name__ == "__main__":
    main()
