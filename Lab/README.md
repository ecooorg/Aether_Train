# Train Lab — isolated Aether island benchmark

This directory is an isolated, version-pinned copy of the island benchmark maintained in [ecooorg/Aether_Lab](https://github.com/ecooorg/Aether_Lab).

## Source fidelity

- Upstream repository: `ecooorg/Aether_Lab`
- Upstream source commit: `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`
- Upstream tree: `1fa089111d3e0e3f02fb856b2f67a279c8ab6f64`
- Copied source/config files: 83
- Exact upstream world, laws, exams, and judges are under `island/`.
- The upstream `island/` and `agent/` source files are copied byte-for-byte. The judge/world/law files are not to be adapted for Train.
- Mutable run history (`days.json`, `generations.json`) and old result lives (`island/results/`) are intentionally excluded so this lab cannot mix Train outcomes with Aether's private historical result store.

The manifest `SOURCE_SNAPSHOT.json` records every copied upstream path and blob SHA. A later upstream change does not silently change this lab. To compare with a newer Aether/Mizar version, create a new explicitly versioned snapshot and rerun all contestants on the same frozen snapshot.

## Worlds and judges

1. `island.run` / `island.judge`: the original island and seven marks.
2. `island.far_run` / `island.far_judge`: the three-season far island, memory, delayed causes, discovery, and stale-law tests.
3. `island.late_run` / `island.late_judge`: the two-day delayed-cause island.

The island trial runner is `island.trial`. It calls the same world and judge code for every participant. No agent code is allowed to alter the laws, task generation, judge thresholds, or seed lists.

## Contestants

- `aether`: resolves from the copied `agent/passport.json` and the pinned Aether learner code.
- `train`: the independent Train adapter, to be registered in `island/run.py`; its learning core is imported from `../Train/src/aether_core`.

## Running

From this directory after installing the Train package:

```bash
python -m pip install -e ../Train
PYTHONPATH=. python -m island.trial --learners train --lives learner.none,learner.body,forgetful.none,random.none,aimless.none,rote.none,learner.rule,learner.harm,unkept.harm --seeds 1001-1005 --out results/train-near.json
PYTHONPATH=. python -m island.judge results/train-near.json
```

Far and late island runs use the exact seed ranges and judge contracts in their respective judge modules. See `RUN_PLAN.md` for the paired protocol.

## Independence and limits

Train is not given the judge's hidden laws or exam answers. The exam interface is forecast/attempt only and must not update learning state. Aether and Train are run as separate processes against the same seed-specific worlds and the same judge. Results are descriptive unless the paired sample and uncertainty support a stronger claim. No claim of superiority is made before the full protocol finishes.
