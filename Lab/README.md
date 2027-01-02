# Train Lab — isolated Aether island benchmark

This directory is an isolated, version-pinned copy of the island benchmark maintained in [ecooorg/Aether_Lab](https://github.com/ecooorg/Aether_Lab).

## Frozen source snapshots

- Current world, laws, exams and judges: `ecooorg/Aether_Lab` commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`; exact inventory in `SOURCE_SNAPSHOT.json`.
- Aether/Mizar generation 0 contestant: passport-pinned commit `49ff0fefe8297ac8169683664c1236cb443f411c`; exact inventory in `MIZAR_SNAPSHOT.json` and code under `mizar_snapshot/island/`.
- The current world, laws, task generators and judges are common to both contestants. Mizar's old runner/judges are not used to score either contestant.
- Mutable day/generation stores and historical result lives are excluded so Train outcomes cannot be mixed with Aether's historical store.

## Worlds and judges

1. `island.run` / `island.judge`: original island and seven marks.
2. `island.far_run` / `island.far_judge`: three-season far island and delayed causes.
3. `island.late_run` / `island.late_judge`: two-day delayed-cause island.

## Contestants

- `aether`: copied passport generation 0 (Mizar), imported from its exact pinned code snapshot.
- `train`: independent Train learning core via `island/train_adapter.py`; it does not inherit Aether's Explorer or Model implementation.

## Full paired comparison

The root workflow `.github/workflows/train-island-compare.yml` runs both contestants on all three worlds with the same controls and unchanged Aether judges. It uses a 32-seed main-island block checked against the published Aether seed documents and the fixed far/late seed ranges required by those judges. The private Aether-data lives store is not accessible to this repository’s Actions token, so the automated run does not claim a full private-ledger check; `check_fresh_seeds.py --lives-root ...` supports that stronger check when the store is mounted locally. Agent execution is network-isolated and receives an empty environment. Raw lives and judge reports are retained as a workflow artifact. See `RUN_PLAN.md` and `ADAPTER_PATCHES.md`.

The far/late seed ranges are pre-existing Aether judged suites, not new holdouts. The main-island series is the fresh independent paired check.

## Setup and tests

```bash
python -m pip install -e ../Train
python -m pip install -e ".[test]"
pytest -q
```


## Cross-world skill-transfer experiment

The Train adapter can optionally share an evidence-gated `SkillLibrary` and a conservative `RuleLibrary` across sequential lives. Near, far and late runners identify their actual world class; repeated seeds in one world do not satisfy the cross-world promotion gate. Daily keep/rollback snapshots preserve the shared library reference instead of silently copying it.

Run a paired transfer experiment from two source worlds into held-out late-world seeds:

```bash
cd Lab
python -m island.transfer_trial --source-seeds 1001-1008 --target-seeds 2001-2016 --days 7 --out results/train-transfer.json
```

The seed ranges above illustrate command syntax only. The runner checks that source and target sets are disjoint, but does not scan the private Aether-data lives ledger; do not describe arbitrary ranges as fresh without running the full local ledger check.

The runner first measures no-transfer Train and pinned Aether baselines on the target seeds, then trains shared skill and transition-rule libraries on near and far source lives, and finally evaluates transfer on the same target seeds. It retains raw life records, the exported libraries, promoted-skill names, transition rules and paired late-score deltas against both baselines. A transition rule is used only when the same exact input/output mapping is consistent in at least two source world types; contradictory evidence in the target world vetoes transfer. This is a paired late-world comparison, not yet a full three-world Train-vs-Aether comparison. With the fixed late judge seed block `6001-6016` and seven days, it also runs the unchanged `late_judge` for Train without transfer, Train with frozen transfer, and pinned Aether, each with its corresponding forgetting control. Those fixed seeds are a reproduction set, not a fresh holdout.


### Durable Train island checkpoints

`TrainIsland.save_checkpoint(path, metadata)` and `load_checkpoint(path)` preserve the core Train checkpoint plus adapter-specific state: transition-inducer samples, discovered map/noise state, inventory and pending work, action history, exploration RNG streams, movement-cost estimates, and the optional shared transfer library. The envelope is atomic and checksummed. Resume requires constructing the adapter with the same seed; loading validates the envelope and the core checkpoint before replacing live state. The format is research persistence, not encrypted storage.


## Preregistered safe experiments

`TrainIsland.design_experiment(...)` creates a hypothesis-linked, preregistered control/treatment comparison. A probe is executed only when both arms are currently legal and the caller supplies a `safe_actions` mapping that rates both below `max_experiment_risk` (default 0.05). The adapter randomizes assignments within the recorded context and records the outcome on the next observation; the assignment is included in the island checkpoint. If either arm is illegal, unclassified or too risky, Train falls back to its normal policy and records no experimental assignment.

The safety rating is supplied by the environment or experiment harness. Train does not yet possess an autonomous, validated hazard model, so this gate must not be described as an independent guarantee of physical safety.
