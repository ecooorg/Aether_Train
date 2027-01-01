# Train Lab — isolated Aether island benchmark

This directory is an isolated, version-pinned copy of the island benchmark maintained in [ecooorg/Aether_Lab](https://github.com/ecooorg/Aether_Lab).

## Frozen source snapshots

- Current world, laws, exams and judges: `ecooorg/Aether_Lab` commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`; exact file/blob inventory in `SOURCE_SNAPSHOT.json`.
- Aether/Mizar generation 0 contestant: passport-pinned commit `49ff0fefe8297ac8169683664c1236cb443f411c`; exact inventory in `MIZAR_SNAPSHOT.json` and code under `mizar_snapshot/island/`.
- The current world, laws, task generators and judges are common to both contestants. Mizar's old runner/judges are not used to score it.
- The source snapshots exclude mutable day/generation stores and historical result lives so Train results cannot be mixed with Aether's private historical store.

The main `island/` source and the `mizar_snapshot/` source are immutable snapshots. An upstream change does not silently change this lab. To compare with a newer Aether/Mizar generation, explicitly pin a new contestant snapshot and rerun both contestants against the same frozen world/judges.

## Worlds and judges

1. `island.run` / `island.judge`: original island and seven marks.
2. `island.far_run` / `island.far_judge`: three-season far island, memory, delayed causes, discovery and stale-law tests.
3. `island.late_run` / `island.late_judge`: two-day delayed-cause island.

The trial runner is `island.trial`. The judge, worlds, laws and exam generators are common to all contestants and must not be modified to favour Train.

## Contestants

- `aether`: resolves through copied `agent/passport.json` to the exact generation-0 learner and imports its code from `mizar_snapshot/island/`.
- `train`: independent Train learning core via `island/train_adapter.py`; it does not inherit Aether's Explorer or Model implementation.

## Setup

```bash
python -m pip install -e ../Train
PYTHONPATH=. python -m island.trial --learners train --lives learner.none --seeds 1001 --days 1 --out /tmp/train-smoke.json
```

See `RUN_PLAN.md` for the paired seed sets, controls, judges and full commands.

## Independence and limits

Train sees only ordinary island senses and may act through the same interface as any participant. It is not given hidden laws or exam answers. Forecast/attempt are evaluation-only and must not update learning state. Results are descriptive unless paired differences and uncertainty support a stronger claim. A new-seed replication is required for a general superiority claim.
