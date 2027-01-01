# Train Lab — isolated Aether island benchmark

This directory is an isolated, version-pinned copy of the island benchmark maintained in [ecooorg/Aether_Lab](https://github.com/ecooorg/Aether_Lab).

## Frozen source snapshots

- Current world, laws, exams and judges: `ecooorg/Aether_Lab` commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`; exact file/blob inventory in `SOURCE_SNAPSHOT.json`.
- Aether/Mizar generation 0 contestant: passport-pinned commit `49ff0fefe8297ac8169683664c1236cb443f411c`; exact inventory in `MIZAR_SNAPSHOT.json` and code under `mizar_snapshot/island/`.
- The current world, laws, task generators and judges are common to both contestants. Mizar's old runner/judges are not used to score it.
- Mutable day/generation stores and historical result lives are excluded so Train outcomes cannot be mixed with Aether's private historical result store.

The snapshots are immutable. An upstream change does not silently change this lab. To compare with a newer Aether/Mizar generation, explicitly pin a new contestant snapshot and rerun both contestants against the same frozen world/judges.

## Worlds and judges

1. `island.run` / `island.judge`: original island and seven marks.
2. `island.far_run` / `island.far_judge`: three-season far island, memory, delayed causes, discovery and stale-law tests.
3. `island.late_run` / `island.late_judge`: two-day delayed-cause island.

## Contestants

- `aether`: copied passport generation 0, imported from the exact pinned code snapshot.
- `train`: independent Train learning core via `island/train_adapter.py`; it does not inherit Aether's Explorer or Model implementation.

## Setup and tests

```bash
python -m pip install -e ../Train
python -m pip install -e ".[test]"
pytest -q
```

## Full paired comparison

The root workflow `.github/workflows/train-island-compare.yml` runs the same controls and seeds for Train and passport-pinned Aether on all three worlds. It retains raw lives and the reports as a workflow artifact. See `RUN_PLAN.md` for the protocol. The comparison script reports paired day-7 metrics and seed-level bootstrap intervals.

## Independence and limits

Train sees only ordinary island senses and acts through the same interface as any participant. It is not given hidden laws or exam answers. Forecast/attempt are evaluation-only. The judge, worlds, laws and exam generators are not modified for Train. The seed ranges are paired Aether benchmark seeds, not a new blind holdout; independent new-seed replication is required for a broad superiority claim.
