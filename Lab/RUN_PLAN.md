# Paired comparison protocol

## Frozen versions

- World, physics, task generation, and judge: current Aether_Lab snapshot recorded in `SOURCE_SNAPSHOT.json` (upstream commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`).
- Aether/Mizar contestant: generation 0 from the copied passport, pinned to `49ff0fefe8297ac8169683664c1236cb443f411c`; its code lives under `mizar_snapshot/island/`.
- Train contestant: current `../Train` package, adapted only at the contestant interface in `island/train_adapter.py`.
- The current world and judge files are common to both contestants. The Mizar snapshot's old judge/world runners are kept only as source history and are never used to score either contestant.

## Paired seed sets

These are the judged seed ranges defined by the upstream lab specification:

| World | Seeds | Judge |
| --- | --- | --- |
| Main island | 1001–1005 | `python -m island.judge` |
| Far island | 5001–5016 | `python -m island.far_judge` |
| Late-cause island | 6001–6016 | `python -m island.late_judge` |

Both contestants receive the same seed for each world. A seed fixes the world's hidden laws and task set; the agent sees only ordinary senses and is not given the seed's hidden laws. These are paired replication seeds from the Aether benchmark, not new blind seeds. For a future independent holdout, reserve a new seed block and freeze it before either contestant sees it.

## Arms and controls

Main island: `learner.none,learner.body,forgetful.none,random.none,aimless.none,rote.none,learner.rule,learner.harm,unkept.harm`.

Far island: `learner.none,forgetful.none,random.none,told.none,aimless.none`.

Late island: `learner.none,forgetful.none,random.none,told.none,guesser.none`.

The same controls are run for both contestants. Main-island controls feed the seven-mark judge; far and late controls satisfy their respective memory, discovery, initiative and delayed-cause judges. The judges are the current copied Aether judges, not a Train-specific scoring implementation.

## Commands

From `Lab/`, install Train with `python -m pip install -e ../Train`, then run separately:

```bash
python -m island.trial --learners train --lives learner.none,learner.body,forgetful.none,random.none,aimless.none,rote.none,learner.rule,learner.harm,unkept.harm --seeds 1001-1005 --out results/train-near.json
python -m island.judge results/train-near.json
python -m island.trial --learners train --island far --lives learner.none,forgetful.none,random.none,told.none,aimless.none --seeds 5001-5016 --out results/train-far.json
python -m island.far_judge results/train-far.json
python -m island.trial --learners train --island late --lives learner.none,forgetful.none,random.none,told.none,guesser.none --seeds 6001-6016 --out results/train-late.json
python -m island.late_judge results/train-late.json
```

Repeat with `--learners aether` for the pinned Mizar passport generation. The `trial` runner resolves `aether` through the copied passport and dispatches it to the pinned contestant package.

## Interpretation

Report every judge mark, raw exam shares, per-seed outcomes, failures, and runtime. Do not pool worlds or hide failed lives. Because the seeds are paired, compare each contestant on the same seed and report paired differences. A pass on the Aether bars is not by itself evidence of superiority; a comparative claim needs uncertainty intervals and a separate new-seed replication.
