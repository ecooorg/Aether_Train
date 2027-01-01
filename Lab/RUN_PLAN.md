# Paired comparison protocol

## Frozen versions

- World, physics, task generation, and judge: current Aether_Lab snapshot recorded in `SOURCE_SNAPSHOT.json` (upstream commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`).
- Aether/Mizar contestant: generation 0 from the copied passport, pinned to `49ff0fefe8297ac8169683664c1236cb443f411c`; its exact code is under `mizar_snapshot/island/`.
- Train contestant: current `../Train` package, adapted only at the contestant interface in `island/train_adapter.py`.
- The current world, laws, task generators and judges are common to both contestants. The Mizar snapshot's old runner/judges are not used to score either contestant.

## Paired seed sets

| World | Seeds | Judge |
| --- | --- | --- |
| Main island | 1001–1005 | `python -m island.judge` |
| Far island | 5001–5016 | `python -m island.far_judge` |
| Late-cause island | 6001–6016 | `python -m island.late_judge` |

Both contestants receive the same seed for each world. A seed fixes the world's hidden laws and task set; the agent sees only ordinary senses and is not given the seed's hidden laws. These are the same paired seed ranges specified by Aether's judged protocol, not a new blind holdout. For a future independent holdout, reserve a new seed block and freeze it before either contestant sees it.

## Arms and controls

Main island: `learner.none,learner.body,forgetful.none,random.none,aimless.none,rote.none,learner.rule,learner.harm,unkept.harm`.

Far island: `learner.none,forgetful.none,random.none,told.none,aimless.none`.

Late island: `learner.none,forgetful.none,random.none,told.none,guesser.none`.

The same controls are run for both contestants. Main-island controls feed the seven-mark judge; far and late controls satisfy their respective memory, discovery, initiative and delayed-cause judges. The judges are the current copied Aether judges, not a Train-specific scoring implementation.

## Full run

The root workflow `.github/workflows/train-island-compare.yml` runs both contestants on all three worlds and all paired seeds. It splits each series across 20 independent jobs, joins the raw lives, runs the unchanged judges, and retains both raw lives and reports as a 90-day workflow artifact. It is triggered when the workflow is added/changed or manually through GitHub Actions.

After a run, `python compare_results.py joined.json --out reports` creates the per-contestant judge reports and paired day-7 exam comparisons. The paired bootstrap interval resamples island-level paired differences, not individual exam tasks. The main-island series has only five paired seeds; intervals there are necessarily coarse.

## Interpretation

Report every judge mark, raw exam shares, per-seed outcomes, failures, and runtime. Do not pool worlds or hide failed lives. A pass on Aether's bars is not by itself evidence of superiority; a comparative claim needs uncertainty intervals and a separate new-seed replication.
