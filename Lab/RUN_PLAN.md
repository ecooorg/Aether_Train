# Paired comparison protocol

## Frozen versions

- World, physics, task generation, and judges: current Aether_Lab snapshot in `SOURCE_SNAPSHOT.json` (upstream commit `0b33d6a0bda5bdf0c9e92d6050c284bcfc3a5881`).
- Aether/Mizar contestant: generation 0 from the copied passport, pinned to `49ff0fefe8297ac8169683664c1236cb443f411c`; exact code under `mizar_snapshot/island/`.
- Train contestant: independent Train learning core via `island/train_adapter.py`.
- The current world, laws, task generators and judges are common to both contestants. The Mizar snapshot's old runner/judges are not used to score either contestant.

## Paired seed sets

| World | Seeds | Judge | Freshness |
| --- | --- | --- | --- |
| Main island | 200001–200032 | `island.judge` | New 32-seed block; checked against all kept `Aether-data/lab/island` lives and canonical Aether seed documents immediately before the run |
| Far island | 5001–5016 | `island.far_judge` | Fixed by the unchanged judge; used in the original Aether far-island judged series |
| Late-cause island | 6001–6016 | `island.late_judge` | Fixed by the unchanged judge; used in the original Aether late-cause judged series |

Both contestants receive the same seed on each world. The main-island comparison has 32 fresh paired worlds. Far and late use the exact seed IDs hardcoded into the Aether judges; those are reproductions of the existing far/late test suites, not fresh holdouts. The original far/late judged series were used for Voyager/Keeper; this run asks the passport-pinned Mizar and Train on those same worlds. The workflow does not edit or relax the judges to accept different seeds.

The main-island seed check is fail-closed against the current canonical Aether seed documents. The private `Aether-data` repository is not available to the Aether_Train Actions token, so the automated workflow cannot certify absence from every private kept life. The selected 200001–200032 block is beyond the ranges in the published Aether seed plan; the script also accepts `--lives-root` for a full local check when that private store is available. If a collision is found in the documents or supplied lives root, the run stops before loading either contestant.

## Arms and controls

Main island: `learner.none,learner.body,forgetful.none,random.none,aimless.none,rote.none,learner.rule,learner.harm,unkept.harm`.

Far island: `learner.none,forgetful.none,random.none,told.none,aimless.none`.

Late island: `learner.none,forgetful.none,random.none,told.none,guesser.none`.

The same control arm names are run for both contestants. Main-island controls feed the seven-mark judge; far and late controls satisfy their respective memory, discovery, initiative and delayed-cause judges. One upstream asymmetry matters: passport Mizar accepts but does not consume the `memory=False` flag, while Train uses it to reset learned state daily. The forgetful comparison is therefore agent-relative; inspect raw arms as well as the judge mark.

## Full run and safety

The root workflow `.github/workflows/train-island-compare.yml` runs both contestants on all three worlds. It splits each series across 60 shards (20 in parallel), joins raw lives, runs the unchanged judges, and retains raw lives and reports as a 90-day artifact. The prepare job checks the fresh main-island seed block without loading agent code. Each live job executes contestants in a network namespace with an empty environment; a network probe and environment probe must fail closed before any life runs. No token or secret is passed to a life.

After a run, `python compare_results.py joined.json --out reports` creates per-contestant judge reports and paired day-7 exam comparisons. The paired bootstrap interval resamples seed-level paired differences, not individual exam tasks. The main-island series has 32 paired seeds; far/late have 16 each.

## Interpretation

Report every judge mark, raw exam shares, per-seed outcomes, failures and runtime. Do not pool worlds or hide failed lives. A pass on Aether's bars is not by itself evidence of superiority; a comparative claim needs uncertainty intervals and a separate new-seed replication.
