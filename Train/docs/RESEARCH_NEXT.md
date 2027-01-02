# Train research cycle: persistence, discovery, transfer

## Changes in this cycle

- `aether_core.checkpoint` stores policy values, replay entries, episodic observations, skills, outcome counts, grouped intervention counts, curriculum statistics and counters in one atomic, checksummed checkpoint.
- `TrainAgent.save_checkpoint()` and `TrainAgent.load_checkpoint()` expose save/restore. Loading validates the complete payload and checksum before mutating the live agent.
- `QLearner.choose_ucb()` and `TrainAgent.act_exploratory()` add an uncertainty bonus based on actual state/action attempt counts. The island adapter now uses this choice among its legal candidate actions.
- `CausalModel.contrast()` reports a within-group treated/control success-rate contrast and explicitly labels it observational, not causal proof.
- The three compact Aether island life archives are stored separately in `Lab/reference_data/aether_island/`.

## Important limitations

- Checkpoints are local research artifacts, not encrypted storage. Do not put credentials, personal records or private chat exports in them.
- A checkpoint preserves policy and experience but does not claim that all state abstractions transfer safely between different worlds. Transfer must be tested with held-out islands and negative-transfer checks.
- UCB is a bounded exploration heuristic, not a substitute for a world model or a safe experiment planner. The environment remains the authority on legal actions.
- `CausalModel.contrast()` is descriptive unless treatment assignment is randomized and confounding is controlled.
- No result from the current synthetic benchmark demonstrates parity with Aether. All claims must be based on the unchanged island judges and paired held-out seeds.

## Next research priorities

1. **Persistent experience:** add checkpoint/resume to the island runner at episode/day boundaries; test exact resume equivalence and corruption recovery.
2. **Causal discovery:** log explicit preconditions, interventions, controls, delayed outcomes and confounders; introduce randomized safe probes with preregistered metrics.
3. **Transfer:** skills now carry local/global scope, source-domain evidence and an optional target domain. `promote()` requires repeated success replicated across at least two source domains; `TrainIsland` can consume a supplied library but only selects a transferred action when its preconditions match and the action is legal. Lineage merges demote skills to local when parents disagree on portability. Next, discover invariant state/effect abstractions that match across islands, then evaluate zero-shot transfer, fine-tuning and negative transfer on unseen seeds.
4. **Long-horizon planning:** evaluate multi-step plans against the same judge with ablations for memory, causal model, exploration and planning horizon.
5. **Comparison discipline:** rerun all three worlds on new paired seeds, report every judge mark and failure, and retain per-seed raw results.


## Guarded skill transfer (implemented)

`Skill` now carries an explicit `scope` (`local` by default) and optional `domain`. Skills are not considered portable merely because they performed well on one island. A caller must explicitly pass them through `SkillLibrary.promote()` with a minimum-attempt and minimum-success gate. The receiving library can then use `import_transferable()` to copy only global skills whose action is legal in the target environment and whose domain is compatible. Conflicting definitions are reported and left untouched. Checkpoints and lineage snapshots preserve the scope/domain metadata; older skill records default to local.

This is a guarded transfer primitive, not yet a claim that Train has discovered universal world laws. The island adapter currently learns local experience; the next integration step is to identify candidate invariant effects and promote them only after cross-island replication.

## Checkpoint API

```python
from aether_core import TrainAgent
agent = TrainAgent(seed=7)
# ... run and learn ...
agent.save_checkpoint("runs/agent.json", {"world": "near", "seed": 7})
restored = TrainAgent(seed=8)
restored.load_checkpoint("runs/agent.json")
```


## Randomized experiments (implemented primitive)

`ExperimentEngine` now supports preregistered, balanced random assignment between control and treatment within each recorded context stratum. `record_trial()` stores the assigned arm, context and measured outcome together; `summary()` reports arm means, a treatment-minus-control estimate and an approximate 95% interval. The assignment RNG is seeded from Train's seed and persisted in the agent checkpoint, so a resumed run can continue the assignment stream. This is a reusable experiment primitive; it is not yet wired into island action selection.

This is an experiment-design primitive, not yet an island-level causal result. The island adapter still needs to nominate genuinely comparable legal actions, define a safety gate, execute the assigned arm, and record delayed outcomes and confounders. The reported interval is a simple independent-samples approximation and should not be interpreted as reliable with tiny samples or clustered/repeated observations.


## Cross-domain skill transfer (implemented primitive and adapter hook)

A skill starts local. The only supported promotion path requires both an attempt/success threshold and evidence from at least two distinct source world types in `evidence_domain`. The island adapter extracts a small world-agnostic context (`night`, occupied inventory slots and strength band), tags evidence with the source world type, accepts an optional `transfer_skills` library, and checks both context compatibility and legal actions before using a transferred action. Checkpoints and lineage snapshots retain source-world evidence; multi-parent merges conservatively demote a skill if portability or target-domain metadata disagree.

The current transfer abstraction is intentionally small and omits many state variables. This permits cross-world matching but risks aliasing states; legality checks and a minimum evidence threshold reduce, but do not eliminate, negative transfer. A learned world-invariant abstraction and cross-island held-out evaluation are still required before claiming robust transfer.


## Checkpoint boundary

Schema 2 also preserves the learner and experiment RNG streams, world observations, categorical beliefs, hypotheses, source-reliability evidence, confidence calibration, experiment assignments and portable-skill provenance. Schema 1 checkpoints are migrated on load with safe defaults for fields that did not previously exist.

This still is not a byte-for-byte snapshot of every runtime object: distribution-shift detector windows, policy-population/evolution state, counterfactual evaluator internals, the island transition inducer, adapter navigation caches and the environment's own world state are not included. Exact whole-life resume therefore remains open work; the current API restores the agent's durable learning/reasoning core, not a running island simulation.


## Cross-world transfer is now connected to island learning

When an explicit shared SkillLibrary is supplied to TrainIsland, the adapter records action-level evidence using a small context abstraction (night, occupied inventory slots and coarse strength band). A skill is promoted automatically only after at least 10 attempts, at least 90% positive-reward outcomes, and evidence from at least two distinct world classes. Near, far and late runners pass the actual island class into Train; repeated seeds in the same world class do not count as cross-world replication. At use time, the abstraction must match and the action must still be in the target island's legal candidate set. Legacy exact-state transfer remains supported for compatibility.

This is a narrow, evidence-gated policy-skill transfer mechanism, not a claim that all learned transition laws are universal. It is opt-in: experiments must explicitly share a library across source lives and preserve that library separately. It can still transfer a spurious action if the abstraction omits a relevant variable; negative-transfer and ablation tests remain mandatory.


## Lab integration update: durable state, verified transfer and safe probes

The Lab adapter now exposes atomic, checksummed whole-agent checkpoints covering the Train core, adapter map/history state, transition-inducer samples, both exploration RNG streams, pending experiment assignments, and optional shared skill/rule libraries. Checkpoint loading validates the core and adapter envelope before replacing live state and requires the same world seed.

Portable policy skills are restricted to item transformations and include the visible input operands in their context. Promotion requires at least 10 overall attempts, at least 90% overall success, and at least three replications at at least 90% success in each of two world classes. Generic movement and survival actions are excluded. The separate empirical RuleLibrary transfers an exact input/output transition only when it is consistent (at least 90%) in two or more world classes, each with at least three observations; inconsistent target-world evidence vetoes use. These are repeated observed transition regularities, not by themselves randomized causal estimates.

The adapter also supports preregistered control/treatment experiments. Both arms must be legal and the caller must explicitly supply risk ratings below the configured threshold; otherwise no experimental assignment occurs. Outcomes are recorded on the next observation and update the linked hypothesis. The risk ratings are supplied by the environment/harness; Train does not yet have an autonomous validated hazard model.

The paired transfer runner trains on near and far source worlds, freezes the shared libraries in read-only mode, and compares late-world Train transfer against no-transfer Train and pinned Aether on identical target seeds. It also runs the unchanged late judge when the fixed 6001–6016 seven-day series is selected. Those fixed judge seeds are reproductions, not fresh holdouts. A complete new-seed certification still requires a full scan of the private Aether-data lives ledger; the Actions token does not have that ledger.


## Remaining blockers before a fair competitiveness claim

Train core now includes risk-bounded beam search and checkpointed, state-validated plan execution for environments that supply an explicit transition model. The island adapter still relies on heuristic goal priorities, shortest-path navigation and a bounded depth-three bench planner; the generic planner is not yet integrated with a validated multi-day survival/world model. The safe experiment gate requires externally supplied risk scores; there is no learned hazard model. Cross-world RuleLibrary evidence is a replicated observed transition mapping, not a substitute for randomized causal identification. The new transfer workflow must complete and its official late-judge report must be inspected before claiming any transfer benefit. Finally, the earlier paired comparison showed large gaps to Aether (near −78.73 pp, far −51.69 pp, late −55.44 pp); none of the new infrastructure changes can be treated as closing those gaps until the unchanged judges demonstrate it.
