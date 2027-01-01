# Development status — Train 0.3

Train remains a standalone research agent. It is not connected to other Aether repositories and does not autonomously deploy code or execute external actions.

## Completed in this iteration

1. **Persistent memory and inheritance:** hash-chained append-only memory now persists before mutating in-memory state, rejects malformed/blank records, and validates record shape. Generation snapshots use checksums and atomic replacement; inheritance validates the snapshot before importing policy, skills and episodes. Legacy v1 snapshots remain readable.
2. **Causal evidence:** action outcomes are tracked by task group and overall, with Wilson 95% intervals. This supports randomized intervention reporting when the environment randomizes assignment; it is not causal discovery and observational action rates are not causal effects.
3. **Hypotheses and experiments:** observed reward patterns now update evidence-linked hypotheses and semantic memory. These are explicitly associational. Experiment preregistration remains enforced before outcomes.
4. **Policy evolution:** candidate numeric genomes can be recorded in an append-only, hash-chained registry with parent/generation checks. Paired bootstrap evaluation provides confidence bounds; the promotion gate remains advisory and requires independent evidence, sample size >=30, and positive lower bounds for task success, calibration and safety. No automatic promotion or executable source mutation.
5. **Independent benchmark:** four seeded rule families (parity, modulo-3, modulo-5 and threshold), fresh held-out observations, random and training-majority baselines, plus paired bootstrap lower confidence bound. This remains a narrow synthetic benchmark.
6. **Integrated learning loop:** transitions now update episodic/world memory, Q-learning/replay, curriculum, grouped intervention records, procedural skill evidence, and reward-pattern hypotheses. Episodes support an explicit exploration switch.

## Still outside the evidence

The synthetic tasks share a simple categorical rule structure and do not establish transfer to arbitrary environments, long-horizon reasoning, language competence, causal discovery, or superiority to Mizar. Candidate registration is not candidate execution. Human review is required before any policy change is adopted.

## Required next research steps

- Add environment families with delayed rewards, partial observability and distribution shift.
- Add source reliability and contradiction-aware semantic memory.
- Add multi-parent lineage merge and explicit schema migration tooling.
- Evaluate on paired, preregistered tasks against tuned tabular and incumbent baselines, with independent replication.
- Build isolated candidate execution only after a threat model and resource limits are specified.
