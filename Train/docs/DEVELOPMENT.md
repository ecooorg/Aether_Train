# Development status — Train 0.3.7

Train remains a standalone research agent. It is not connected to other Aether repositories and does not autonomously deploy code or execute external actions.

## Implemented capabilities

1. **Persistent memory and inheritance:** hash-chained append-only episodes persist before in-memory mutation and reject malformed/blank records. Generation snapshots are checksummed and atomically replaced. Inheritance validates complete snapshots; multi-parent merge averages shared numeric policy values, merges compatible skill evidence, deduplicates episodes, and reports incompatible skill definitions. Legacy v1 snapshots remain readable.
2. **Source reliability and semantic evidence:** semantic memory tracks Beta-smoothed source reliability with evidence-ID deduplication. Reward-pattern hypotheses link to episodic evidence; they remain associational, not causal claims.
3. **Causal evidence:** action outcomes are tracked by task group and overall, with Wilson 95% intervals and a least-tested-action suggestion. Causal interpretation requires randomized assignment by the environment.
4. **Hypotheses and experiments:** competing evidence-linked hypotheses, preregistration before outcomes, and transparent counterfactual action-value estimates.
5. **Policy evolution:** numeric genomes are range-checked and recorded in an append-only hash-chain registry with ancestry. Paired bootstrap evaluation supplies confidence bounds. The promotion gate is advisory only and requires independent evidence, sample size >=30, and positive lower bounds for task success, calibration and safety. No automatic promotion or executable source mutation.
6. **Generalisation and uncertainty:** four synthetic rule families, held-out observations, random, training-action-majority and no-replay tabular baselines, seed-cluster paired confidence intervals, a delayed-reward chain task, categorical belief tracking, Jensen-Shannon distribution-shift detection and Wilson-bound abstention.
7. **Integrated learning loop:** transitions update episodic/world/belief memory, Q-learning/replay, curriculum, grouped intervention records, skills, source reliability and reward-pattern hypotheses. Episodes support exploration control, hierarchical skill reuse and state-dependent next-action sets.
8. **Multi-agent prototype:** specialists have separate policy tables and episodic stores; the council reports majority choice, agreement and dissent. A separate benchmark selects one specialist using validation data and compares the council with that selected specialist on held-out test data. Specialists still share the same tabular algorithm and are not domain-trained experts.
9. **Read-only repository task:** static AST analysis detects syntax errors, import structure, TODO markers and selected dynamic/process execution patterns. Unified diffs can be reviewed against an allowlist without applying changes or executing code. Input is a caller-supplied text snapshot, not a live repository.

## Validation result and limitations

CI passed on Python 3.11 and 3.12, including all tests, CLI status and the core benchmark. On the recorded 20-seed run, Train achieved 100% on 8,000 rule trials versus 33.45% random and 62.06% training-action-majority. However, plain tabular Q-learning without replay also achieved 100%; both Train and no-replay achieved 100% on the deterministic delayed chain. The confidence lower bound for Train's gain over no-replay was zero in both tasks. Therefore the benchmark does not show an advantage from replay or the broader cognitive architecture.

The synthetic tasks do not establish transfer to arbitrary environments, long-horizon reasoning, language competence, causal discovery, or superiority to Mizar. The belief and shift components are lightweight statistical primitives, not a full POMDP solver. Multi-parent merge uses simple policy averaging; incompatible skills are reported rather than reconciled. Candidate registration is not candidate execution. The council benchmark is a first ensemble evaluation; it does not establish that a council outperforms a well-tuned single agent. Human review is required before any policy change is adopted.

Remaining research: broader stochastic delayed-reward and distribution-shift environment suites; domain-specific specialist training; isolated sandbox patch evaluation; active randomized intervention protocols; stronger Bayesian semantic models; multiple-comparison correction; sandboxed candidate execution after a threat model; and independently replicated real-task comparisons.
