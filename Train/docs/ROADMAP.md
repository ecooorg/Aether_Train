# Roadmap — Train

## Release 0.3.7 — delivered prototype scope

The six original development tracks and the first M4/M5 prototypes are implemented in the standalone repository:

- **M0 Foundation:** typed observations/actions, episodic and semantic memory, world model, hypotheses, planner, self-model and preregistered experiments.
- **M1 Reliable learning:** hash-chained memory, checksummed atomic lineage snapshots, validated inheritance and multi-parent merge, source reliability, causal intervention reports.
- **M2 Generalisation and uncertainty:** replay/curriculum, procedural skills, categorical belief state, distribution-shift monitor, confidence-bound abstention, held-out synthetic task families and delayed-reward chain.
- **M3 Guarded self-improvement:** bounded numeric policy genomes, immutable candidate registry and ancestry, paired bootstrap evaluation, human-review-only promotion gate.
- **M4 Multi-agent prototype:** isolated specialist policies and memories, council voting/disagreement, validation-based specialist selection and held-out council benchmark.
- **M5 Read-only repository task:** AST-based analysis of supplied snapshots, path safety checks, syntax/security-pattern reports and allowlisted unified-diff review. No patch application or code execution.

### Release exit criteria — met
- Direct development on main; no new branch or PR created for this work.
- CI install, 37 tests, CLI status, core benchmark and council benchmark pass on Python 3.11 and 3.12.
- Benchmark outputs are retained as workflow artifacts.
- Memory/lineage, evaluation and safety limitations are documented.
- Train remains isolated in Aether_Train; no other Aether repository was modified.

## Research backlog — beyond this prototype release

These are not claims of completed capability and should be treated as future research:
- Broader stochastic delayed-reward, partial-observation and distribution-shift suites.
- Domain-specific specialist objectives and evidence of ensemble gains over a tuned individual.
- Live read-only repository connector and isolated patch/test sandbox.
- Active randomized intervention protocols and stronger causal identification.
- Bayesian contradiction resolution, schema migrations and richer multi-parent lineage conflict resolution.
- Multiple-comparison correction, candidate isolation, rollback and approval workflow.
- Independent replication and direct comparisons with incumbent Aether/Mizar on agreed real tasks.

Every research milestone requires a preregistered hypothesis, reproducible protocol, negative results and independent review. Passing the current synthetic suite is not evidence of general intelligence or superiority to Mizar.
