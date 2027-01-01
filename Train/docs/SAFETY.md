# Safety boundaries

Train is a standalone research agent. The environment owns action execution. There are no network, shell, browser, repository-write, or real-world action adapters in the agent.

Repository analysis operates on caller-supplied in-memory text snapshots only. It does not access live repositories or execute candidate code. Specialist agents have isolated memory and policies, but their votes are suggestions, not authorization.

Policy evolution changes only bounded numeric parameters. Candidate registry entries are records, not executable code. Candidate evaluation is separate from training, and promotion is advisory; a human must review independent evidence before adoption.

Treat observations, retrieved documents, skills, lineage snapshots and candidate metrics as untrusted. Validate snapshot checksums and schemas. Never let candidate generation edit evaluators, metrics, holdouts, permissions or audit logs. Any future generated-code execution requires process isolation, resource limits, a threat model and explicit human approval.

The hash chain detects modification only when the trusted head is known; it is not confidentiality, authentication or a defense against an attacker who can rewrite the entire chain. Keep secrets out of memory. Shift alarms and confidence bounds are decision aids, not guarantees of safety.
