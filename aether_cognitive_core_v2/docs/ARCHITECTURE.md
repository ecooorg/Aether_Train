# Architecture
M0 implements a small auditable cognitive loop, not a general intelligence.

## Components
- Episodic memory: append-only JSONL with SHA-256 hash chain. Detects edits; not encryption/authentication.
- Semantic memory: hypotheses are separate from observations; provenance is explicit.
- World model: descriptive aggregation; no automatic causal inference.
- Hypothesis engine: competing explanations scored with Laplace-smoothed support ratio, a heuristic rather than Bayesian posterior.
- Planner: transparent expected value + information gain − risk − cost.
- Self-model: Brier score, accuracy and calibration gap.
- Experiment engine: preregistration required before outcomes.
- Evolution gate: rejects missing metrics, negative effects, weak lower bounds and non-independent evidence; human review only.

## Non-negotiable boundaries
No agent-written evaluator, hidden test access, automatic deployment, arbitrary code execution or external action in M0. Candidate generation and evaluation must remain separate.
