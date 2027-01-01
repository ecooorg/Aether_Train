# Architecture — Train 0.3.1

Train implements a small auditable cognitive loop, not a general intelligence.

## Components
- **Episodic memory:** append-only JSONL with SHA-256 hash chain; writes are flushed before in-memory success. Detects edits, but is not encryption or authentication.
- **Semantic memory:** hypotheses are separate from observations; evidence IDs are deduplicated and source reliability uses a Beta-smoothed estimate.
- **World and belief models:** descriptive observation aggregation and categorical beliefs for partial observations; neither performs full POMDP inference.
- **Hypothesis engine:** competing explanations use a Laplace-smoothed support ratio, a heuristic rather than a Bayesian posterior. Duplicate evidence IDs are ignored.
- **Planner:** transparent expected value + information gain − risk − cost.
- **Learning:** tabular Q-learning, bounded replay, curriculum, empirical action outcome tracking and a Wilson-bound abstention interface.
- **Shift detector:** categorical Jensen-Shannon divergence against a reference window; thresholding is a diagnostic, not an automatic reset.
- **Causal evidence:** intervention counts are grouped by task and action, with Wilson intervals and a least-tested-action suggestion. Causal interpretation requires randomized assignment by the environment.
- **Self-model and experiments:** Brier score, accuracy, calibration gap and preregistration before outcomes.
- **Evolution and lineage:** bounded numeric genomes, hash-chained candidate registry, paired bootstrap comparison, checksummed atomic snapshots and multi-parent merge. Promotion is human-review-only.
- **Multi-agent council:** isolated specialist Q-tables and memories with transparent voting, agreement and dissent. Specialists currently share the same learning algorithm; focus labels are metadata, not proven expertise.
- **Repository task:** read-only analysis of a supplied text snapshot; no filesystem traversal, code execution or repository modification.

## Non-negotiable boundaries
No agent-written evaluator, hidden test access, automatic deployment, arbitrary code execution or external action adapter. Candidate generation and evaluation remain separate. Human approval is required for policy promotion and external actions.
