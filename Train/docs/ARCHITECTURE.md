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
- **Self-model:** Brier score, accuracy and calibration gap.
- **Experiment engine:** preregistration required before outcomes.
- **Evolution:** numeric policy genomes, hash-chained candidate registry, paired bootstrap comparison and human-review-only promotion gate.
- **Lineage:** checksummed atomic snapshots; multi-parent policy averaging, compatible-skill aggregation and deduplicated episodic evidence.

## Non-negotiable boundaries
No agent-written evaluator, hidden test access, automatic deployment, arbitrary code execution or external action adapter. Candidate generation and evaluation remain separate. Human approval is required for policy promotion and external actions.
