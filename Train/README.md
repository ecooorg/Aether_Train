# Train — standalone learning agent

Train is an independent, auditable research agent. It learns from environment feedback, maintains hash-chained episodic memory, tracks hypotheses and skills, supports preregistered risk-gated experiments, and provides risk-bounded beam search with checkpointed plan execution. Portable skills require replicated evidence and explicit promotion.

## Install and run

```bash
cd Train
python -m pip install -e ".[dev]"
pytest
train-agent demo
train-agent status
train-agent benchmark --episodes 300 --seeds 20
train-agent council-benchmark --episodes 300 --seeds 20 --specialists 3
```

## Safety and scope

The environment owns action execution. Train does not execute arbitrary tools or mutate its source code. Policy evolution is numeric and bounded; candidate promotion is advisory and requires independent evaluation and human review. Repository analysis operates on supplied text snapshots and only produces read-only reports/diffs. Benchmark results are synthetic and do not establish general intelligence or superiority to another agent.

See [docs/RESEARCH_NEXT.md](docs/RESEARCH_NEXT.md) for the current research cycle and checkpoint API.\n\nSee [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/SAFETY.md](docs/SAFETY.md).
