# Train — standalone learning agent

Train is an independent, auditable research agent. It learns from environment feedback, maintains hash-chained episodic memory, tracks hypotheses and skills, and supports guarded numeric policy research.

## Install and run

```bash
cd Train
python -m pip install -e ".[dev]"
pytest
train-agent demo
train-agent status
train-agent benchmark --episodes 300 --seeds 20
```

## Safety and scope

The environment owns action execution. Train does not execute arbitrary tools or mutate its source code. Policy evolution is numeric and bounded; candidate promotion is advisory and requires independent evaluation and human review. Benchmark results are synthetic and do not establish general intelligence or superiority to another agent.

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/SAFETY.md](docs/SAFETY.md).
