# Train — Independent Aether Agent

Train is an isolated research agent in this repository. It has persistent episodic memory, policy learning, replay, curriculum scheduling, intervention logging, procedural skills, explicit lineage transfer, counterfactual action-value comparison, metacognitive calibration and a seeded benchmark.

Python 3.11+, no runtime dependencies:
```bash
cd Train
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
train-agent demo
train-agent benchmark --episodes 300 --seeds 20
```

Train is not yet a validated Mizar successor. The benchmark is intentionally narrow and uses a random baseline; see docs/BENCHMARKS.md. No external tools or real-world actions are enabled. Promotion requires independent evidence and human review.
