# Aether Cognitive Core 2.0
Independent research prototype in Aether_Train. Status: M0 foundation; not a trained or validated replacement for Mizar/Genesis/Reverse.

## Run
Python 3.11+, no runtime dependencies:
```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest
aether-core demo
```

## Cognitive loop
Observe → append evidence → update world model → maintain competing hypotheses → plan under uncertainty → predict → evaluate prediction → improve candidate → independent gate → human review.

Modules: episodic memory, semantic hypotheses, descriptive world model, risk-aware planner, calibrated self-model, preregistered experiment registry, conservative evolution gate.

No network, shell, browser or real-world action adapters. Candidate evolution cannot edit source code or deploy itself. This is an auditable architecture skeleton, not an AGI claim. See docs/.
