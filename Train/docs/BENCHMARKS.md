# Benchmark protocol

Run `train-agent benchmark --episodes 300 --seeds 20`. Each seed defines hidden action mappings for parity and modulo-three contexts. Train learns from reward feedback; evaluation uses fresh held-out observations without feedback. Baseline chooses uniformly from the same legal actions. Output reports accuracy, absolute gain, successes and trial count.

This is a narrow algorithmic learning test. Context labels expose reusable features; the random baseline is weak; the hidden mapping is stable within a seed. It does not compare with Mizar, Theorist, expert systems or language models, and cannot establish general intelligence.

Before making a successor claim: freeze code and protocol, pre-register seeds and metrics, add unrelated task families, compare random/majority/tuned tabular/incumbent agents, report paired confidence intervals, subgroup failures and independent replication.
