# Benchmark protocol — Train 0.3.6

Run `train-agent benchmark --episodes 300 --seeds 20`. Each seed trains one Train agent and a tabular Q-learning ablation across four hidden action-mapping families: parity, modulo-three, modulo-five and threshold. Each family has 300 training episodes and 100 held-out evaluation observations. Both learners see the same training observations and reward mapping; Train additionally uses replay updates, while the ablation performs direct Q updates without replay.

Baselines are random legal action, training-action-majority, and tabular Q-learning without replay. A separate six-step delayed-reward chain task compares Train's replay loop with the no-replay tabular learner. Evaluation reuses each hidden rule mapping but draws fresh observations; it is held out from feedback, not a new task distribution. Paired 95% bootstrap lower bounds resample seed-level clusters, not individual observations, to avoid treating correlated observations sharing one hidden mapping as independent. With 20 seeds, inferential sample size is 20 clusters, even though there are 8,000 rule-task evaluation observations and 1,000 delayed-chain evaluation episodes.

## Recorded CI result

Run on commit `7de7d86752115e8d1f9f508b6ad2bf444e853446`, on Python 3.11 and 3.12:

| Measure | Result |
|---|---:|
| Rule-task Train accuracy | 100.00% (8,000 / 8,000) |
| Random legal-action baseline | 33.45% |
| Training-action-majority baseline | 62.06% |
| Tabular Q without replay | 100.00% |
| Train minus random, seed-cluster bootstrap lower 95% bound | +65.575 percentage points |
| Train minus no-replay, lower 95% bound | 0.00 pp |
| Delayed-chain Train accuracy | 100.00% (1,000 / 1,000) |
| Delayed-chain no-replay accuracy | 100.00% |
| Delayed-chain Train minus no-replay, lower 95% bound | 0.00 pp |

Interpretation: Train clearly learns these stable synthetic mappings better than random choice, but the same results are achieved by plain tabular Q-learning without replay. The deterministic chain also shows no replay advantage at this training budget. These runs do **not** demonstrate that Train's broader cognitive architecture outperforms a simpler learner.

This benchmark is intentionally transparent and narrow. Rule families share categorical structure and stationary mappings; the chain task is deterministic. It measures a tabular learner on these synthetic tasks, not broad cognition. It does not compare with Mizar, Theorist, expert systems, tuned tabular learners or language models. It cannot establish broad generalisation or general intelligence.

Before making a successor claim: freeze code and protocol; preregister seeds, metrics and exclusions; add genuinely different partially observable and stochastic distribution-shift tasks; compare against tuned baselines and incumbent agents; report seed-cluster confidence intervals, subgroup failures and independent replication.
