# Benchmark protocol — Train 0.3.3

Run `train-agent benchmark --episodes 300 --seeds 20`. Each seed trains one Train agent and a tabular Q-learning ablation across four hidden action-mapping families: parity, modulo-three, modulo-five and threshold. Each family has 300 training episodes and 100 held-out evaluation observations. Both learners see the same training observations and reward mapping; Train additionally uses its replay updates, while the ablation performs direct Q updates without replay.

Baselines are random legal action, training-action-majority, and tabular Q-learning without replay. Evaluation reuses each hidden mapping but draws fresh observations; it is held out from feedback, not a new task distribution. Paired 95% bootstrap lower bounds resample seed-level clusters, not individual observations, to avoid treating correlated observations sharing one hidden mapping as independent. With 20 seeds, inferential sample size is 20 clusters, even though there are 8,000 evaluation observations.

This benchmark is intentionally transparent and narrow. Task families share categorical rule structure and stationary mappings; it measures a tabular agent's ability to learn these tasks, not broad cognition. It does not compare with Mizar, Theorist, expert systems, tuned tabular learners or language models. It cannot establish broad generalisation or general intelligence.

Before making a successor claim: freeze code and protocol; preregister seeds, metrics and exclusions; add genuinely different delayed-reward and distribution-shift tasks; compare against tuned baselines and incumbent agents; report seed-cluster confidence intervals, subgroup failures and independent replication.
