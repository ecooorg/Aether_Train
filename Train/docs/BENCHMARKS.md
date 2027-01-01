# Benchmark protocol — Train 0.3.2

Run `train-agent benchmark --episodes 300 --seeds 20`. Each seed trains one agent across four hidden action-mapping families: parity, modulo-three, modulo-five and threshold. Each family has 300 training episodes and 100 held-out evaluation observations. Evaluation reuses the hidden mapping but draws fresh observations; it is held out from feedback, not a new task distribution.

Reported baselines are random legal action and the most common action selected by the agent during training (a training-action-majority baseline, not a tuned incumbent). The paired 95% bootstrap lower bound resamples seed-level clusters, not individual observations, to avoid treating correlated observations sharing one hidden mapping as independent. With 20 seeds, the inferential sample size is 20 clusters, even though there are 8,000 evaluation observations.

This benchmark is intentionally transparent and narrow. Task families share categorical rule structure, mappings are stationary within each seed, and all tasks are synthetic. It does not compare with Mizar, Theorist, expert systems, tuned tabular learners or language models. It cannot establish broad generalisation or general intelligence.

Before making a successor claim: freeze code and protocol; preregister seeds, metrics and exclusions; add genuinely different delayed-reward and distribution-shift tasks; compare against tuned baselines and incumbent agents; report seed-cluster confidence intervals, subgroup failures and independent replication.
