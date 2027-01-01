# Benchmark protocol — Train 0.3

Run `train-agent benchmark --episodes 300 --seeds 20`. Four hidden action-mapping families are evaluated: parity, modulo-three, modulo-five and threshold. Each seed trains one agent on reward feedback and evaluates on fresh held-out observations while retaining the hidden mapping for that task instance. Random-legal-action and training-majority baselines are reported. A paired bootstrap 95% lower bound for Train minus random is included.

The test is intentionally transparent and reproducible. It does not compare with Mizar, Theorist, expert systems, tuned tabular learners or language models. The task labels expose reusable categories, mappings are stationary within each seed, and all families are synthetic. The majority baseline is computed from training actions and is not a tuned incumbent. Results cannot establish broad generalisation or general intelligence.

Before making a successor claim: freeze code and protocol; preregister seeds, metrics and exclusions; add delayed-reward and distribution-shift tasks; compare against tuned baselines and incumbent agents; report paired confidence intervals, subgroup failures and independent replication.
