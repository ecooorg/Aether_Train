# Architecture decisions
1. Evidence is separate from belief: prevents interpretation becoming ground truth.
2. No arbitrary self-modifying code in M0: separates research from code-execution risk.
3. Standard-library runtime: reproducibility and portability; neural models can be optional adapters.
4. Human-gated promotion: no benchmark result automatically replaces trusted baseline.
