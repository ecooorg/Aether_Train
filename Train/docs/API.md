# API reference

- `TrainAgent(seed=0, memory=None)`: creates a standalone agent.
- `observe(Observation)`: persists an observation and updates world/belief state.
- `act(state, actions, explore=True)`: Q-learning action selection.
- `act_with_abstention(state, actions, min_lower_bound=0.0)`: returns an action only when its empirical Wilson lower confidence bound meets the threshold; otherwise returns `None`.
- `act_hierarchical(state, actions, family="default", min_attempts=3, min_success=0.7)`: uses a reliable matching skill or falls back to Q-learning.
- `learn(state, action, reward, next_state=None, next_actions=(), done=False, family="default")`: records evidence and updates learning components.
- `run_episode(environment, max_steps=100, family="default", explore=True, hierarchical=False)`: uses the environment protocol `reset()`, `actions`, and `step(action)`; it reads the next action set after each transition.
- `status()`: reports completed episodes separately from episodic memory record count.
- `fit_shift_reference(key, values, ...)`, `shift_report()`: fit and inspect categorical distribution-shift monitors.
- `recommend_intervention(actions, family="default")`: suggests the least-tested action for further study; randomization remains the environment's responsibility.
- `LineageStore.save(...)`, `inherit(...)`, `merge(parent_paths, ...)`: durable generation snapshots and multi-parent inheritance.
- `paired_evaluation(...)`: paired bootstrap lower confidence bounds for higher-is-better metrics.
- `CandidateRegistry.register(...)`: append-only registration of bounded numeric genomes; this does not execute or promote candidates.
- `BeliefState`, `DistributionShiftDetector`, `OutcomeTracker`: uncertainty primitives.
- `Specialist`, `MultiAgentCouncil`: isolated tabular specialists and transparent voting.
- `ReadOnlyWorkspace(files)`: static AST-based analysis of caller-supplied text files and unified-diff review of candidate changes. It never executes or edits them.

CLI: `train-agent benchmark` runs the core and delayed-reward ablations; `train-agent council-benchmark` selects a specialist on validation data and compares the council with that specialist on a separate held-out test set.

The environment is responsible for action execution. Train has no built-in external tool access.
