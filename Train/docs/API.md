# API reference

- `TrainAgent(seed=0, memory=None)`: creates a standalone agent.
- `observe(Observation)`: persists an observation and updates world/belief state.
- `act(state, actions, explore=True)`: Q-learning action selection.
- `act_with_abstention(state, actions, min_lower_bound=0.0)`: returns an action only when its empirical Wilson lower confidence bound meets the threshold; otherwise returns `None`.
- `learn(state, action, reward, next_state=None, next_actions=(), done=False, family="default")`: records evidence and updates learning components.
- `run_episode(environment, max_steps=100, family="default", explore=True)`: uses the environment protocol `reset()`, `actions`, and `step(action)`.
- `LineageStore.save(...)`, `inherit(...)`, `merge(parent_paths, ...)`: durable generation snapshots and multi-parent inheritance.
- `paired_evaluation(...)`: paired bootstrap lower confidence bounds for higher-is-better metrics.
- `CandidateRegistry.register(...)`: append-only registration of bounded numeric genomes; this does not execute or promote candidates.
- `BeliefState`, `DistributionShiftDetector`, `OutcomeTracker`: uncertainty primitives.
- `Specialist`, `MultiAgentCouncil`: isolated tabular specialists and transparent voting.
- `ReadOnlyWorkspace(files)`: static analysis of caller-supplied text files only; never executes or edits them.

The environment is responsible for action execution. Train has no built-in external tool access.
