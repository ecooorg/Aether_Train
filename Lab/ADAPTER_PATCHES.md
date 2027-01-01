# Lab adapter patches

The upstream world/judge snapshot is preserved in `SOURCE_SNAPSHOT.json`. One harness module is adapted so two independent contestants can be called by the same unchanged worlds:

- `Lab/upstream/island/run.py` is the byte-identical upstream runner.
- `Lab/island/run.py` registers Train, dispatches the passport learner string to the exact Mizar code snapshot, and invokes the `harm()` protocol for any contestant that implements it. The upstream runner applied harm only to its own `Explorer` class; Mizar still receives the same intervention through its existing method.
- `Lab/island/train_adapter.py` implements the contestant contract using TrainAgent's Q-learning/replay/memory and a transition inducer learned only from observed island outcomes. It does not inherit Aether's Explorer or Model implementation.

## Judge controls

- `aimless`: Train uses random frontier movement instead of goal-directed frontier selection.
- `rote`: Train's exam model uses exact previously observed input tuples only; it does not generalise to unseen tuples.
- `forgetful`: Train clears its learned policy, transition evidence, map and pending delayed causes at each new day.
- `harm`: the shared runner calls Train's `harm()` method, which corrupts learned outcomes and clears its Q policy.
- `unkept`: the upstream runner skips keep/restore, so the agent cannot roll back to a saved state after harmful change.

One upstream asymmetry is preserved rather than hidden: the passport-pinned Mizar code accepts the `memory=False` constructor flag but does not currently consume it in its Explorer implementation. Train implements an actual daily reset for that flag. Thus the forgetful control is agent-relative; interpret the memory mark alongside the raw arm results rather than as a perfectly identical intervention.

No world, physics, hidden-law generation, exam, or judge code is patched. CI checks the Git blob hashes of unchanged world/judge files and the preserved upstream runner. The local runner changes only the contestant adapter/dispatch layer.
