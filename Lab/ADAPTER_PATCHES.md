# Lab adapter patches

The upstream world/judge snapshot is preserved in `SOURCE_SNAPSHOT.json`. One harness module is adapted so two independent contestants can be called by the same unchanged worlds:

- `Lab/upstream/island/run.py` is the byte-identical upstream runner.
- `Lab/island/run.py` adds the Train adapter to the contestant registry.
- The same runner resolves `aether` through the copied passport but imports its learner from `mizar_snapshot/island/`, the exact commit named by that passport.
- The upstream runner applied the `harm` intervention only to instances of its own `Explorer` class. The adapter generalises this dispatch to the `harm()` contestant protocol; Aether/Mizar still receives the same intervention through its existing method.

No world, physics, hidden-law generation, exam, or judge code is patched. CI checks the Git blob hashes of the unchanged world/judge files and the preserved upstream runner. The local runner changes only the contestant adapter/dispatch layer.
