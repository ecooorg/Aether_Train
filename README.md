# Aether_Train

Closed. Training material and records of three trials of networks made under an earlier development plan (closed on 2026-12-29).
None of these networks is part of the agent. What the project is after now: [Goals](https://github.com/ecooorg/Aether/blob/main/docs/GOALS.md), section 0.

| Trial | State |
| --- | --- |
| Outside adviser: fine-tuned Qwen2.5-Coder 0.5B (`finetune_qwen.py`, `checkpoint/`) | Stopped by the Owner on 2026-12-27; the model never enters the agent |
| Aether's own network (`mini/`, `checkpoint-mini/`) | Finished on 2026-12-29 after 8 rounds: 5 of 200 probe rows, dropped by its stop rule. Not part of the agent |
| Network for language 3 of the tournament (`net3/`, `checkpoint-net3/`) | Finished on 2026-12-29; as a proposer that claims less it did not pass. Not part of the agent |

Do not start a training run without the Owner's word.

**The weights of all three trials were removed on 2026-12-30 at the Owner's word** (none of the networks was part of the agent, and the
island has no task they were trained for). The records of the runs stay. What follows about resuming from stored weights is history;
the Owner holds a copy of the repository as it was.

## Files

- `aether_finetune.ipynb` — run on Kaggle or Colab with a GPU, Internet and the secret `GH_TOKEN`
  (fine-grained, this repository only, Contents read and write). `finetune.py` starts the own network.
- `data/pairs.jsonl.gz` — checked programs for training practice rows (translated from QSynt, Gauthier and Urban,
  GPL-3.0; sequences from OEIS, CC BY-SA 4.0). `data/open.jsonl.gz` — training rows without a program.
  `data/eval.jsonl.gz` — the first 500 rows of the development probe, never used for training.
  `data/probe_hashes.txt` — marks of probe sequences, to keep them out of generated material.
- `results/<run>/` — written by the notebook.

## Resuming after a dropped runtime

The notebook keeps `checkpoint/` (adapter every 20 minutes, results of finished
stages). Run all again and it continues from there. Delete `checkpoint/` to
start from the untrained model.

## Aether's own network (`mini/`)

A small network trained from nothing on programs the world runs, so that nothing depends on an outside model. Sizes:
`micro` (about 10 MiB), `mini` (about 50 MiB, default), `big` (about 165 MiB). The decoder can only write programs of the
language. Run `mini/aether_mini.ipynb` on a T4 (secret `GH_TOKEN`); it fetches the code, resumes from `checkpoint-mini/state.json`,
and writes loss and solved rows to `checkpoint-mini/metrics.json` while it runs. Tests: `pytest mini/test_mini.py` with the Lab on
`PYTHONPATH`. Seven CPU minutes of a 128-wide version solved 75 of 200 easy made rows (untrained: 33) and 0 of 100 real ones.

## Network for language 3 (`net3/`)

Sees 12 terms and writes a program of language 3 (`tournament/lang3.py` in the Lab). It learns from nothing: short programs listed by the
world, longer ones drawn and checked by the world, and its own right finds for practice sequences. No outside program is used, `data/pairs`
gives only its sequences. One card learns, the other searches with the newest weights. Kaggle notebook `econgo/aether-network-3` (private)
runs `net3/train3.py`; numbers go to `results/net3-*/` while it runs, weights and finds to `checkpoint-net3/`.

Exam: the 500 rows of `data/eval.jsonl.gz`, 256 tries a row, the shortest program that fits 12 terms is the answer, right when all 15
terms agree. Fixed on 2026-12-28 before the start:

| Right of 500 after the first nine hours | What follows |
| --- | --- |
| Known before: list of short programs alone | 14 right, 5 false |
| Fewer than 25 | Stopped; no more hours |
| 25 to 42, and practice finds grew by a tenth or more in the last two hours | The remaining hours of the week are used |
| 43 or more (the champion's share, 171 of 2,000) with at most a third of the answers false | Success: it joins the tournament as a participant |

Tests: `PYTHONPATH=<Lab> pytest net3/test_net3.py`.

**The network as a proposer that claims less** (`net3/claim3.py`; approved by the Owner on 2026-12-29, rule fixed before the run). The
same stored network, no training. It claims its shortest fitting program only within limits on its length and on how many of its
fitting programs continue the sequence the same way or otherwise. The limits are chosen on 4,000 practice rows that practice never
solved (most right claims with at most 15% false) and applied once to the 500 exam rows. It joins the tournament as a proposer only when
the exam gives at least 28 right (twice the list of short programs alone) with at most a fifth of the claims false.

