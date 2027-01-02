# The experimenter: which experiment to make next

**Why.** After a law changes, Aether's agent Alcor errs because it made no new experiments, not because it thinks wrongly of what it knows ([Ideas](https://github.com/ecooorg/Aether/blob/main/docs/IDEAS.md), section 18).
The reader, a network of the Lab, says what an act would do. This network says what an act would *teach*.

**Is there room at all?** Asked before anything was trained (2.1.2027, on a processor, 16 made-up worlds of each kind, 60 acts in memory, then 8 experiments, each chosen out of 12 acts at hand).
Surprise of the reader about acts never seen, answered by the present law:

| Worlds | Before | By chance | Where the reader is least sure | Ceiling (looks at the answers) |
| --- | --- | --- | --- | --- |
| First island | 0.117 | 0.101 | 0.052 | 0.039 |
| First island, law changed | 0.183 | 0.145 | 0.108 | 0.047 |
| Grown island | 0.579 | 0.600 | 0.518 | 0.440 |
| Grown island, law changed | 0.493 | 0.480 | 0.460 | 0.370 |
| Drawn at random | 0.749 | 0.736 | 0.718 | 0.547 |
| Drawn at random, law changed | 0.929 | 0.887 | 0.878 | 0.650 |

So there is room, most of it after a changed law. The ceiling sees the questions of the exam and is out of reach; few worlds, so the numbers are rough.

## The rule, written before the first training (2.1.2027)

1. **Trial:** at most 2 hours of Kaggle's graphics cards. Two forms, one on each card: only what it says is taught; its reading is taught too.
2. **Exam:** `python -m school.experimenter --exam`, 128 new worlds of each of the three kinds, with the same and with a changed law, 8 experiments out of 12 acts each, seed 73.
   It passes if after a changed law (mean of the three kinds) the surprise left is **at most 0.9** of the better of "by chance" and "least sure",
   and in none of the six groups it is worse than "least sure" by more than one standard error.
3. If both forms pass, the one that leaves less surprise after a changed law goes on. Only then are up to 10 more hours spent.
4. If neither passes, the training ends here, and the hours go to the reader.
5. **In the agent:** its word becomes a sign that the program's own evolution may use in its formulas (`ask`, `again`, `want` in `island/pieces.py` of the Lab). Quick tests on used islands first,
   then the rule of generations, as for any candidate. Passing this exam lets nothing into the agent.

## What happened

The trial was started on Kaggle on 2.1.2027 (`econgo/aether-experimenter-trial`, private; `lessons/experimenter_trial.py`), 88 minutes of training for each form, then the exam.
