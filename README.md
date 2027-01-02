# Aether_Train: the school of Aether

Here the small networks of [Aether](https://github.com/ecooorg/Aether) are taught: lessons, the code of training, and a record of what every trained network was worth.
Training runs on the graphics cards of Kaggle (30 hours a week). Nothing of the agent's life runs here.

| Where | What |
| --- | --- |
| `lessons/` | What is run on Kaggle, as it was run |
| `school/` | Lessons and training. Made-up worlds and the reader come from [Aether_Lab](https://github.com/ecooorg/Aether_Lab), `island/reader_*.py` |
| `records/` | One file for each network: the rule written **before** its training, the hours spent, what was measured, the verdict |
| `tests/` | Checks without a graphics card |

## Rules

1. The rule by which a network passes or falls is written into `records/` before its training starts.
2. A short trial comes first. The long training is started only if the trial passed.
3. The laws of the islands on which Aether is judged are never in a lesson. The judge, its bars and its unseen islands stay in Aether_Lab, out of reach of the training.
4. A network enters the agent only as any other candidate does: through the rule of generations of the Lab.
5. What is taught here by the assistant counts as outside work, not as the agent's own improvement. That changes when the agent chooses its lessons itself.
6. No secrets, and nothing from private stores: this repository is public.

## What was here before

The agent **Train**, built by the author of an outside audit and finished by him on 2 January 2027, and the records of three closed trials of networks of December 2026.
The Owner decided on 2 January 2027 to clear them away. Everything stands unchanged in the history:
[the last state with them](https://github.com/ecooorg/Aether_Train/tree/7c59d908a12c50867063b487c51209c39b2ad699).
What was learned from Train: [Ideas of Aether, section 19](https://github.com/ecooorg/Aether/blob/main/docs/IDEAS.md).
