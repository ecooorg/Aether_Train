# API
- AetherAgent.observe(Observation): append evidence and update world model.
- AetherAgent.decide(list[Action]): select a supplied safe action; does not execute.
- AetherAgent.predict(Action, outcome, confidence): create prediction.
- AetherAgent.learn_prediction(Prediction, correct): update calibration.
- EpisodicMemory.verify(): validate sequence, links and digests.
- HypothesisEngine.propose/assess/rank: manage evidence-linked explanations.
- ExperimentEngine.design/preregister/record: preregistered experiment lifecycle.
- EvolutionEngine.evaluate(Evaluation): recommendation for human review only.
Experimental API; breaking changes expected before 1.0.
