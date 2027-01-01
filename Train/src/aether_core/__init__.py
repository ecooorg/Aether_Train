"""Train: an independent, auditable learning agent research prototype."""
__version__ = "0.3.1"

from .agent import TrainAgent, AetherAgent
from .models import Observation, Action, Prediction, Evaluation
from .uncertainty import BeliefState, DistributionShiftDetector, OutcomeTracker

__all__ = ["TrainAgent", "AetherAgent", "Observation", "Action", "Prediction",
           "Evaluation", "BeliefState", "DistributionShiftDetector", "OutcomeTracker"]
