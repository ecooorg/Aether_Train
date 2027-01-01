from aether_core.uncertainty import BeliefState, DistributionShiftDetector, OutcomeTracker
from aether_core.agent import TrainAgent
from aether_core.models import Observation


def test_belief_state_tracks_partial_observations():
    belief = BeliefState()
    assert belief.most_likely("door") is None
    belief.observe("door", "closed")
    belief.observe("door", "closed")
    belief.observe("door", "open")
    assert belief.most_likely("door") == "closed"
    assert abs(sum(belief.distribution("door").values()) - 1) < 1e-9


def test_distribution_shift_detector_flags_new_distribution():
    detector = DistributionShiftDetector(window_size=30, threshold=.2, min_samples=10)
    detector.fit(["a"] * 50 + ["b"] * 50)
    for _ in range(10):
        result = detector.observe("c")
    assert result["shifted"] and result["score"] > .2


def test_outcome_tracker_abstains_without_reliable_evidence():
    tracker = OutcomeTracker()
    assert tracker.choose("s", ["a", "b"], min_lower_bound=.5) is None
    for _ in range(100):
        tracker.record("s", "a", True)
        tracker.record("s", "b", False)
    assert tracker.choose("s", ["a", "b"], min_lower_bound=.5) == "a"


def test_agent_exposes_abstention_and_source_evidence():
    agent = TrainAgent(seed=3)
    assert agent.act_with_abstention("state", ["left", "right"], .5) is None
    for _ in range(80):
        agent.learn("state", "left", 1, done=True, family="test")
        agent.learn("state", "right", -1, done=True, family="test")
    assert agent.act_with_abstention("state", ["left", "right"], .5) == "left"
    assert agent.semantic.source_report()["environment"]["observations"] == 160


def test_agent_shift_monitor_and_hierarchical_skill():
    agent = TrainAgent(seed=2)
    agent.fit_shift_reference("sensor:state", ["normal"] * 30, window_size=20,
                              threshold=.2, min_samples=5)
    for _ in range(5):
        agent.observe(Observation("sensor", "state", "anomaly"))
    assert agent.shift_report()["sensor:state"]["shifted"]
    for _ in range(5):
        agent.learn("s", "go", 1, done=True, family="chain")
    assert agent.act_hierarchical("s", ["go", "stop"], family="chain") == "go"
