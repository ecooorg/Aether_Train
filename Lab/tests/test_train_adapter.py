import hashlib
import json
from pathlib import Path

from island import run, far_run, late_run
from island.physics import Thing
from island.train_adapter import TrainIsland, TransitionInducer
from mizar_snapshot.island.ideas import Ideas as PassportAetherIdeas


def test_transition_inducer_generalises_a_stable_feature_rule():
    model = TransitionInducer()
    model.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),))
    model.record("wet", (Thing(1, 2, 0),), (Thing(1, 2, 6),))
    predicted, confidence = model.predict("wet", (Thing(4, 3, 0),))
    assert predicted == (Thing(4, 3, 6),)
    assert confidence > 0.9
    model.record("strike", (Thing(2, 1, 0), Thing(3, 2, 1)),
                 (Thing(2, 1, 0), Thing(3, 2, 1)))
    unchanged, confidence = model.predict("strike", (Thing(2, 1, 0), Thing(3, 2, 1)))
    assert unchanged == (Thing(2, 1, 0), Thing(3, 2, 1))
    assert confidence > 0.9


def test_train_adapter_uses_the_expected_agent_contract():
    agent = TrainIsland(7)
    senses = run.w.Island(7).senses()
    assert "smelt" not in agent.acts and "ripen" not in agent.acts
    action = agent.act(senses)
    assert isinstance(action, tuple)
    assert action[0] in {"move", "take", "put", "plant", "strike", "combine",
                         "heat", "wet", "eat", "drink", "rest"}
    assert 0 <= agent.forecast((Thing(0, 0, 0),) * 5, Thing(1, 1, 1)) <= 1
    saved = agent.keep()
    before = len(agent.core.episodic.records())
    agent.restore(saved)
    assert len(agent.core.episodic.records()) == before
    previous_state, selected_action = agent.previous_state, agent.last_action
    agent.act(senses | {"offers": (("smelt", "held"),), "kiln": True})
    assert "smelt" in agent.acts
    assert (agent.core.learner.key(previous_state), selected_action) in agent.core.learner.q


def test_train_adapter_runs_on_all_three_frozen_world_types():
    near = run.life("learner", 101001, days=1, learner="train")
    assert near["arm"] == "learner" and 1 in near["exams"]
    far = far_run.life("learner", 101002, days=1, learner="train")
    assert far["island"] == "far" and 1 in far["exams"]
    late = late_run.life("learner", 101003, days=1, learner="train")
    assert late["island"] == "late" and 1 in late["exams"]


def test_aether_resolves_to_the_exact_passport_pinned_generation():
    assert run.AETHER_LEARNER.startswith("ideas.")
    factory = run.raised_by(run.AETHER_LEARNER)
    agent = factory(17, memory=True, noise_guard=True, goals="own", rote=False)
    assert isinstance(agent, PassportAetherIdeas)
    assert type(agent).__module__ == "mizar_snapshot.island.ideas"


def _git_blob_sha(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + bytes([0]) + data).hexdigest()


def test_upstream_world_and_judges_are_byte_identical_to_pinned_snapshot():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "SOURCE_SNAPSHOT.json").read_text())
    expected = {row["path"]: row["blob"] for row in manifest["files"]}
    critical = [
        "island/judge.py", "island/far_judge.py", "island/late_judge.py",
        "island/world.py", "island/physics.py", "island/far_world.py", "island/far_laws.py",
        "island/late_world.py", "island/late_laws.py", "island/bench.py",
        "island/far_exam.py", "island/late_exam.py",
    ]
    for rel in critical:
        assert _git_blob_sha((root / rel).read_bytes()) == expected[rel], rel


def test_mizar_agent_snapshot_matches_passport_commit_inventory():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "MIZAR_SNAPSHOT.json").read_text())
    expected = {row["path"]: row["blob"] for row in manifest["files"]}
    for rel in ("island/ideas.py", "island/second.py", "island/third.py", "island/bench.py"):
        data = (root / "mizar_snapshot" / rel).read_bytes()
        assert _git_blob_sha(data) == expected[rel], rel
