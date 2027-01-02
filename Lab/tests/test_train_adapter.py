import hashlib
import json
import random

import pytest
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


def test_rote_control_does_not_generalise_unseen_inputs():
    model = TransitionInducer()
    model.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),))
    model.record("wet", (Thing(1, 2, 0),), (Thing(1, 2, 6),))
    learner = TrainIsland(4)
    rote = TrainIsland(4, rote=True)
    learner.inducer = model
    rote.inducer = model
    unseen = Thing(4, 3, 0)
    assert learner._apply("wet", unseen)[0] == Thing(4, 3, 6)
    assert rote._apply("wet", unseen)[0] == unseen


def test_aimless_control_uses_random_exploration_instead_of_frontier_navigation():
    senses = {"at": (8, 8), "bag": [None] * 5, "seen": {}, "strength": 100,
              "offers": (), "night": False, "heat": False, "water": False,
              "kiln": False, "day": 1, "warmth": "warm"}
    differs = False
    for seed in range(12):
        purposeful = TrainIsland(seed, goals="own")._candidates(senses)
        aimless = TrainIsland(seed, goals="chance")._candidates(senses)
        if purposeful != aimless:
            differs = True
            break
    assert differs


def test_harm_hook_and_exam_attempt_are_deterministic():
    agent = TrainIsland(12)
    agent.core.learner.q[("state", "action")] = 1.0
    agent.harm(random.Random(12))
    assert ("state", "action") not in agent.core.learner.q
    assert all(value == 0.0 for value in agent.core.learner.q.values())
    things = (Thing(0, 0, 0),) * 5
    first = agent.attempt(things, Thing(1, 1, 1), 3)
    second = agent.attempt(things, Thing(1, 1, 1), 3)
    assert first == second


def test_runner_applies_harm_to_any_contestant_with_a_harm_hook():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "island" / "run.py").read_text()
    assert 'hasattr(agent, "harm")' in source
    assert 'isinstance(agent, Explorer)' not in source


def test_upstream_runner_copy_is_byte_identical():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "SOURCE_SNAPSHOT.json").read_text())
    expected = {row["path"]: row["blob"] for row in manifest["files"]}
    original = (root / "upstream" / "island" / "run.py").read_bytes()
    assert _git_blob_sha(original) == expected["island/run.py"]


def test_forgetful_arm_resets_train_learning_and_world_memory_each_day():
    agent = TrainIsland(19, memory=False)
    senses = run.w.Island(19).senses()
    agent.act(senses)
    agent.core.learner.q[("state", "action")] = 1.0
    agent.inducer.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),))
    agent.visited.add((1, 1))
    agent.act(senses | {"day": 2, "step": senses["step"] + 1})
    assert ("state", "action") not in agent.core.learner.q
    assert all(value == 0.0 for value in agent.core.learner.q.values())
    assert not agent.inducer.samples
    # Forgetful control retains navigation history; only learned models are reset.
    assert (1, 1) in agent.visited
    assert "smelt" not in agent.acts


def test_island_adapter_uses_only_replicated_legal_transferable_skill():
    from aether_core.skills import SkillLibrary

    senses = run.w.Island(7).senses()
    source_agent = TrainIsland(7)
    state = source_agent._flat_state(senses)
    action = source_agent._candidates(senses)[0]
    library = SkillLibrary()
    for index in range(6):
        library.record("portable-opening", {"state": state}, action,
                       {"reward": 1.0}, True, f"proof-{index}",
                       evidence_domain="source-a" if index < 3 else "source-b")
    assert library.promote("portable-opening", min_attempts=5)["promoted"]

    target = TrainIsland(8, transfer_skills=library)
    assert target.act(senses) == action


def test_cross_seed_skill_evidence_is_promoted_and_reused_only_when_legal():
    from aether_core.skills import SkillLibrary

    library = SkillLibrary()
    senses = run.w.Island(41).senses() | {
        "bag": [Thing(0, 0, 0), None, None, None],
        "water": True,
        "heat": True,
    }
    source = TrainIsland(41, transfer_skills=library)
    action = ("wet", 0)
    assert action in source._candidates(senses)
    for step in range(1, 6):
        source._record_transfer_evidence(action, 1.0, senses | {"step": step})
    skill = next(iter(library.skills.values()))
    assert skill.scope == "local"
    assert len(skill.evidence_domains) == 1

    second = TrainIsland(42, transfer_skills=library, transfer_domain="near")
    for step in range(1, 6):
        second._record_transfer_evidence(action, 1.0, senses | {"step": step})
    skill = next(iter(library.skills.values()))
    assert skill.scope == "local"  # another seed in the same world is not cross-world evidence
    assert skill.attempts == 10
    assert len(skill.evidence_domains) == 1

    third = TrainIsland(41, transfer_skills=library, transfer_domain="far")
    for step in range(1, 6):
        third._record_transfer_evidence(action, 1.0, senses | {"step": step})
    skill = next(iter(library.skills.values()))
    assert skill.scope == "global"
    assert skill.attempts == 15
    assert len(skill.evidence_domains) == 2

    target = TrainIsland(44, transfer_skills=library, transfer_domain="late")
    assert target.act(senses) == action

    # A context mismatch must not force the transferred action.
    mismatched = senses | {"night": not senses["night"]}
    mismatch_target = TrainIsland(45, transfer_skills=library, transfer_domain="late")
    candidates = mismatch_target._candidates(mismatched)
    alternatives = [candidate for candidate in candidates if candidate != action]
    if action in candidates and alternatives:
        state = mismatch_target._flat_state(mismatched)
        mismatch_target.core.learner.q[(mismatch_target.core.learner.key(state), alternatives[0])] = 100.0
        assert mismatch_target.act(mismatched) == alternatives[0]
    else:
        assert mismatch_target.act(mismatched) in candidates

def test_runner_labels_transfer_evidence_by_actual_world_type():
    from aether_core.skills import SkillLibrary

    library = SkillLibrary()
    from island.rule_transfer import RuleLibrary
    rules = RuleLibrary()
    run.set_transfer_library(library, rules)
    try:
        near = run.make("learner", 51, run.w.Island(51), "train")
        far = far_run.make("learner", 52, far_run.FarIsland(52), "train")
        late = late_run.make("learner", 53, late_run.LateIsland(53), "train")
        assert near.transfer_domain == "Island"
        assert far.transfer_domain == "FarIsland"
        assert late.transfer_domain == "LateIsland"
        assert near.transfer_skills is library
        assert far.transfer_skills is library
        assert late.transfer_skills is library
        assert near.transfer_rules is rules
        assert far.transfer_rules is rules
        assert late.transfer_rules is rules
        run.set_transfer_library(library, rules, read_only=True)
        frozen = run.make("learner", 54, run.w.Island(54), "train")
        assert frozen.transfer_read_only is True
    finally:
        run.set_transfer_library(None, None)

def test_daily_keep_restore_preserves_shared_transfer_library_identity():
    from aether_core.skills import SkillLibrary

    from island.rule_transfer import RuleLibrary

    library = SkillLibrary()
    rules = RuleLibrary()
    agent = TrainIsland(61, transfer_skills=library, transfer_rules=rules)
    kept = agent.keep()
    library.record("shared", {"night": False}, ("rest",), {"utility": "positive-reward"},
                   True, "external-evidence", evidence_domain="Island")
    rules.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),), "Island", "external-rule")
    agent.restore(kept)
    assert agent.transfer_skills is library
    assert agent.transfer_rules is rules
    assert "shared" in agent.transfer_skills.skills
    assert len(agent.transfer_rules.rules) == 1


def test_complete_island_checkpoint_resumes_the_same_next_action(tmp_path):
    from aether_core.skills import SkillLibrary
    from island.rule_transfer import RuleLibrary

    source_world = run.w.Island(77)
    library = SkillLibrary()
    library.record("checkpoint-skill", {"night": False}, ("rest",),
                   {"utility": "positive-reward"}, True, "checkpoint-evidence",
                   evidence_domain="Island")
    rules = RuleLibrary()
    rules.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),), "Island", "rule-proof")
    source = TrainIsland(77, transfer_skills=library, transfer_rules=rules)
    first_senses = source_world.senses()
    first_action = source.act(first_senses)
    next_senses = source_world.step(first_action)
    source.inducer.record("wet", (Thing(0, 0, 0),), (Thing(0, 0, 6),))
    source.core.learner.q[("checkpoint-probe", "act")] = 0.75
    source.food[(1, 2)] = (8, 0)
    source.eaten = (12, (1, 2))
    source.aim = ((5, 6), 40)
    source.flicker[(4, 4)] = 2
    source.slips[0] = 1
    source.moves = 30
    source.blocked.add((7, 7))
    source.blocked_at[(7, 7)] = 20
    source.special_visited.add(("gate", Thing(2, 1, 0)))

    path = tmp_path / "island-state.json"
    source.save_checkpoint(path, {"world": "Island", "seed": 77})
    restored = TrainIsland(77, transfer_skills=library, transfer_rules=rules)
    report = restored.load_checkpoint(path)
    assert report["loaded"]
    assert restored.transfer_skills is library
    assert restored.transfer_rules is rules
    assert restored.food[(1, 2)] == (8, 0)
    assert restored.eaten == (12, (1, 2))
    assert restored.aim == ((5, 6), 40)
    assert restored.flicker[(4, 4)] == 2
    assert restored.slips[0] == 1
    assert restored.moves == 30
    assert restored.blocked_at[(7, 7)] == 20
    assert ("gate", Thing(2, 1, 0)) in restored.special_visited
    assert "checkpoint-skill" in library.skills
    assert rules.predict("wet", (Thing(0, 0, 0),)) is None
    assert restored.inducer.predict("wet", (Thing(4, 3, 0),))[0] == (Thing(4, 3, 6),)

    expected = source.act(next_senses)
    actual = restored.act(next_senses)
    assert actual == expected
    assert restored.core.learner.q == source.core.learner.q
    assert restored.visited == source.visited

    payload = json.loads(path.read_text())
    payload["record"]["adapter"]["day"] = 999
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="integrity"):
        restored.load_checkpoint(path)


def test_transition_rules_transfer_only_after_consistent_replication_in_two_worlds():
    from island.rule_transfer import RuleLibrary

    library = RuleLibrary()
    source = Thing(0, 0, 0)
    result = Thing(0, 0, 6)
    for domain in ("Island", "FarIsland"):
        for index in range(3):
            library.record("wet", (source,), (result,), domain,
                           f"{domain}-{index}")
    predicted = library.predict("wet", (source,), target_domain="LateIsland")
    assert predicted == ((result,), 1.0)
    restored = RuleLibrary.from_export(library.export())
    target = TrainIsland(91, transfer_rules=restored, transfer_domain="LateIsland")
    assert target._apply("wet", source)[0] == result

    # Conflicting evidence in the target world vetoes the otherwise portable rule.
    for index in range(3):
        library.record("wet", (source,), (Thing(0, 0, 7),), "LateIsland",
                       f"late-conflict-{index}")
    assert library.predict("wet", (source,), target_domain="LateIsland") is None


def test_transition_rule_evidence_is_idempotent_and_requires_two_worlds():
    from island.rule_transfer import RuleLibrary

    library = RuleLibrary()
    source, result = Thing(1, 2, 0), Thing(1, 2, 6)
    for index in range(3):
        library.record("wet", (source,), (result,), "Island", f"repeat-{index}")
    library.record("wet", (source,), (result,), "Island", "repeat-0")
    assert library.predict("wet", (source,)) is None
    assert library.rules[("wet", ((1, 2, 0),))]["domains"]["Island"]["trials"] == 3


def test_transfer_trial_reports_deterministic_paired_uncertainty():
    from island.transfer_trial import _paired_stats

    first = _paired_stats([0.2, 0.1, -0.1, 0.0])
    second = _paired_stats([0.2, 0.1, -0.1, 0.0])
    assert first == second
    assert first["wins"] == 2
    assert first["ties"] == 1
    assert first["losses"] == 1
    assert first["mean_delta"] == pytest.approx(0.05)
    assert len(first["bootstrap_95_interval"]) == 2


def test_island_safe_probe_requires_explicit_risk_and_resumes_pending_assignment(tmp_path):
    senses = run.w.Island(111).senses() | {
        "bag": [Thing(0, 0, 0), None, None, None],
        "water": True,
        "heat": True,
        "strength": 100,
        "damage": 0,
        "night": False,
    }
    agent = TrainIsland(111)
    experiment_id = agent.design_experiment(
        "Does wet or heat transform this item?",
        "The wet action changes the item surface",
        ("heat", 0), ("wet", 0), "success")

    agent.act(senses, experiment_id=experiment_id,
              safe_actions={("heat", 0): 0.2, ("wet", 0): 0.01},
              max_experiment_risk=0.05)
    assert agent._pending_experiment is None

    step_senses = senses | {"step": senses.get("step", 0) + 1}
    action = agent.act(step_senses, experiment_id=experiment_id,
                       safe_actions={("heat", 0): 0.01, ("wet", 0): 0.01},
                       max_experiment_risk=0.05)
    assert action in (("heat", 0), ("wet", 0))
    assert agent._pending_experiment is not None

    checkpoint = tmp_path / "pending-probe.json"
    agent.save_checkpoint(checkpoint)
    restored = TrainIsland(111)
    restored.load_checkpoint(checkpoint)
    next_senses = step_senses | {"step": step_senses.get("step", 0) + 1}
    restored.act(next_senses, experiment_id=experiment_id,
                  safe_actions={("heat", 0): 0.01, ("wet", 0): 0.01},
                  max_experiment_risk=0.05)
    experiment = restored.core.experiments.items[experiment_id]
    assert isinstance(experiment.control, tuple)
    assert isinstance(experiment.treatment, tuple)
    assert len(experiment.outcomes) == 1
    recorded_arm = experiment.outcomes[0]["arm"]
    assert restored.core.causal.groups[(experiment_id, str(recorded_arm))][0] == 1
    hypothesis = restored.core.hypotheses._items[experiment.hypothesis_id]
    assert hypothesis.support + hypothesis.contradiction == 1
    assert restored._pending_experiment is not None


def test_strong_local_q_preference_can_veto_a_transferred_skill():
    from aether_core.skills import SkillLibrary

    senses = run.w.Island(121).senses() | {
        "bag": [Thing(0, 0, 0), None, None, None],
        "water": True,
        "heat": True,
    }
    library = SkillLibrary()
    action = ("wet", 0)
    features = TrainIsland._transfer_features(senses, action)
    for domain in ("Island", "FarIsland"):
        for index in range(5):
            library.record("portable-wet", features, action,
                           {"utility": "positive-reward"}, True,
                           f"{domain}-{index}", evidence_domain=domain)
    assert library.promote("portable-wet", min_attempts=10, min_success=.9)

    target = TrainIsland(121, transfer_skills=library, transfer_domain="LateIsland")
    state = target._flat_state(senses)
    state_key = target.core.learner.key(state)
    target.core.learner.q[(state_key, ("heat", 0))] = 10.0
    target.core.learner.q[(state_key, action)] = 0.0
    assert target.act(senses) == ("heat", 0)


def test_target_local_transition_observation_vetoes_frozen_transferred_rule():
    from island.rule_transfer import RuleLibrary

    source = Thing(0, 0, 0)
    shared_output = Thing(0, 0, 6)
    local_output = Thing(0, 0, 7)
    library = RuleLibrary()
    for domain in ("Island", "FarIsland"):
        for index in range(3):
            library.record("wet", (source,), (shared_output,), domain,
                           f"{domain}-{index}")
    target = TrainIsland(131, transfer_rules=library,
                         transfer_domain="LateIsland", transfer_read_only=True)
    target.inducer.record("wet", (source,), (local_output,))
    predicted, _, _, confidence = target._apply("wet", source)
    assert predicted == local_output
    assert confidence > 0


def test_train_learns_food_gain_and_delayed_harm_and_prioritizes_safe_food():
    item = Thing(1, 2, 0)
    senses = run.w.Island(141).senses() | {
        "bag": [item, None, None, None],
        "strength": 50,
        "damage": 0,
    }
    agent = TrainIsland(141)
    agent.food[(item.colour, item.surface)] = (10, 0)
    assert agent.act(senses) == ("eat", 0)

    unknown = TrainIsland(144)
    assert unknown.act(senses | {"strength": 65}) == ("eat", 0)
    harmful = TrainIsland(145)
    harmful.food[(item.colour, item.surface)] = (10, 5)
    assert harmful.act(senses)[0] != "eat"

    learner = TrainIsland(142)
    before = senses | {"step": 10}
    learner.last_action = ("eat", 0)
    learner.before = before
    after = before | {"bag": [None, None, None, None],
                      "strength": 60, "step": 11}
    learner._reward_transition(after)
    assert learner.food[(item.colour, item.surface)] == (10, 0)

    learner.last_action = ("rest",)
    learner.before = after
    pain = after | {"damage": 8, "event": "pain", "step": 50}
    learner._reward_transition(pain)
    assert learner.food[(item.colour, item.surface)] == (10, 8)


def test_train_goal_memory_flicker_detection_and_temporary_blocked_cells():
    agent = TrainIsland(143)
    base = run.w.Island(143).senses()
    cell = (5, 5)
    stable = ("thing", Thing(1, 1, 1))
    for _ in range(6):
        agent._update_senses(base | {"seen": {cell: stable}})
    assert cell not in agent.noise_cells

    changed = ("thing", Thing(2, 2, 2))
    for label in (changed, stable, changed):
        agent._update_senses(base | {"seen": {cell: label}})
    assert cell in agent.noise_cells

    blocked = (7, 7)
    agent.blocked.add(blocked)
    agent.blocked_at[blocked] = 0
    agent.moves = 399
    agent._update_senses(base)
    assert blocked in agent.blocked
    agent.moves = 400
    agent._update_senses(base)
    assert blocked not in agent.blocked

    x, y = base["at"]
    target = (1 if x > run.w.SIZE // 2 else run.w.SIZE - 2,
              1 if y > run.w.SIZE // 2 else run.w.SIZE - 2)
    other = (target[0], target[1] - 1 if target[1] > 1 else target[1] + 1)
    agent.aim = (target, 100)
    agent.seen.clear()
    agent.blocked.clear()
    agent.blocked_at.clear()
    visible = base | {"strength": 100, "damage": 0, "night": False, "seen": {
        target: ("thing", Thing(3, 1, 2)),
        other: ("thing", Thing(0, 2, 1)),
    }}
    agent._update_senses(visible)
    expected = agent._navigate_adjacent(visible, target)
    assert expected is not None
    assert agent._candidates(visible) == [expected]


def test_noise_guard_toggle_controls_flickering_item_filter():
    cell = (4, 4)
    senses = run.w.Island(146).senses() | {
        "seen": {cell: ("thing", Thing(1, 2, 3))}
    }
    guarded = TrainIsland(146, noise_guard=True)
    guarded.noise_cells.add(cell)
    assert (abs(cell[0] - senses["at"][0]) + abs(cell[1] - senses["at"][1]), cell) not in guarded._visible_items(senses)
    unguarded = TrainIsland(147, noise_guard=False)
    unguarded.noise_cells.add(cell)
    assert any(found == cell for _, found in unguarded._visible_items(senses))


def test_train_errand_navigates_to_and_uses_special_places_once_per_item():
    agent = TrainIsland(151)
    senses = run.w.Island(151).senses() | {
        "strength": 100,
        "damage": 0,
        "night": False,
        "bag": [Thing(1, 1, 1), None, None, None],
        "offers": (),
    }
    x, y = senses["at"]
    gate = (1 if x > run.w.SIZE // 2 else run.w.SIZE - 2,
            1 if y > run.w.SIZE // 2 else run.w.SIZE - 2)
    senses = senses | {"seen": {gate: ("gate", None)}}
    agent.acts = ()
    agent._update_senses(senses)
    next_senses = senses
    second = []
    for _ in range(run.w.SIZE * 2):
        second = agent._candidates(next_senses)
        if second and second[0][0] == "put":
            break
        assert second and second[0][0] == "move"
        dx, dy = run.w.DIRS[second[0][1]]
        next_senses = next_senses | {
            "at": (next_senses["at"][0] + dx, next_senses["at"][1] + dy),
            "step": next_senses["step"] + 1,
        }
        agent._update_senses(next_senses)
    assert len(second) == 1 and second[0][0] == "put"
    assert ("gate", senses["bag"][0]) in agent.special_visited
    assert all(action[0] != "put" for action in agent._candidates(next_senses))


def test_model_based_novelty_prioritizes_unexplored_transformations():
    agent = TrainIsland(161)
    item = Thing(1, 2, 0)
    senses = run.w.Island(161).senses() | {
        "bag": [item, None, None, None],
        "strength": 100,
        "damage": 0,
        "night": False,
        "heat": True,
        "water": True,
    }
    agent.inducer.record("heat", (item,), (Thing(1, 2, 1),))
    heat = ("heat", 0)
    wet = ("wet", 0)
    assert agent._novelty(wet, senses) > agent._novelty(heat, senses)
    assert agent._best_novel_action(senses, [heat, wet]) == wet


def test_forgetful_control_forgets_models_but_keeps_world_and_body_history():
    agent = TrainIsland(171, memory=False)
    agent.day = 1
    senses = run.w.Island(171).senses() | {
        "day": 2,
        "step": 1,
        "strength": 100,
        "damage": 0,
        "night": False,
        "bag": [None, None, None, None],
        "offers": (),
    }
    x, y = senses["at"]
    cell = (1 if x > run.w.SIZE // 2 else run.w.SIZE - 2,
            1 if y > run.w.SIZE // 2 else run.w.SIZE - 2)
    label = ("thing", Thing(1, 2, 3))
    senses = senses | {"seen": {cell: label}}
    agent.seen[cell] = label
    agent.aim = (cell, 100)
    agent.special_visited.add(("gate", Thing(2, 1, 0)))
    agent.food[(1, 2)] = (8, 0)
    agent.slips[0] = 1
    agent.moves = 12
    agent.inducer.record("heat", (Thing(1, 2, 3),), (Thing(1, 2, 4),))
    agent.core.learner.q[("old", "memory")] = 9.0
    agent.act(senses)
    assert agent.inducer.samples == {}
    assert agent.food == {}
    assert ("old", "memory") not in agent.core.learner.q
    assert agent.aim == (cell, 100)
    assert cell in agent.seen
    assert ("gate", Thing(2, 1, 0)) in agent.special_visited
    assert agent.slips[0] == 1 and agent.moves == 12


def test_train_collects_adjacent_crops_before_item_gathering():
    agent = TrainIsland(181)
    senses = run.w.Island(181).senses() | {
        "strength": 100,
        "damage": 0,
        "night": False,
        "bag": [None, None, None, None],
        "offers": (),
    }
    x, y = senses["at"]
    direction, (dx, dy) = next(
        (direction, delta) for direction, delta in run.w.DIRS.items()
        if 0 < x + delta[0] < run.w.SIZE - 1
        and 0 < y + delta[1] < run.w.SIZE - 1)
    cell = (x + dx, y + dy)
    senses = senses | {"seen": {cell: ("crop", None)}}
    agent._update_senses(senses)
    assert ("take", direction) in agent._candidates(senses)
