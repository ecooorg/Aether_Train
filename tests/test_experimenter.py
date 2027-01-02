import pytest

torch = pytest.importorskip("torch")

from island.reader_model import Reader  # noqa: E402

from school import experimenter as e  # noqa: E402

G = torch.device("cpu")


def small():
    torch.manual_seed(5)
    reader = Reader(32, turns=2).eval().requires_grad_(False)
    return reader, e.joined_worlds([make(4, G) for make in e.MAKERS.values()])


def test_hand_and_exam_follow_the_present_law_and_memory_the_law_of_its_time():
    _, w = small()
    one = e.lesson(w, 1.0)
    for part in ("hand", "exam"):
        again = e.outcomes(w, one[part]["act"], one[part]["x"], torch.ones(12, 1, dtype=torch.bool))
        assert torch.equal(again["y"], one[part]["y"]) and torch.equal(again["effect"], one[part]["effect"])
    same = e.lesson(w, 0.0)
    old = e.outcomes(w, same["memory"]["act"], same["memory"]["x"], torch.zeros(12, 1, dtype=torch.bool))
    assert torch.equal(old["y"], same["memory"]["y"])


def test_one_more_act_is_remembered_at_its_place_and_nothing_else_changes():
    _, w = small()
    one = e.lesson(w)
    act = {key: value[:, :1] for key, value in one["hand"].items()}
    longer = e.put(one["memory"], one["cut"], act)
    for n, cut in enumerate(one["cut"].tolist()):
        for key in longer:
            assert torch.equal(longer[key][n, :cut], one["memory"][key][n, :cut])
            assert torch.equal(longer[key][n, cut], act[key][n, 0])


def test_the_network_never_sees_the_outcome_of_what_it_chooses_from():
    reader, w = small()
    one, net = e.lesson(w), e.Experimenter(reader).eval()
    said = net(e.read_with(one["memory"], one["cut"], one["two"], one["hand"]))
    other = one["hand"] | {"y": one["hand"]["y"].flip(0), "effect": one["hand"]["effect"].flip(0)}
    assert torch.allclose(said, net(e.read_with(one["memory"], one["cut"], one["two"], other)))
    assert said.shape == (12, e.CHOICES)


def test_the_reader_is_not_taught_and_the_best_choice_is_the_true_one():
    reader, w = small()
    net = e.Experimenter(reader)
    assert not any(p.requires_grad for p in net.reading.parameters())
    assert all(p.requires_grad for p in e.Experimenter(reader, whole=True).reading.parameters())
    one = e.lesson(w)
    before, worth = e.worths(reader, one)
    act = e.picked(one["hand"], worth.argmax(1, keepdim=True))
    after = e.surprise(reader, e.put(one["memory"], one["cut"], act), one["cut"] + 1, one["two"], one["exam"])
    assert torch.allclose(before - after, worth.amax(1), atol=1e-4)


def test_the_verdict_follows_the_written_rule():
    def seen(network):
        return {(maker, changed, way): torch.full((8, 3), value)
                for maker in e.MAKERS for changed in (False, True)
                for way, value in {"chance": 0.6, "unsure": 0.5, "network": network, "ceiling": 0.2}.items()}

    assert e.verdict(seen(0.44))[0]
    assert not e.verdict(seen(0.46))[0]
    worse = seen(0.3)
    worse["first", False, "network"] = torch.full((8, 3), 0.55)
    assert not e.verdict(worse)[0]


def test_an_exam_runs_from_end_to_end():
    reader, _ = small()
    passed, lines = e.verdict(e.examined(reader, e.Experimenter(reader).eval(), 4, 2, G, batch=4))
    assert isinstance(passed, bool) and len(lines) == 7
