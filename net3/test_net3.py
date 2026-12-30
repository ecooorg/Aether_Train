import random
import sys

import numpy as np
import torch

sys.path.insert(0, "net3")
import net3
from tournament import lang3
from tournament.workshop import Weights, draw_many


def live_ok(text):
    """y only where a loop gives it a meaning."""
    stack = []
    for letter in text:
        n = lang3.ARITY[letter]
        parts = stack[len(stack) - n :] if n else []
        del stack[len(stack) - n :]
        uses = letter == "L"
        for k, part in enumerate(parts):
            uses |= part and not (letter == "J" and k == 0 or letter == "N" and k < 2 or letter == "M" and k == 0)
        if letter == "M" and parts[0]:
            return False
        stack.append(uses)
    return not stack[0]


def test_prefix_and_back():
    for text in draw_many(Weights(), 300, 1, 40)[0]:
        assert net3.to_postfix(net3.to_prefix(text)) == text and net3.program_of(net3.program_ids(text)) == text


def test_an_untrained_network_writes_only_whole_programs():
    torch.manual_seed(1)
    net = net3.Net("tiny-test")
    prompt = net3.prompt_ids(range(12))
    for heat in (1.0, 6.0):
        for texts in net3.propose(net, [prompt, prompt], 200, heat):
            for ids in texts:
                text = net3.program_of(ids)
                assert lang3.valid(text) and len(ids) <= net3.MOST_PROGRAM and live_ok(text)


def test_grammar_allows_every_drawn_program():
    for text in [t for t in draw_many(Weights(), 400, 3, 40)[0] if live_ok(t)]:
        grammar = net3.Grammar(1, "cpu")
        for k, token in enumerate(net3.program_ids(text)):
            assert bool(grammar.mask(net3.MOST_PROGRAM - k)[0, token]), text
            grammar.take(torch.tensor([token]))
        assert int(grammar.open[0]) == 0


def test_the_store_of_attention_changes_nothing():
    torch.manual_seed(2)
    net = net3.Net("tiny-test").eval()
    ids = torch.randint(1, len(net3.NAMES), (3, 20))
    whole = net(ids)
    room = [[torch.empty(3, net.heads, 20, net.width // net.heads) for _ in "kv"] for _ in net.blocks]
    parts = [net(ids[:, :12], room)] + [net(ids[:, k : k + 1], room, k) for k in range(12, 20)]
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-4)


def test_pairs_are_right_and_keep_out_the_exam(tmp_path):
    shelf = net3.Shelf(20_000)
    rows = [lang3.values(shelf.listing.text(int(e)), 15) for e in shelf.entries[50:400]]
    rows = [r for r in rows if None not in r]
    kept_out = {net3.key(r) for r in rows[:100]}
    finds = net3.Finds(rows[100:], kept_out, str(tmp_path / "found.json"))
    for row in rows[100:]:
        entry = int(shelf.shorter(np.array([row[:12]], np.int64))[0])
        finds.offer(shelf.listing.text(entry), tuple(row[:12]))
    assert finds.right
    finds.save()
    maker = net3.Maker(shelf, kept_out, 5, str(tmp_path / "found.json"))
    maker.refresh()
    assert maker.found
    maker.found = maker.found * 200  # so that they are drawn often
    marks = {tuple(net3.prompt_ids(r)) for r in rows[:100]}
    for _ in range(3000):
        head, body = maker.pair()
        assert tuple(head) not in marks
        values = lang3.values(net3.program_of(body), 12)
        assert net3.prompt_ids(values) == head


def test_a_find_must_agree_with_all_known_terms(tmp_path):
    row = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 99]
    finds = net3.Finds([row, list(range(15))], set(), str(tmp_path / "f"))
    assert finds.offer("K", tuple(range(12))) == 1 and list(finds.right) == [1]


def test_it_learns_a_few_rules():
    torch.manual_seed(3)
    random.seed(3)
    net, programs = net3.Net("tiny-test"), ["K", "KBD", "KKF", "KCF"]
    rows = [lang3.values(p, 15) for p in programs]
    optim = torch.optim.AdamW(net.parameters(), lr=3e-3)
    lines = [(net3.prompt_ids(r), net3.program_ids(p)) for r, p in zip(rows, programs)]
    width = max(len(a + b) for a, b in lines)
    x = torch.tensor([a + b + [0] * (width - len(a + b)) for a, b in lines])
    y = torch.tensor([[0] * len(a) + b + [0] * (width - len(a + b)) for a, b in lines])
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(net(x[:, :-1]).flatten(0, 1), y[:, 1:].flatten(), ignore_index=0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    result = net3.judge(net, rows, 4)
    assert sorted(result["right"]) == [0, 1, 2, 3] and not result["false"]


def test_claim_limits_are_those_with_the_most_right_and_few_false():
    import claim3

    good = [(k, 8, 3, 0, True) for k in range(30)]
    bad = [(k, 30, 1, 0, False) for k in range(30, 60)]
    limits = claim3.chosen(good + bad)
    assert claim3.counted(good + bad, limits) == (30, 0)
    assert claim3.chosen(bad) is None
