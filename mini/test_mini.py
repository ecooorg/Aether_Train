import random
import sys

import torch

sys.path.insert(0, "mini")
import mini
from world.language.reader import check


def test_every_sampled_program_is_of_the_language():
    torch.manual_seed(1)
    net = mini.Net("tiny-test")
    prompt = mini.prompt_ids(list(range(15)))
    for temperature in (1.0, 5.0):
        for answers in mini.propose(net, [prompt, prompt], 64, temperature):
            for ids in answers:
                tree = mini.tree_of(ids)
                assert tree is not None and len(ids) <= mini.MOST_PROGRAM
                check(tree)
                assert mini.program_ids(tree, []) == ids


def test_made_pairs_round_trip_and_keep_out_forbidden():
    from world.language.engine import evaluate

    maker = mini.Maker([("add", "n", 1), ("mul", 2, ("a", 1))], set(), seed=3)
    for _ in range(50):
        head, body = maker.pair()
        check(mini.tree_of(body))
    squares = evaluate(("mul", "n", "n"), 15).values
    assert mini.key(squares) != mini.key(evaluate("n", 15).values)
    random.seed(0)


def test_learns_a_small_rule_and_solves_it():
    torch.manual_seed(2)
    net = mini.Net("tiny-test")
    rows = [list(range(k, k + 15)) for k in (0, 1, 2)]
    trees = ["n", ("add", "n", 1), ("add", "n", 2)]
    optim = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(150):
        lines = [(mini.prompt_ids(t), mini.program_ids(p, [])) for t, p in zip(rows, trees)]
        width = max(len(a + b) for a, b in lines)
        x = torch.tensor([a + b + [0] * (width - len(a + b)) for a, b in lines])
        y = torch.tensor([[0] * len(a) + b + [0] * (width - len(a + b)) for a, b in lines])
        out, _ = net(x[:, :-1])
        loss = torch.nn.functional.cross_entropy(out.flatten(0, 1), y[:, 1:].flatten(), ignore_index=0)
        optim.zero_grad()
        loss.backward()
        optim.step()
    result, found = mini.judge_rows(net, rows, 4, 60)
    assert result["solved"] == [0, 1, 2] and not result["false"] and len(found) == 3
