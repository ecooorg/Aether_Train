"""The experimenter: which experiment would teach the most about this world, as it is now? Needs torch and Aether_Lab.

    export PYTHONPATH=<Aether_Lab>:.
    python -m school.experimenter --reader <Aether_Lab>/island/reader.npz --minutes 110 --out head.pt
    python -m school.experimenter --reader <Aether_Lab>/island/reader.npz --exam head.pt --worlds 128 --seed 73

A lesson: a made-up world with a memory of acts, some of them from before a law changed. A few acts lie at hand. Each is
made in thought, the reader (`island/reader_model.py` of the Lab) reads the memory with its outcome, and what its
surprise about acts never seen falls by is what that experiment was worth. The network sees the memory and the act, not
the outcome, and learns to foretell that worth. The reader itself is not changed.

`--exam` compares ways of choosing: by chance, where the reader is least sure, by this network, and by the true worth
(which looks at the answers: a ceiling, not a rival). The rule by which it passes is in `records/experimenter.md`.

Written by the assistant (outside work).
"""

import argparse
import copy
import math
import time

import torch
from island.reader_model import Reader, mlp
from island.reader_net import laid_out
from island.reader_worlds import any_world, applied, first_island, grown_island, lived, named
from torch import nn

STEPS = 400  # of the made-up life from which memory, candidates and questions are drawn
LEAST, MOST = 15, 240  # acts in memory
QUESTIONS, CHOICES = 48, 12
TURNED = 0.6  # share of worlds in which a law has changed
MAKERS = {"first": lambda n, g: first_island(n, g), "grown": lambda n, g: grown_island(n, g),
          "any": lambda n, g: any_world(n, g, 0.5)}
SCALE = 10.0  # worth is foretold in tenths of a nat


def reader_of(path: str, g) -> Reader:
    """The Lab's reader, from its packed weights."""
    import numpy as np

    with np.load(path) as held:
        net = Reader(int(held["width"]), turns=int(held["turns"]))
        net.load_state_dict({key: torch.tensor(held[key].astype(np.float32)) for key in held.files if held[key].ndim})
    return net.to(g).eval().requires_grad_(False)


def some(tensors: dict, rows: torch.Tensor) -> dict:
    return {key: value[rows] for key, value in tensors.items()}


def outcomes(w: dict, act: torch.Tensor, x: torch.Tensor, turned: torch.Tensor) -> dict:
    """What acts (worlds, n) on things (worlds, n, 6) do, by the law before or after the turn."""
    size, n = act.shape
    at = torch.arange(size, device=act.device).repeat_interleave(n)
    one, flat = act.reshape(-1), x.reshape(-1, 6)
    y, rule = applied(some(w, at), one, flat, turned.expand(size, n).reshape(-1))
    return {"act": act, "x": x, "y": y.reshape(x.shape), "effect": named(w, at, one, flat, y, rule).reshape(act.shape)}


def picked(log: dict, places: torch.Tensor) -> dict:
    """The acts of each world at its own places (worlds, n)."""
    wide = places[..., None].expand(-1, -1, 6)
    return {key: value.gather(1, wide if value.dim() == 3 else places) for key, value in log.items()}


def coded(act: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return act + 6 * ((x + 1) * 23 ** torch.arange(6, device=x.device)).sum(-1)


def lesson(w: dict, turned_share: float = TURNED, choices: int = CHOICES, cut=None) -> dict:
    """For every world: what it remembers, the acts at hand and the questions, both answered by the present law."""
    g, size = w["on"].device, len(w["on"])
    life = lived(w, STEPS)
    act, x, place = life["act"], life["x"], torch.arange(STEPS, device=g)
    if cut is None:
        low, high = math.log(LEAST), math.log(MOST)
        cut = torch.exp(low + (high - low) * torch.rand(size, device=g)).long()
    else:
        cut = torch.full((size,), cut, device=g)
    changed = torch.rand(size, device=g) < turned_share
    since = (torch.rand(size, device=g) * cut.clamp(max=40)).long()  # acts since the law changed
    turn = torch.where(changed, cut - since, STEPS + 1)
    memory = outcomes(w, act[:, :MOST], x[:, :MOST], place[None, :MOST] >= turn[:, None])
    code = coded(act, x)
    early = place < cut[:, None]
    known = ((code[:, :, None] == code[:, None]) & early[:, None]).any(2)
    near, far = place < cut[:, None] + 80, place < cut[:, None] + 150

    def drawn(may, n, otherwise):
        may = torch.where(may.sum(1, keepdim=True) > 0, may, otherwise).float()
        return torch.multinomial(may, n, replacement=True)

    new = drawn(~early & near, choices, ~early)
    old = drawn(early, choices, early)
    hand = torch.where(torch.rand(size, choices, device=g) < 0.25, old, new)  # an act may be made again
    in_hand = (code[:, :, None] == code.gather(1, hand)[:, None]).any(2)  # the exam never asks what was offered
    ask = drawn(~early & far & ~known & ~in_hand, QUESTIONS, ~early)
    now = {"act": act, "x": x}
    return {"memory": memory, "cut": cut, "two": w["two"], "changed": changed,
            "hand": outcomes(w, **picked(now, hand), turned=changed[:, None]),
            "exam": outcomes(w, **picked(now, ask), turned=changed[:, None])}


def joined(memory: dict, questions: dict) -> tuple[dict, torch.Tensor]:
    """One log, the questions at its end, and their places."""
    log = {key: torch.cat([memory[key], questions[key]], 1) for key in memory}
    size, k = log["act"].shape
    n = questions["act"].shape[1]
    return log, torch.arange(k - n, k, device=log["act"].device).expand(size, n)


def read_with(memory: dict, cut: torch.Tensor, two: torch.Tensor, questions: dict) -> dict:
    log, places = joined(memory, questions)
    return laid_out(log, two, cut, places.shape[1], places)


def put(memory: dict, cut: torch.Tensor, one: dict) -> dict:
    """The memory with one more act (worlds, 1) after its first `cut`."""
    room = {key: torch.cat([value, value[:, :1]], 1) for key, value in memory.items()}
    at = cut[:, None]
    return {key: value.scatter(1, at[..., None].expand(-1, -1, 6) if value.dim() == 3 else at, one[key])
            for key, value in room.items()}


def surprise(reader: Reader, memory, cut, two, exam, most: int = 384) -> torch.Tensor:
    out = []
    for rows in torch.arange(len(cut), device=cut.device).split(most):
        b = read_with(some(memory, rows), cut[rows], two[rows], some(exam, rows))
        out.append(-reader(b).log_softmax(-1).gather(-1, b["label"][..., None])[..., 0].mean(-1))
    return torch.cat(out)


@torch.no_grad()
def worths(reader: Reader, one: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(worlds,) the surprise as it stands and (worlds, choices) what it falls by with each act at hand."""
    size, n = one["hand"]["act"].shape
    before = surprise(reader, one["memory"], one["cut"], one["two"], one["exam"])
    at = torch.arange(size, device=before.device).repeat_interleave(n)
    each = {key: value.reshape(size * n, 1, *value.shape[2:]) for key, value in one["hand"].items()}
    longer = put(some(one["memory"], at), one["cut"][at], each)
    after = surprise(reader, longer, one["cut"][at] + 1, one["two"][at], some(one["exam"], at))
    return before, before[:, None] - after.reshape(size, n)


class Experimenter(nn.Module):
    """Reads as the reader does (its own copy, if `whole`) and says what an act would be worth."""

    def __init__(self, reader: Reader, whole: bool = False):
        super().__init__()
        self.whole, width = whole, reader.width
        self.reading = copy.deepcopy(reader).requires_grad_(whole)
        self.sum = mlp(4 * width + 1, 2 * width, width)
        self.say = nn.Sequential(nn.Linear(3 * width + 7, 2 * width), nn.GELU(), nn.Linear(2 * width, width), nn.GELU(),
                                 nn.Linear(width, 1))

    def forward(self, b: dict) -> torch.Tensor:
        with torch.set_grad_enabled(self.whole and torch.is_grad_enabled()):
            held = self.reading.read(b)
            state, act = self.reading.met(held, b)
            shares = self.reading.answer(held, b).softmax(-1)
        there = b["valid"][..., None].float()
        count = there.sum(1).clamp(min=1)
        used = b["there"][..., None].float()
        seen = (held["seen"] * there).sum(1) / count
        last = (held["seen"] * there * torch.exp(-6 * b["age"])[..., None]).sum(1)  # the newest count most
        last = last / (there * torch.exp(-6 * b["age"])[..., None]).sum(1).clamp(min=1e-3)
        effects = (held["effects"] * used).sum(1) / used.sum(1).clamp(min=1)
        world = self.sum(torch.cat([seen, last, effects, held["acts"].mean(1), torch.log1p(count) / 6], -1))
        x = (b["qx"][:, :, None] == b["x"][:, None]).all(-1) & (b["qact"][:, :, None] == b["act"][:, None])
        x = x & b["valid"][:, None]
        tried = x.any(-1)
        age = torch.where(tried, (x * b["age"][:, None]).amax(-1), 0.0)
        unsure = -(shares * shares.clamp(min=1e-9).log()).sum(-1)
        quiet = shares[..., :6].sum(-1)
        signs = torch.stack([unsure, shares.amax(-1), shares[..., -1], quiet, tried.float(), age,
                             (torch.log1p(count) / 6).expand(-1, x.shape[1])], -1)
        q = state.shape[1]
        return self.say(torch.cat([state, act, world[:, None].expand(-1, q, -1), signs], -1))[..., 0]

    def learned(self) -> dict:
        return {key: value for key, value in self.state_dict().items() if self.whole or not key.startswith("reading.")}


def unsure(reader: Reader, one: dict) -> torch.Tensor:
    shares = reader(read_with(one["memory"], one["cut"], one["two"], one["hand"])).softmax(-1)
    return -(shares * shares.clamp(min=1e-9).log()).sum(-1)


@torch.no_grad()
def examined(reader: Reader, net, worlds: int, acts: int, g, batch: int = 64) -> dict:
    """(maker, changed or not, way of choosing) -> (worlds, acts + 1) surprise after each experiment of its choice."""
    out: dict = {}
    ways = ["chance", "unsure", *(["network"] if net else []), "ceiling"]
    for maker, make in MAKERS.items():
        for changed in (0.0, 1.0):
            for _ in range(0, worlds, batch):
                w = make(batch, g)
                start = lesson(w, changed, choices=CHOICES * acts, cut=60)
                for way in ways:
                    one, line = dict(start), []
                    for step in range(acts):
                        now = one | {"hand": {k: v[:, CHOICES * step:CHOICES * (step + 1)]
                                              for k, v in start["hand"].items()}}
                        if way == "ceiling":
                            before, score = worths(reader, now)
                        else:
                            before = surprise(reader, one["memory"], one["cut"], one["two"], one["exam"])
                            if way == "chance":
                                score = torch.rand(batch, CHOICES, device=g)
                            elif way == "unsure":
                                score = unsure(reader, now)
                            else:
                                score = net(read_with(now["memory"], now["cut"], now["two"], now["hand"]))
                        line.append(before)
                        best = picked(now["hand"], score.argmax(1, keepdim=True))
                        one |= {"memory": put(one["memory"], one["cut"], best), "cut": one["cut"] + 1}
                    line.append(surprise(reader, one["memory"], one["cut"], one["two"], one["exam"]))
                    out.setdefault((maker, bool(changed), way), []).append(torch.stack(line, 1).cpu())
    return {key: torch.cat(value) for key, value in out.items()}


def verdict(seen: dict) -> tuple[bool, list[str]]:
    """The rule of `records/experimenter.md`, read from the surprise after the last experiment."""
    last = {key: value[:, -1] for key, value in seen.items()}
    lines, fell = [], []
    for maker, changed in dict.fromkeys(key[:2] for key in seen):
        ways = {key[2]: value for key, value in last.items() if key[:2] == (maker, changed)}
        rival = ways["unsure"]
        text = ", ".join(f"{way} {value.mean():.3f}" for way, value in ways.items())
        if "network" in ways:
            gap = ways["network"] - rival
            error = float(gap.std() / len(gap) ** 0.5)
            fell.append(float(gap.mean()) > error)
            text += f"; network minus unsure {gap.mean():+.3f} (error {error:.3f})"
        begin = seen[maker, changed, "unsure"][:, 0].mean()
        lines.append(f"{maker}, law {'changed' if changed else 'the same'}: before {begin:.3f}; {text}")
    if not fell:
        return False, lines

    def mean(way):
        return sum(float(value.mean()) for (_, changed, one), value in last.items() if changed and one == way) / 3

    share = mean("network") / min(mean("unsure"), mean("chance"))
    lines.append(f"after a changed law the network leaves {share:.3f} of the surprise of the best simple way (bar 0.9)")
    return share <= 0.9 and not any(fell), lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", required=True)
    parser.add_argument("--minutes", type=float, default=110)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--whole", action="store_true", help="its reading is taught too, not only what it says")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", default="experimenter.pt")
    parser.add_argument("--exam", help="a trained network to examine instead of training")
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--acts", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    g = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    reader = reader_of(args.reader, g)
    if args.exam:
        held = torch.load(args.exam, map_location=g, weights_only=True)
        net = Experimenter(reader, held["whole"]).to(g)
        net.load_state_dict(held["state"], strict=held["whole"])
        passed, lines = verdict(examined(reader, net.eval(), args.worlds, args.acts, g))
        print("\n".join(lines), f"\nverdict: {'passed' if passed else 'not passed'}", flush=True)
        return
    net = Experimenter(reader, args.whole).to(g)
    taught = [p for p in net.parameters() if p.requires_grad]
    print(f"# {sum(p.numel() for p in taught)} weights to teach on {g}", flush=True)
    optimiser = torch.optim.AdamW(taught, lr=args.rate, weight_decay=0.01, betas=(0.9, 0.98))
    start, step, kept = time.monotonic(), 0, []
    while True:
        done = (time.monotonic() - start) / (60 * args.minutes)
        if args.steps:
            done = max(done, step / args.steps)
        if done >= 1:
            break
        for group in optimiser.param_groups:
            group["lr"] = args.rate * min(1.0, (step + 1) / 200) * (0.02 + 0.49 * (1 + math.cos(math.pi * done)))
        with torch.no_grad():
            third = args.batch // 3
            one = lesson(joined_worlds([MAKERS["first"](third, g), MAKERS["grown"](third, g),
                                        MAKERS["any"](args.batch - 2 * third, g)]))
            _, worth = worths(reader, one)
            simple = SCALE * worth.gather(1, unsure(reader, one).argmax(1, keepdim=True)).mean()
            worth = (SCALE * worth).clamp(-15, 15)
        said = net(read_with(one["memory"], one["cut"], one["two"], one["hand"]))
        # its number is to be the mean worth, and the act that it likes best is to be a good one
        likes = said.softmax(1)
        loss = nn.functional.mse_loss(said, worth) - (likes * (worth - worth.mean(1, keepdim=True))).sum(1).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        size = nn.utils.clip_grad_norm_(taught, 1.0)
        if torch.isfinite(size):
            optimiser.step()
        step += 1
        chosen = worth.gather(1, said.argmax(1, keepdim=True)).mean()
        kept.append([float(loss.detach()), float(chosen), float(worth.mean()), float(worth.amax(1).mean()),
                     float(simple)])
        if step % args.every == 0:
            a = torch.tensor(kept).mean(0).tolist()
            kept = []
            print(f"# step {step} at {done:.3f}: loss {a[0]:.3f}; worth of its choice {a[1]:.3f}, by chance "
                  f"{a[2]:.3f}, of the least sure {a[4]:.3f}, of the best {a[3]:.3f}", flush=True)
            torch.save({"whole": args.whole, "state": net.learned(), "step": step}, args.out)
    torch.save({"whole": args.whole, "state": net.learned(), "step": step}, args.out)
    print(f"# done: {step} steps, {(time.monotonic() - start) / 60:.0f} minutes", flush=True)


def joined_worlds(parts: list) -> dict:
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


if __name__ == "__main__":
    main()
