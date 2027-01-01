"""Aether's own network for language 3 of the tournament: sees 12 terms, writes a program.

Trained from nothing on programs that the world makes and checks, and on its own right finds. No outside program is used.
Language and generator are those of the public Lab (``tournament/lang3.py``, ``tournament/workshop.py``). Programs are
written in prefix form (operation first), and the decoder can only write whole programs of the language.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tournament import lang3
from tournament.workshop import Table, Weights, draw_many, templates

SHOWN, TERMS = 12, 15
MOST_DIGITS = 18  # a longer term is one mark; no program of the language reaches it
MOST_PROGRAM = 48
BIG = 2**61
TEXT = ["<pad>", *"0123456789", "-", ",", "#", "="]
NAMES = [*TEXT, *lang3.LETTERS]
ID = {name: k for k, name in enumerate(NAMES)}
FIRST = len(TEXT)
WIDEST = SHOWN * (MOST_DIGITS + 2) + MOST_PROGRAM + 1
SIZES = {"mini": (512, 8, 8), "small": (256, 6, 8), "tiny-test": (64, 2, 4)}  # width, layers, heads


# ---- tokens ------------------------------------------------------------------------------------
def prompt_ids(terms):
    ids = []
    for term in terms[:SHOWN]:
        text = str(term)
        ids += [ID["#"]] if len(text) > MOST_DIGITS else [ID[c] for c in text]
        ids.append(ID[","])
    ids[-1] = ID["="]
    return ids


def to_prefix(text):
    stack = []
    for letter in text:
        n = lang3.ARITY[letter]
        parts = stack[len(stack) - n :] if n else []
        del stack[len(stack) - n :]
        stack.append(letter + "".join(parts))
    return stack[0]


def to_postfix(text):
    place = 0

    def item():
        nonlocal place
        letter = text[place]
        place += 1
        return "".join(item() for _ in range(lang3.ARITY[letter])) + letter

    made = item()
    if place != len(text):
        raise ValueError("more than one program")
    return made


def program_ids(text):
    return [ID[c] for c in to_prefix(text)]


def program_of(ids):
    return to_postfix("".join(NAMES[k] for k in ids))


class Grammar:
    """Which token may come next, for a whole batch. A stack per row holds the open places; a place knows whether the
    second value y has a meaning there (inside the parts that a loop repeats)."""

    def __init__(self, rows, device):
        size = len(NAMES)
        self.arity = torch.zeros(size, dtype=torch.long, device=device)
        for letter, count in lang3.ARITY.items():
            self.arity[ID[letter]] = count
        allowed = torch.zeros(2, size, dtype=torch.bool, device=device)
        allowed[:, FIRST:] = True
        allowed[0, ID["L"]] = False
        self.allowed = allowed
        # what a part's place becomes: 0 y has no meaning, 1 it has, 2 as around the operation
        self.inner = torch.full((size, 5), 2, dtype=torch.long, device=device)
        self.inner[ID["J"], 0] = 1
        self.inner[ID["N"], :2] = 1
        self.inner[ID["M"], 0] = 0
        self.stack = torch.zeros(rows, MOST_PROGRAM + 8, dtype=torch.long, device=device)
        self.open = torch.ones(rows, dtype=torch.long, device=device)
        self.row = torch.arange(rows, device=device)

    def mask(self, left):
        flag = self.stack[self.row, (self.open - 1).clamp(min=0)]
        ok = self.allowed[flag] & (self.arity[None, :] <= (left - self.open)[:, None])
        done = self.open == 0
        ok[done] = False
        ok[done, 0] = True
        return ok

    def take(self, token):
        alive = self.open > 0
        flag = self.stack[self.row, (self.open - 1).clamp(min=0)]
        count = self.arity[token] * alive
        base = self.open - alive.long()
        for k in range(5):  # the first part ends on top
            here = count > k
            inner = self.inner[token, (count - 1 - k).clamp(min=0)]
            value = torch.where(inner == 2, flag, inner)
            where = (base + k).clamp(max=self.stack.shape[1] - 1)
            self.stack[self.row, where] = torch.where(here, value, self.stack[self.row, where])
        self.open = base + count


# ---- network -----------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x, cache=None, start=0):
        rows, length, width = x.shape
        q, k, v = self.qkv(self.n1(x)).view(rows, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if cache is not None:
            cache[0][:, :, start : start + length] = k
            cache[1][:, :, start : start + length] = v
            k, v = cache[0][:, :, : start + length], cache[1][:, :, : start + length]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1)
        x = x + self.out(y.transpose(1, 2).reshape(rows, length, width))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Net(nn.Module):
    def __init__(self, size):
        super().__init__()
        width, layers, heads = SIZES[size]
        self.width, self.heads = width, heads
        self.embed, self.place = nn.Embedding(len(NAMES), width), nn.Embedding(WIDEST, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, len(NAMES), bias=False)
        self.head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            nn.init.normal_(block.out.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, ids, caches=None, start=0):
        x = self.embed(ids) + self.place.weight[start : start + ids.shape[1]]
        for k, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[k], start)
        return self.head(self.norm(x))


@torch.no_grad()
def propose(net, prompts, tries, temperature=1.0):
    """``tries`` programs (as token lists) for each prompt; all prompts must be equally long."""
    device = next(net.parameters()).device
    ids = torch.tensor(prompts, device=device)
    rows, length = len(prompts) * tries, ids.shape[1]
    kind = torch.float16 if device.type == "cuda" else torch.float32
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        shape = (len(prompts), net.heads, length, net.width // net.heads)
        first = [[torch.empty(shape, dtype=kind, device=device) for _ in "kv"] for _ in net.blocks]
        logits = net(ids, first)[:, -1].repeat_interleave(tries, 0)
        caches = []
        for pair in first:
            made = [torch.empty((rows, shape[1], length + MOST_PROGRAM, shape[3]), dtype=kind, device=device) for _ in "kv"]
            for new, old in zip(made, pair):
                new[:, :, :length] = old.repeat_interleave(tries, 0)
            caches.append(made)
        del first
        grammar, out = Grammar(rows, device), torch.zeros(rows, MOST_PROGRAM, dtype=torch.long, device=device)
        for step in range(MOST_PROGRAM):
            scores = logits.float().masked_fill(~grammar.mask(MOST_PROGRAM - step), -math.inf) / temperature
            token = torch.multinomial(scores.softmax(-1), 1)[:, 0]
            token[::tries] = scores[::tries].argmax(-1)  # the first try is the most likely one
            out[:, step] = token
            grammar.take(token)
            if step % 4 == 3 and not bool((grammar.open > 0).any()):
                break
            logits = net(token[:, None], caches, length + step)[:, -1]
    out = out.tolist()
    return [[[t for t in row if t] for row in out[k : k + tries]] for k in range(0, rows, tries)]


# ---- what the network learns from -----------------------------------------------------------------
def key(terms):
    return hashlib.sha1(",".join(map(str, terms[:SHOWN])).encode()).hexdigest()


def values_of(programs, fuel=20_000):
    table = Table(programs, fuel)
    return table.values.copy()  # the table's memory goes with it


def worth_learning(row):
    return lang3.FAILED not in row and len(set(row)) >= 3 and max(map(abs, row)) < BIG


class Shelf:
    """Every short program once for each sequence it makes, the shortest one, straight from the world."""

    def __init__(self, most):
        self.listing = lang3.Listing(most, 10**11)
        self.table = Table(self.listing)
        rows = self.table.values
        good = (rows != lang3.FAILED).all(1) & (np.abs(rows) < BIG).all(1) & (rows != rows[:, :1]).any(1)
        good = np.flatnonzero(good)
        marks = np.ascontiguousarray(rows[good]).view(f"V{8 * SHOWN}").ravel()
        _, first = np.unique(marks, return_index=True)  # the listing goes from short to long
        self.entries = good[np.sort(first)]

    def shorter(self, rows):
        return self.table.look(rows, SHOWN, 1)[:, 0]


class Maker:
    """Endless pairs (12 terms, program): own right finds, short programs, and larger ones drawn from learned habits."""

    def __init__(self, shelf, forbidden, seed, path=None):
        self.shelf, self.forbidden, self.path = shelf, forbidden, path
        self.rng, self.numbers = random.Random(seed), np.random.default_rng(seed)
        self.found, self.near, self.read_at, self.drawn, self.turn = [], [], 0.0, [], seed * 10**6
        self.weights = Weights(leaf=0.5)

    def refresh(self):
        """Takes in what the search has found since; its habits shape the drawn programs."""
        if self.path is None or time.time() - self.read_at < 120:
            return
        self.read_at = time.time()
        try:
            with open(self.path) as handle:
                stored = json.load(handle)
        except (OSError, ValueError):
            return
        self.found = [(tuple(t), p) for t, p in stored["found"]]
        self.near = [(tuple(t), p) for t, p in stored["near"]]
        programs = [p for _, p in self.found]
        if len(programs) >= 50:
            sample = self.rng.sample(programs, min(3000, len(programs)))
            shapes = [t for _, t in templates(sample, 40)]
            self.weights = Weights(shapes, leaf=0.5).learned(Weights.counts(programs), 60.0)

    def draw(self):
        """Programs too long for the shelf; one that has a shorter twin on the shelf is taught as the twin."""
        while not self.drawn:
            self.turn += 1
            texts, rows = draw_many(self.weights, 20_000, self.turn, 40)
            best = {}
            for text, row in zip(texts, rows.tolist()):
                row = tuple(row)
                if worth_learning(row) and len(text) <= MOST_PROGRAM and len(text) < len(best.get(row, "x" * 99)):
                    best[row] = text
            if not best:
                continue
            twins = self.shelf.shorter(np.array(list(best), np.int64))
            self.drawn = [(row, text) for (row, text), twin in zip(best.items(), twins) if twin < 0]
            self.rng.shuffle(self.drawn)
        return self.drawn.pop()

    def pair(self):
        while True:
            u = self.rng.random()
            real = min(0.35, len(self.found) / 20_000)
            if u < real:
                row, text = self.rng.choice(self.found)
            elif u < real + (0.15 if self.near else 0):
                row, text = self.rng.choice(self.near)
            elif u < 0.55:
                entries = self.shelf.entries
                # half evenly, half with preference for the short ones
                place = int(len(entries) * (self.rng.random() if self.rng.random() < 0.5 else self.rng.random() ** 4))
                entry = int(entries[place])
                row, text = tuple(self.shelf.table.values[entry].tolist()), self.shelf.listing.text(entry)
            else:
                row, text = self.draw()
            if len(text) <= MOST_PROGRAM and key(row) not in self.forbidden:
                return prompt_ids(row), program_ids(text)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, shelf, forbidden, path, batch, seed):
        self.shelf, self.forbidden, self.path, self.batch, self.seed = shelf, forbidden, path, batch, seed

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        maker = Maker(self.shelf, self.forbidden, self.seed * 100 + (worker.id if worker else 0) + 1, self.path)
        while True:
            maker.refresh()
            pairs = sorted((maker.pair() for _ in range(self.batch)), key=lambda p: len(p[0]) + len(p[1]))
            width = len(pairs[-1][0]) + len(pairs[-1][1])
            x = np.zeros((len(pairs), width), np.int64)
            y = np.zeros((len(pairs), width), np.int64)
            for row, (head, body) in enumerate(pairs):
                x[row, : len(head) + len(body)] = head + body
                y[row, len(head) : len(head) + len(body)] = body  # only the program is scored
            yield torch.from_numpy(x[:, :-1]), torch.from_numpy(y[:, 1:])


# ---- search and judging ----------------------------------------------------------------------------
def fits(terms, text):
    """All known terms, not only the shown ones."""
    return max(map(abs, terms)) < BIG and lang3.agrees(text, terms) == len(terms)


def by_length(rows):
    groups = {}
    for place, terms in enumerate(rows):
        if max(map(abs, terms[:SHOWN])) < BIG:
            ids = prompt_ids(terms)
            groups.setdefault(len(ids), []).append((place, ids))
    return groups


def answers(net, batch, tries, temperature):
    """(place, program, its 12 terms) of all different programs written for a batch of equally long prompts."""
    made = []
    for (place, _), texts in zip(batch, propose(net, [ids for _, ids in batch], tries, temperature)):
        made += [(place, text) for text in {program_of(ids) for ids in texts}]
    rows = values_of([text for _, text in made])
    return [(place, text, tuple(row)) for (place, text), row in zip(made, rows.tolist())]


def at_once(group):
    """How many programs may be written together for prompts of this length: a card has 16 GB."""
    return min(3072, 400_000 // (len(group[0][1]) + MOST_PROGRAM))


def judge(net, rows, tries, seconds=10**9):
    """For each row the shortest program that fits the 12 shown terms is the answer, right or false."""
    net.eval()
    right, false, began, judged = {}, [], time.time(), 0
    for group in by_length(rows).values():
        size = max(1, at_once(group) // tries)
        for k in range(0, len(group), size):
            if time.time() - began > seconds:
                break
            best = {}
            for place, text, row in answers(net, group[k : k + size], tries, 1.0):
                if row == tuple(rows[place][:SHOWN]) and len(text) < len(best.get(place, "x" * 99)):
                    best[place] = text
            judged += len(group[k : k + size])
            for place, text in best.items():
                if fits(rows[place], text):
                    right[place] = text
                else:
                    false.append(place)
    return {"rows": len(rows), "judged": judged, "tries": tries, "right": right, "false": sorted(false),
            "seconds": round(time.time() - began)}


class Finds:
    """Right programs for practice sequences, the shortest of each, and other sensible programs written on the way."""

    MOST_NEAR = 200_000

    def __init__(self, rows, forbidden, path):
        self.rows, self.forbidden, self.path = rows, forbidden, path
        self.places, self.right, self.near = {}, {}, {}
        for place, terms in enumerate(rows):
            self.places.setdefault(tuple(terms[:SHOWN]), []).append(place)

    def offer(self, text, row):
        """A program counts for every practice sequence that begins as it does, whichever it was written for."""
        new = 0
        for place in self.places.get(row, ()):
            if len(text) < len(self.right.get(place, "x" * 99)) and fits(self.rows[place], text):
                new += place not in self.right
                self.right[place] = text
        if row not in self.places and worth_learning(row) and len(text) < len(self.near.get(row, "x" * 99)):
            if key(row) not in self.forbidden:
                self.near[row] = text
                if len(self.near) > self.MOST_NEAR:
                    self.near.pop(next(iter(self.near)))
        return new

    def save(self):
        import os

        made = {"found": [(self.rows[p][:SHOWN], t) for p, t in self.right.items()], "near": list(self.near.items())}
        with open(self.path + ".part", "w") as handle:
            json.dump(made, handle)
        os.replace(self.path + ".part", self.path)
