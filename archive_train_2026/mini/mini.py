"""Aether's own sequence-to-program network, trained from nothing on programs the world runs.

One file on purpose: the notebook fetches it and runs it. It needs torch, numpy and the public
Lab (language and engine). The answers are programs in prefix form; the decoder can only write
trees of the language, so no try is spent on broken text.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

SHOWN, TERMS = 12, 15
MOST_DIGITS = 18  # a longer term is written as one mark; the network cannot read it anyway
MOST_PROGRAM = 80  # tokens of a program

# ---- tokens ------------------------------------------------------------------------------------
BINARY = ["add", "sub", "mul", "div", "mod"]
ARITY = {**dict.fromkeys(BINARY, 2), "if": 3, "sum": 1, "prod": 1, "loop": 3}
LEAVES = ["0", "1", "2", "n", "s", "i", *(f"a{k}" for k in range(1, 7)), *(f"f{k}" for k in range(6))]
TEXT = ["<pad>", *"0123456789", "-", ",", "#", "="]
NAMES = [*TEXT, *ARITY, *("P" + leaf for leaf in LEAVES)]
ID = {name: k for k, name in enumerate(NAMES)}
FIRST_PROGRAM = len(TEXT)


def prompt_ids(terms):
    ids = []
    for term in terms[:SHOWN]:
        text = str(term)
        ids += [ID["#"]] if len(text) > MOST_DIGITS else [ID[c] for c in text]
        ids.append(ID[","])
    ids[-1] = ID["="]
    return ids


def program_ids(tree, out):
    """Prefix form of a tree; the arity of every operation is fixed, so no brackets are needed."""
    if not isinstance(tree, tuple):
        out.append(ID[f"P{tree}"])
    elif tree[0] in ("a", "first"):
        out.append(ID[f"P{tree[0][0]}{tree[1]}"])
    else:
        out.append(ID[tree[0]])
        for part in tree[1:]:
            program_ids(part, out)
    return out


def tree_of(ids):
    """The tree of a finished prefix form, or None."""
    place = 0

    def item():
        nonlocal place
        name = NAMES[ids[place]]
        place += 1
        if name in ARITY:
            return (name, *(item() for _ in range(ARITY[name])))
        leaf = name[1:]
        if leaf[0] in "af" and len(leaf) == 2:
            return ("a" if leaf[0] == "a" else "first", int(leaf[1]))
        return int(leaf) if leaf.isdigit() else leaf

    try:
        return item()
    except IndexError:
        return None


class Grammar:
    """Which token may come next, for a whole batch at once.

    A stack per row holds the open places; a place is inside a loop body (1) or not (0). ``loop``
    takes its body first; the body may use s and i and nothing that reads terms or starts a loop.
    """

    def __init__(self, rows, device):
        size = len(NAMES)
        self.arity = torch.zeros(size, dtype=torch.long, device=device)
        inside = torch.zeros(size, dtype=torch.bool, device=device)
        outside = torch.zeros(size, dtype=torch.bool, device=device)
        for name, count in ARITY.items():
            self.arity[ID[name]] = count
            outside[ID[name]] = True
            inside[ID[name]] = name not in ("sum", "prod", "loop")
        for leaf in LEAVES:
            outside[ID["P" + leaf]] = leaf not in ("s", "i")
            inside[ID["P" + leaf]] = not (leaf[0] in "af" and len(leaf) == 2)
        self.allowed = torch.stack([outside, inside])
        self.stack = torch.zeros(rows, MOST_PROGRAM + 4, dtype=torch.long, device=device)
        self.open = torch.ones(rows, dtype=torch.long, device=device)
        self.row = torch.arange(rows, device=device)

    def mask(self, left):
        """``left`` tokens may still be written; when places get short, only small parts remain."""
        flag = self.stack[self.row, (self.open - 1).clamp(min=0)]
        ok = self.allowed[flag]
        room = left - self.open  # tokens beyond one for every open place
        ok = ok & (self.arity[None, :] <= room[:, None])
        done = self.open == 0
        ok[done] = False
        ok[done, ID["<pad>"]] = True
        return ok

    def take(self, token):
        alive = self.open > 0
        top = (self.open - 1).clamp(min=0)
        flag = self.stack[self.row, top]
        count = self.arity[token] * alive
        is_loop = (token == ID["loop"]) & alive
        base = self.open - alive.long()
        for k in range(3):  # the places of the parts; the first part ends on top
            here = count > k
            where = base + k
            value = flag.clone()
            value[is_loop] = 1 if k == 2 else flag[is_loop]
            self.stack[self.row[here], where[here]] = value[here]
        self.open = base + count


# ---- network -----------------------------------------------------------------------------------
SIZES = {  # width, layers, heads
    "micro": (256, 6, 8),  # about 5 million weights, 10 MiB stored
    "mini": (512, 8, 8),  # about 25 million, 50 MiB
    "big": (768, 12, 12),  # about 85 million, 165 MiB
    "tiny-test": (64, 2, 4),
}


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x, past=None):
        rows, length, width = x.shape
        q, k, v = self.qkv(self.n1(x)).view(rows, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if past is not None and past[0] is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        causal = past is None or past[0] is None
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.out(y.transpose(1, 2).reshape(rows, length, width))
        x = x + self.down(F.gelu(self.up(self.n2(x))))
        return x, (k, v)


class Net(nn.Module):
    LONGEST = SHOWN * (MOST_DIGITS + 1) + MOST_PROGRAM + 1

    def __init__(self, size):
        super().__init__()
        width, layers, heads = SIZES[size]
        self.embed = nn.Embedding(len(NAMES), width)
        self.place = nn.Embedding(self.LONGEST, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(NAMES), bias=False)
        self.head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids, past=None, start=0):
        x = self.embed(ids) + self.place.weight[start : start + ids.shape[1]]
        kept = []
        for number, block in enumerate(self.blocks):
            x, keep = block(x, None if past is None else past[number])
            kept.append(keep)
        return self.head(self.norm(x)), kept


@torch.no_grad()
def propose(net, prompts, tries, temperature=1.0):
    """``tries`` programs for each prompt; all prompts must be equally long."""
    device = next(net.parameters()).device
    ids = torch.tensor(prompts, device=device)
    logits, past = net(ids)
    logits = logits[:, -1].repeat_interleave(tries, 0)
    past = [(k.repeat_interleave(tries, 0), v.repeat_interleave(tries, 0)) for k, v in past]
    rows = len(prompts) * tries
    grammar = Grammar(rows, device)
    made = torch.zeros(rows, MOST_PROGRAM, dtype=torch.long, device=device)
    for step in range(MOST_PROGRAM):
        ok = grammar.mask(torch.full((rows,), MOST_PROGRAM - step, device=device))
        scores = logits.float().masked_fill(~ok, -math.inf) / temperature
        token = torch.multinomial(scores.softmax(-1), 1)[:, 0]
        token[::tries] = scores[::tries].argmax(-1)  # the first try is the most likely one
        made[:, step] = token
        grammar.take(token)
        if not bool((grammar.open > 0).any()):
            break
        out, past = net(token[:, None], past, ids.shape[1] + step)
        logits = out[:, -1]
    made = made.tolist()
    return [[[t for t in row if t] for row in made[k : k + tries]] for k in range(0, rows, tries)]


# ---- data --------------------------------------------------------------------------------------
def key(terms):
    return hashlib.sha1(",".join(map(str, terms[:SHOWN])).encode()).hexdigest()


def paths(tree, path=()):
    yield path, tree
    if isinstance(tree, tuple) and tree[0] not in ("a", "first"):
        for i in range(1, len(tree)):
            yield from paths(tree[i], (*path, i))


def put(tree, path, part):
    if not path:
        return part
    i = path[0]
    return (*tree[:i], put(tree[i], path[1:], part), *tree[i + 1 :])


class Maker:
    """Endless training pairs: variations of programs known to be right, and freshly grown ones."""

    def __init__(self, known, forbidden, seed):
        from world.language.engine import evaluate
        from world.language.reader import check

        self.evaluate, self.check = evaluate, check
        self.rng = random.Random(seed)
        self.known = list(known)
        self.parts = [part for tree in self.known[:6000] for _, part in paths(tree)]
        self.forbidden = forbidden

    def grown(self, depth, inside):
        rng = self.rng
        if depth >= 4 or rng.random() < 0.25 + 0.15 * depth:
            leaves = ["n", "n", 1, 1, 2, 2, 0]
            leaves += ["s", "i", "s", "i"] if inside else [("a", 1), ("a", 1), ("a", 2), ("first", 0)]
            return rng.choice(leaves)
        ops = ["add", "add", "mul", "mul", "sub", "div", "mod", "if"]
        if not inside:
            ops += ["loop", "loop", "sum", "prod"]
        op = rng.choice(ops)
        if op == "loop":
            return (op, self.grown(depth + 1, True), self.grown(depth + 1, False), self.grown(depth + 1, False))
        return (op, *(self.grown(depth + 1, inside) for _ in range(ARITY[op])))

    def tree(self):
        rng = self.rng
        way = rng.random()
        if not self.known or way < 0.3:
            return self.grown(0, False)
        tree = rng.choice(self.known)
        if way < 0.4:
            return tree
        for _ in range(1 if way < 0.85 else 2):
            path, _ = rng.choice(list(paths(tree)))
            part = rng.choice(self.parts) if rng.random() < 0.6 else self.grown(2, False)
            tree = put(tree, path, part)
        return tree

    def pair(self):
        """(prompt ids, program ids) of one pair the world confirms."""
        while True:
            tree = self.tree()
            ids = program_ids(tree, [])
            if len(ids) > MOST_PROGRAM:
                continue
            reads_first = any(NAMES[t].startswith("Pf") or NAMES[t].startswith("Pa") for t in ids)
            first = tuple(self.rng.randint(0, 3) for _ in range(6)) if reads_first else ()
            try:
                self.check(tree)
                terms = self.evaluate(tree, TERMS, terms=first).values
            except (ValueError, KeyError, RecursionError):
                continue
            if len(terms) < TERMS or not all(isinstance(v, int) for v in terms) or len(set(terms)) < 4:
                continue
            if sum(len(str(v)) > MOST_DIGITS for v in terms[:SHOWN]) > 2 or key(terms) in self.forbidden:
                continue
            return prompt_ids(terms), ids


def evaluate_body(maker, body):
    """The 15 terms of a made program; None where it needs other first terms than plain ones."""
    for start in ((), (0, 1, 1, 1, 1, 1), (1, 2, 3, 4, 5, 6)):
        try:
            values = maker.evaluate(tree_of(body), TERMS, terms=start).values
        except (ValueError, KeyError, RecursionError):
            continue
        if len(values) == TERMS and len(set(values)) >= 4:
            return list(values)
    return None


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, known, forbidden, found, batch, seed):
        self.known, self.forbidden, self.found, self.batch, self.seed = known, forbidden, found, batch, seed

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        maker = Maker(self.known, self.forbidden, self.seed * 1000 + (worker.id if worker else 0))
        while True:
            pairs = []
            for _ in range(self.batch):
                if self.found and maker.rng.random() < 0.15:  # what the network itself found
                    pairs.append(maker.rng.choice(self.found))
                else:
                    pairs.append(maker.pair())
            pairs.sort(key=lambda p: len(p[0]) + len(p[1]))
            width = len(pairs[-1][0]) + len(pairs[-1][1])
            x = torch.zeros(len(pairs), width, dtype=torch.long)
            y = torch.zeros(len(pairs), width, dtype=torch.long)
            for row, (head, body) in enumerate(pairs):
                line = head + body
                x[row, : len(line)] = torch.tensor(line)
                y[row, len(head) : len(line)] = torch.tensor(body)  # only the program is scored
            yield x[:, :-1], y[:, 1:]


# ---- judging -----------------------------------------------------------------------------------
def judge_rows(net, rows, tries, seconds, temperature=1.0, most_at_once=1024):
    """For each row the first program that fits the shown terms is the answer, right or false."""
    from world.language.engine import evaluate

    groups = {}
    for place, terms in enumerate(rows):
        ids = prompt_ids(terms)
        groups.setdefault(len(ids), []).append((place, ids))
    solved, false, found, done, began = [], [], [], 0, time.time()
    net.eval()
    waiting = [g[k : k + max(1, most_at_once // tries)] for g in groups.values()
               for k in range(0, len(g), max(1, most_at_once // tries))]
    random.Random(len(rows)).shuffle(waiting)
    for batch in waiting:
        if time.time() - began > seconds:
            break
        for (place, ids), answers in zip(batch, propose(net, [ids for _, ids in batch], tries, temperature)):
            done += 1
            terms, shown = rows[place], tuple(rows[place][:SHOWN])
            for answer in answers:
                tree = tree_of(answer)
                if tree is None:
                    continue
                try:
                    values = evaluate(tree, TERMS, terms=shown).values
                except (ValueError, KeyError, RecursionError):
                    continue
                if tuple(values[:SHOWN]) != shown:
                    continue
                if tuple(values[SHOWN:]) == tuple(terms[SHOWN:TERMS]):
                    solved.append(place)
                    found.append((ids, answer))
                else:
                    false.append(place)
                break
    result = {"rows": len(rows), "judged": done, "tries": tries, "solved": sorted(solved),
              "false": sorted(false), "solved_first_100": sum(p < 100 for p in solved),
              "seconds": round(time.time() - began)}
    return result, found
