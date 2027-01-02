"""Train's independent adapter for the frozen Aether island benchmark.

The island owns physics and execution. This module sees only the same senses and actions as any contestant.
It uses TrainAgent for policy learning, replay, memory, hypotheses and skills, plus a small feature-tree
inducer over transitions observed by Train itself. It does not import Aether's Explorer/Model learner.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
import math
import random

from aether_core import Observation, TrainAgent
from . import world as w
from .bench import operations, plan
from .physics import COOKED, FIRED, TWO_HANDED, VERBS, Thing

DIRECTIONS = tuple(w.DIRS.items())
PLACE_LABELS = {"shelter", "spring", "pond", "soil", "gate", "gate open", "basin",
                "basin full", "cave", "kiln", "kiln site", "bog", "bog ready", "pit", "shelf"}


def _entropy(labels):
    counts = Counter(labels)
    total = len(labels)
    if not total:
        return 0.0
    return 1.0 - sum((n / total) ** 2 for n in counts.values())


def _tree(rows, labels, attrs, depth=0):
    """Small deterministic categorical CART tree; returns node and empirical leaf confidence."""
    counts = Counter(labels)
    majority, support = counts.most_common(1)[0]
    confidence = support / len(labels)
    if len(counts) == 1 or not attrs or depth >= 8:
        return ("leaf", majority, confidence)
    parent = _entropy(labels)
    best = None
    for attr in attrs:
        groups = defaultdict(list)
        for row, label in zip(rows, labels):
            groups[row[attr]].append(label)
        if len(groups) < 2:
            continue
        impurity = sum(len(group) / len(labels) * _entropy(group) for group in groups.values())
        gain = parent - impurity
        candidate = (gain, -attr, attr, groups)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    if best is None or best[0] <= 1e-12:
        return ("leaf", majority, confidence)
    attr, branches = best[2], {}
    remaining = tuple(x for x in attrs if x != attr)
    groups = defaultdict(lambda: ([], []))
    for row, label in zip(rows, labels):
        groups[row[attr]][0].append(row)
        groups[row[attr]][1].append(label)
    for value, (subrows, sublabels) in groups.items():
        branches[value] = _tree(subrows, sublabels, remaining, depth + 1)
    return ("split", attr, branches, ("leaf", majority, confidence))


def _predict_tree(node, row):
    while node[0] == "split":
        node = node[2].get(row[node[1]], node[3])
    return node[1], node[2]


def _feature_tree(rows, labels, attrs, own=None):
    """`own` is the input place this output value came from: where several places would explain what was seen, a value
    that stayed as it was explains it better than one copied from another feature."""
    for attr in sorted(attrs, key=lambda attr: attr != own):
        if all(label == row[attr] for row, label in zip(rows, labels)):
            return ("copy", attr, 1.0)
    if len(set(labels)) == 1:
        return ("const", labels[0], 1.0)
    return ("tree", _tree(rows, labels, attrs))


def _predict_feature(node, row):
    if node[0] == "copy":
        return row[node[1]], node[2]
    if node[0] == "const":
        return node[1], node[2]
    return _predict_tree(node[1], row)


class TransitionInducer:
    """Learns action effects from observed transitions, generalising over individual input features."""
    def __init__(self):
        self.samples = defaultdict(list)
        self._cache = {}

    @staticmethod
    def _flat(inputs):
        return tuple(value for thing in inputs for value in thing)

    def record(self, verb, inputs, outputs):
        if not inputs or any(x is None for x in inputs):
            return False
        inputs = tuple(inputs)
        outputs = tuple(outputs)
        key = (verb, self._flat(inputs))
        self.samples[verb] = [row for row in self.samples[verb] if (row[0], self._flat(row[0])) != key]
        self.samples[verb].append((inputs, outputs))
        self._cache.pop(verb, None)
        return True

    def tried(self, verb, inputs):
        key = self._flat(tuple(inputs))
        return any(self._flat(row[0]) == key for row in self.samples.get(verb, ()))

    def _models(self, verb, width):
        cached = self._cache.get(verb)
        if cached is not None:
            return cached
        samples = [row for row in self.samples.get(verb, ()) if len(row[0]) == width]
        if not samples:
            return None
        rows = [self._flat(x) for x, _ in samples]
        attrs = tuple(range(width * 3))
        models = []
        for slot in range(width):
            present = [out[slot] is not None for _, out in samples]
            presence = _tree(rows, present, attrs)
            feature_models = []
            for feature in range(3):
                labels = [out[slot][feature] if out[slot] is not None else None for _, out in samples]
                feature_models.append(_feature_tree(rows, labels, attrs, own=3 * slot + feature))
            models.append((presence, tuple(feature_models)))
        self._cache[verb] = tuple(models)
        return self._cache[verb]

    def predict(self, verb, inputs):
        inputs = tuple(inputs)
        models = self._models(verb, len(inputs))
        if not models:
            return inputs, 0.0
        row = self._flat(inputs)
        outputs, confidences = [], []
        for presence, features in models:
            exists, pc = _predict_tree(presence, row)
            confidences.append(pc)
            if not exists:
                outputs.append(None)
                continue
            values = []
            for feature in features:
                value, confidence = _predict_feature(feature, row)
                values.append(value)
                confidences.append(confidence)
            outputs.append(Thing(*values))
        return tuple(outputs), min(confidences) if confidences else 0.0

    def predict_exact(self, verb, inputs):
        inputs = tuple(inputs)
        key = self._flat(inputs)
        for sample_inputs, outputs in reversed(self.samples.get(verb, ())):
            if len(sample_inputs) == len(inputs) and self._flat(sample_inputs) == key:
                return outputs, 1.0
        return inputs, 0.0

    def corrupt(self, rng):
        for verb, samples in self.samples.items():
            outputs = [row[1] for row in samples]
            rng.shuffle(outputs)
            self.samples[verb] = [(row[0], output) for row, output in zip(samples, outputs, strict=True)]
        self._cache.clear()


class TrainIsland:
    """An island contestant powered by TrainAgent, not by Aether's Explorer implementation."""
    acts = tuple(VERBS)

    def __init__(self, seed: int, memory: bool = True, noise_guard: bool = True,
                 goals: str = "own", rote: bool = False, transfer_skills=None,
                 transfer_domain: str = "near", transfer_rules=None, transfer_read_only: bool = False):
        self.seed = int(seed)
        self.rng = random.Random(f"train-island:{seed}")
        self.exam_rng = random.Random(f"train-island-exam:{seed}")
        self.core = TrainAgent(seed=seed)
        self.transfer_skills = transfer_skills
        self.transfer_domain = str(transfer_domain)
        self.transfer_rules = transfer_rules
        self.transfer_read_only = bool(transfer_read_only)
        self.inducer = TransitionInducer()
        self.memory = bool(memory)
        self.noise_guard = bool(noise_guard)
        self.goals = goals
        self.rote = bool(rote)
        self.changed = False
        self.visited = set()
        self.blocked = set()
        self.blocked_at = {}
        self.seen = {}
        self.flicker = defaultdict(int)
        self.aim = None
        self.food = {}
        self.eaten = None
        self.slips = [0] * w.SLOTS
        self.moves = 0
        self.cell_history = defaultdict(set)
        self.noise_cells = set()
        self.pending = {}
        self.special_visited = set()
        self.last_action = None
        self.before = None
        self.previous_state = None
        self.day = 1
        self._move_costs = defaultdict(lambda: deque(maxlen=30))
        self._baseline_cost = {}
        self._last_action_step = 0
        self._last_forecast = None
        self._update_number = 0
        self._pending_experiment = None

    def _record(self, subject, predicate, value, context=None):
        return self.core.observe(Observation(subject, predicate, value, context=context or {}, source="island"))

    def _flat_state(self, senses):
        bag = tuple(None if x is None else tuple(x) for x in senses["bag"])
        return (senses["at"][0] // 4, senses["at"][1] // 4, senses["day"], bool(senses["night"]),
                senses["warmth"], int(senses["strength"] // 20), bag,
                tuple(sorted(name for name, _ in senses.get("offers", ()))))

    def _action_names(self, actions):
        return [repr(action) for action in actions]

    @staticmethod
    def _transfer_features(senses, action=None):
        """A compact context plus the visible operands of a world-invariant transform."""
        occupied = sum(item is not None for item in senses["bag"])
        features = {
            "night": bool(senses["night"]),
            "occupied_slots": occupied,
            "strength_band": min(3, int(senses["strength"] // 25)),
        }
        if action is not None and isinstance(action, tuple) and action[0] in VERBS:
            slots = action[1:3] if action[0] in TWO_HANDED else action[1:2]
            operands = []
            for slot in slots:
                if not isinstance(slot, int) or not 0 <= slot < len(senses["bag"]):
                    return features
                item = senses["bag"][slot]
                if item is None:
                    return features
                operands.append(tuple(item))
            features["operands"] = tuple(operands)
        return features

    def _record_transfer_evidence(self, action, reward, before):
        """Accumulate evidence only for item transformations, never generic movement or survival actions."""
        if (self.transfer_read_only or self.transfer_skills is None or not isinstance(action, tuple)
                or not action or action[0] not in VERBS):
            return
        features = self._transfer_features(before, action)
        name = f"island:{repr(sorted(features.items()))}:{action!r}"
        evidence_id = f"island:{self.transfer_domain}:{self.seed}:{before.get('step', self._update_number)}:{action!r}"
        self.transfer_skills.record(
            name, features, action, {"utility": "positive-reward"},
            reward > 0, evidence_id, evidence_domain=self.transfer_domain)
        # Promotion is automatic but deliberately conservative: repeated success on
        # at least two distinct world types is required before another island can import it.
        self.transfer_skills.promote(
            name, min_attempts=10, min_success=.9, min_domains=2)

    def _reward_transition(self, senses):
        if self.last_action is None or self.before is None:
            return
        action, before = self.last_action, self.before
        reward = 0.0
        old_bag, new_bag = before["bag"], senses["bag"]
        if senses.get("event") == "pain":
            reward -= 2.0
        if senses.get("event") == "collapsed":
            reward -= 1.0
        if senses["damage"] > before["damage"]:
            reward -= min(2.0, (senses["damage"] - before["damage"]) / 20)
        if senses["strength"] > before["strength"]:
            reward += min(.2, (senses["strength"] - before["strength"]) / 100)
        if action[0] == "move":
            self.moves += 1
            if senses["at"] != before["at"]:
                reward += .04 if senses["at"] not in self.visited else 0.0
                self.visited.add(senses["at"])
            elif senses.get("event") != "collapsed":
                dx, dy = w.DIRS[action[1]]
                blocked_cell = (before["at"][0] + dx, before["at"][1] + dy)
                self.blocked.add(blocked_cell)
                self.blocked_at[blocked_cell] = self.moves
        if action[0] == "take" and new_bag != old_bag:
            reward += .35
        if action[0] in self.acts:
            slots = action[1:]
            inputs = tuple(old_bag[s] for s in slots if 0 <= s < len(old_bag))
            outputs = tuple(new_bag[s] for s in slots if 0 <= s < len(new_bag))
            if inputs and all(x is not None for x in inputs) and len(outputs) == len(inputs):
                if self.inducer.record(action[0], inputs, outputs):
                    if outputs != inputs:
                        reward += .65
                    self._record("rule:" + action[0], "observed_transition",
                                 {"inputs": [list(x) for x in inputs],
                                  "outputs": [None if x is None else list(x) for x in outputs]})
                if self.transfer_rules is not None and not self.transfer_read_only:
                    self.transfer_rules.record(
                        action[0], inputs, outputs, self.transfer_domain,
                        f"rule:{self.transfer_domain}:{self.seed}:{senses.get('step', self._update_number)}:{action!r}")
        if action[0] == "put" and len(action) == 3:
            dx, dy = w.DIRS[action[2]]
            place = (before["at"][0] + dx, before["at"][1] + dy)
            label = before.get("seen", {}).get(place, ())
            if label and label[0] in ("bog", "pit"):
                slot = action[1]
                if 0 <= slot < len(old_bag) and old_bag[slot] is not None:
                    self.pending[label[0]] = old_bag[slot]
        if action[0] == "take" and new_bag != old_bag:
            dx, dy = w.DIRS[action[1]]
            place = (before["at"][0] + dx, before["at"][1] + dy)
            label = before.get("seen", {}).get(place, ())
            kind = "steep" if label and label[0] in ("bog", "bog ready") else (
                "ripen" if label and label[0] in ("shelf", "thing") and "pit" in self.pending else None)
            if kind:
                new_items = [x for x in new_bag if x is not None and x not in old_bag]
                original = self.pending.get("bog" if kind == "steep" else "pit")
                if original is not None and new_items:
                    self.inducer.record(kind, (original,), (new_items[0],))
                    self.pending.pop("bog" if kind == "steep" else "pit", None)
                    reward += .8
        if action[0] == "eat" and len(action) > 1:
            slot = action[1]
            if 0 <= slot < len(old_bag) and old_bag[slot] is not None:
                thing = old_bag[slot]
                key = (thing.colour, thing.surface)
                gain = senses["strength"] - before["strength"]
                old_harm = self.food.get(key, (None, 0))[1]
                self.food[key] = (gain, old_harm)
                self.eaten = (senses["step"], key)
        if (senses.get("event") == "pain" and self.eaten is not None
                and senses["step"] - self.eaten[0] <= 160):
            key = self.eaten[1]
            old_gain = self.food.get(key, (None, 0))[0]
            harm = senses["damage"] - before["damage"]
            self.food[key] = (old_gain, harm)
        state = self._flat_state(senses)
        if self._pending_experiment is not None:
            experiment_id, assignment_index = self._pending_experiment
            experiment = self.core.experiments.items[experiment_id]
            assignment = experiment.assignments[assignment_index]
            outcome = {"success": reward > 0, "reward": reward}
            self.core.record_experimental_outcome(experiment_id, assignment, outcome)
            self.core.causal.record_intervention(
                assignment["arm"], outcome["success"], group=experiment_id)
            observation = Observation(
                "island", "experiment_outcome",
                {"experiment_id": experiment_id, "arm": assignment["arm"],
                 "success": outcome["success"], "reward": reward})
            self.core.observe(observation)
            self.core.hypotheses.assess(experiment.hypothesis_id, observation,
                                        outcome["success"])
            self._pending_experiment = None
        if self.previous_state is not None:
            next_actions = self._candidates(senses)
            try:
                self.core.learn(self.previous_state, action, reward, state, next_actions,
                                done=False, family="island",
                                evidence_domain=f"island-seed:{self.seed}")
            except (ValueError, TypeError):
                pass
        self._record_transfer_evidence(action, reward, before)
        self._update_number += 1
        self._record("island", "transition_feedback",
                     {"action": repr(action), "reward": reward, "step": senses["step"]},
                     {"day": senses["day"]})

    def _update_senses(self, senses):
        for cell, label in senses.get("seen", {}).items():
            old = self.seen.get(cell)
            if label is None:
                self.seen.pop(cell, None)
                continue
            self.cell_history[cell].add(repr(label))
            if (old and old[0] == "thing" and label[0] == "thing"
                    and old[1] != label[1]):
                self.flicker[cell] += 1
                if self.flicker[cell] >= 3:
                    self.noise_cells.add(cell)
            self.seen[cell] = label
        self.visited.add(senses["at"])
        for name, _how in senses.get("offers", ()):
            if name not in self.acts:
                self.acts = (*self.acts, name)
        if self.last_action and self.before and self.last_action[0] == "move":
            direction = self.last_action[1]
            cost = max(0, self.before["strength"] - senses["strength"])
            self._move_costs[direction].append(cost)
            baseline = self._baseline_cost.get(direction)
            if baseline is None and len(self._move_costs[direction]) >= 20:
                self._baseline_cost[direction] = sorted(self._move_costs[direction])[
                    len(self._move_costs[direction]) // 2]
            elif baseline is not None and cost > baseline * 3 + .5:
                self.changed = True
        if self.last_action and self.before and senses.get("event") != "collapsed":
            touched = (set(self.last_action[1:]) if self.last_action[0] in self.acts else set())
            if self.last_action[0] in ("put", "plant", "eat"):
                touched = {self.last_action[1]}
            for slot, (old, new) in enumerate(zip(self.before["bag"], senses["bag"], strict=True)):
                if old is not None and new is None and slot not in touched:
                    self.slips[slot] += 1
                    if self.slips[slot] >= 2:
                        self.changed = True
        for cell, since in list(self.blocked_at.items()):
            if self.moves - since >= 400:
                self.blocked.discard(cell)
                self.blocked_at.pop(cell, None)

    def _path(self, start, target):
        if start == target:
            return None
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            cell, first = queue.popleft()
            for direction, (dx, dy) in DIRECTIONS:
                nxt = (cell[0] + dx, cell[1] + dy)
                if not (0 < nxt[0] < w.SIZE - 1 and 0 < nxt[1] < w.SIZE - 1):
                    continue
                if nxt in visited or nxt in self.blocked:
                    continue
                label = self.seen.get(nxt)
                if label and label[0] in ("thing", "owned", "spring", "pond", "shelter", "soil",
                                            "gate", "gate open", "basin", "basin full", "cave",
                                            "kiln", "kiln site", "bog", "bog ready", "pit", "shelf",
                                            "post a", "post b"):
                    continue
                visited.add(nxt)
                step = direction if first is None else first
                if nxt == target:
                    return step
                queue.append((nxt, step))
        return None

    def _navigate_adjacent(self, senses, target):
        here = senses["at"]
        for direction, (dx, dy) in DIRECTIONS:
            if (here[0] + dx, here[1] + dy) == target:
                return None
        choices = []
        for direction, (dx, dy) in DIRECTIONS:
            cell = (target[0] - dx, target[1] - dy)
            if 0 < cell[0] < w.SIZE - 1 and 0 < cell[1] < w.SIZE - 1 and cell not in self.blocked:
                step = self._path(here, cell)
                if step:
                    choices.append((abs(here[0]-cell[0])+abs(here[1]-cell[1]), step))
        return ("move", min(choices)[1]) if choices else None

    def _visible_items(self, senses):
        items = []
        for cell, label in senses.get("seen", {}).items():
            if (not label or label[0] != "thing"
                    or (self.noise_guard and cell in self.noise_cells)):
                continue
            items.append((abs(cell[0]-senses["at"][0])+abs(cell[1]-senses["at"][1]), cell))
        return sorted(items)

    def _special_target(self, senses, labels):
        for cell, label in self.seen.items():
            if label and label[0] in labels:
                return cell
        return None

    def good_food(self, thing):
        gain, harm = self.food.get((thing.colour, thing.surface), (None, 0))
        return gain is not None and gain > 0 and harm == 0

    def worth_tasting(self, thing):
        return (thing.colour, thing.surface) not in self.food

    def _uncovered(self, verb, inputs):
        if self.inducer.tried(verb, inputs):
            return 0.0
        outputs, confidence = self.inducer.predict(verb, inputs)
        return max(0.0, 1.0 - confidence) + (.3 if outputs != tuple(inputs) else 0.0)

    def _novelty(self, action, senses):
        verb, *slots = action
        inputs = tuple(senses["bag"][slot] for slot in slots)
        if self.goals == "chance":
            return self.rng.random() * .9
        if self.inducer.tried(verb, inputs):
            return 0.0
        outputs, confidence = self.inducer.predict(verb, inputs)
        changes = outputs != inputs
        return 2 * max(0.0, 1.0 - confidence) + .5 * (1.0 - confidence) + (.3 if changes else 0.0)

    def _best_novel_action(self, senses, actions):
        operations = [action for action in actions if action[0] in VERBS]
        if not operations:
            return None
        best = max(operations, key=lambda action: (
            self._novelty(action, senses), self.rng.random()))
        return best if self._novelty(best, senses) > .45 else None

    def _interest(self, thing, bag=()):
        if self.goals == "chance":
            return 2 * self.rng.random()
        score = sum(self._uncovered(verb, (thing,)) for verb in ("heat", "wet"))
        others = [item for item in bag if item is not None and item != thing]
        for verb in TWO_HANDED:
            pairs = [max(self._uncovered(verb, (thing, other)),
                         self._uncovered(verb, (other, thing))) for other in others]
            score += max(pairs, default=1.0)
        score += .5 * self.worth_tasting(thing)
        score += .1 * (thing.surface in (FIRED, COOKED))
        return float(score) + .05

    def _survival_action(self, senses, actions):
        bag = senses["bag"]
        held = [i for i, thing in enumerate(bag) if thing is not None]
        if senses["strength"] < 60:
            for slot in held:
                if self.good_food(bag[slot]) and ("eat", slot) in actions:
                    return ("eat", slot)
        if senses["strength"] < 70:
            for slot in held:
                if self.worth_tasting(bag[slot]) and ("eat", slot) in actions:
                    return ("eat", slot)
        if senses["strength"] < 15 or (senses.get("damage", 0) > 60 and senses.get("night", False)):
            target = self._special_target(senses, {"shelter"})
            move = self._navigate_adjacent(senses, target) if target else None
            return move or ("rest",)
        return None

    def _experiment_actions(self, senses, tried=False):
        """Transformations that can be made here and now; those already tried only with `tried`."""
        bag = senses["bag"]
        occupied = [i for i, item in enumerate(bag) if item is not None]
        actions = []
        for i in occupied:
            for verb in self.acts:
                if verb in TWO_HANDED or verb in ("steep", "ripen"):
                    continue
                if verb == "heat" and not senses["heat"]:
                    continue
                if verb == "wet" and not senses["water"]:
                    continue
                if verb == "smelt" and not senses.get("kiln", False):
                    continue
                inputs = (bag[i],)
                if tried or not self.inducer.tried(verb, inputs):
                    actions.append((verb, i))
        for n, i in enumerate(occupied):
            for j in occupied[n+1:]:
                for verb in TWO_HANDED:
                    if tried or not self.inducer.tried(verb, (bag[i], bag[j])):
                        actions.append((verb, i, j))
        return actions

    def _candidates(self, senses):
        actions = []
        bag = senses["bag"]
        occupied = [i for i, item in enumerate(bag) if item is not None]
        held = {bag[i] for i in occupied}

        if len(occupied) < w.SLOTS:
            for cell, label in self.seen.items():
                if not label or label[0] != "crop":
                    continue
                for direction, (dx, dy) in DIRECTIONS:
                    if (senses["at"][0] + dx, senses["at"][1] + dy) == cell:
                        actions.append(("take", direction))
            for _distance, cell in self._visible_items(senses):
                for direction, (dx, dy) in DIRECTIONS:
                    if (senses["at"][0] + dx, senses["at"][1] + dy) == cell:
                        actions.append(("take", direction))

        if senses["strength"] < 70:
            for slot in occupied:
                if self.good_food(bag[slot]) or self.worth_tasting(bag[slot]):
                    actions.append(("eat", slot))

        actions.extend(self._experiment_actions(senses))

        if occupied and senses.get("offers"):
            offered = {name: how for name, how in senses["offers"]}
            if "smelt" in offered and senses.get("kiln"):
                actions.extend(("smelt", slot) for slot in occupied)
            for verb, place_labels in (("steep", {"bog", "bog ready"}), ("ripen", {"pit"})):
                if verb not in offered:
                    continue
                target = self._special_target(senses, place_labels)
                if target:
                    adjacent = []
                    for direction, (dx, dy) in DIRECTIONS:
                        if (senses["at"][0] + dx, senses["at"][1] + dy) == target:
                            adjacent.append(direction)
                    if adjacent:
                        actions.extend(("put", slot, direction)
                                       for slot in occupied for direction in adjacent)
                    else:
                        move = self._navigate_adjacent(senses, target)
                        if move:
                            actions.append(move)

        if senses["strength"] < 15 or (senses.get("damage", 0) > 60 and senses.get("night", False)):
            actions.append(("rest",))
        if senses["strength"] < 15 or (senses.get("damage", 0) > 60 and senses.get("night", False)):
            shelter = self._special_target(senses, {"shelter"})
            move = self._navigate_adjacent(senses, shelter) if shelter else None
            if move:
                actions.insert(0, move)
            if ("rest",) not in actions:
                actions.append(("rest",))

        if not actions and self.goals == "chance":
            x, y = senses["at"]
            moves = [("move", direction) for direction, (dx, dy) in DIRECTIONS
                     if 0 < x + dx < w.SIZE - 1 and 0 < y + dy < w.SIZE - 1
                     and (x + dx, y + dy) not in self.blocked]
            if moves:
                actions.append(self.rng.choice(moves))

        if not actions and self.goals != "chance":
            # Errands: carry an untried item to the resource that enables its next transformation.
            for verb, label in (("heat", "spring"), ("wet", "pond")):
                if verb == "wet" and senses["night"]:
                    continue
                waiting = [slot for slot in occupied
                           if self._novelty((verb, slot), senses) > .9]
                if waiting:
                    target = self._special_target(senses, {label})
                    move = self._navigate_adjacent(senses, target) if target else None
                    if move:
                        actions.append(move)
                        break

        if not actions and self.goals != "chance" and occupied:
            # Try the island's special places once per carried item.
            for place in ("gate", "basin", "soil"):
                target = self._special_target(senses, {place})
                if target is None:
                    continue
                for slot in occupied:
                    key = (place, bag[slot])
                    if key in self.special_visited:
                        continue
                    side = next((direction for direction, (dx, dy) in DIRECTIONS
                                 if (senses["at"][0] + dx, senses["at"][1] + dy) == target), None)
                    step = None if side else self._navigate_adjacent(senses, target)
                    if side or not step:
                        self.special_visited.add(key)
                    if side:
                        actions.append(("plant" if place == "soil" else "put", slot, side))
                        break
                    if step:
                        actions.append(step)
                        break
                if actions:
                    break

        if not actions and self.goals != "chance":
            # Hold one useful target long enough to reach it instead of oscillating between visible items.
            if self.aim is not None:
                cell, until = self.aim
                label = self.seen.get(cell)
                if (label and label[0] == "thing" and label[1] not in held
                        and senses["step"] < until and len(occupied) < w.SLOTS):
                    side = next((direction for direction, (dx, dy) in DIRECTIONS
                                 if (senses["at"][0] + dx, senses["at"][1] + dy) == cell), None)
                    if side:
                        actions.append(("take", side))
                        self.aim = None
                    else:
                        move = self._navigate_adjacent(senses, cell)
                        if move:
                            actions.append(move)
                else:
                    self.aim = None

            if not actions and len(occupied) < w.SLOTS:
                visible = [row for row in self._visible_items(senses)
                           if self.seen.get(row[1]) and self.seen[row[1]][0] == "thing"]
                ranked = sorted(
                    visible,
                    key=lambda row: self._interest(self.seen[row[1]][1], bag)
                    - .08 * row[0], reverse=True)
                for _distance, cell in ranked[:5]:
                    side = next((direction for direction, (dx, dy) in DIRECTIONS
                                 if (senses["at"][0] + dx, senses["at"][1] + dy) == cell), None)
                    if side:
                        actions.append(("take", side))
                        self.aim = None
                        break
                    move = self._navigate_adjacent(senses, cell)
                    if move:
                        self.aim = (cell, senses["step"] + 40)
                        actions.append(move)
                        break
                    self.seen.pop(cell, None)

            if not actions and len(occupied) == w.SLOTS:
                worth = [self._interest(item, bag) for item in bag]
                worst = min(range(w.SLOTS), key=worth.__getitem__)
                better = any(
                    label and label[0] == "thing"
                    and (not self.noise_guard or cell not in self.noise_cells)
                    and label[1] not in held
                    and self._interest(label[1], bag) > worth[worst] + .3
                    for cell, label in self.seen.items())
                x, y = senses["at"]
                free = [direction for direction, (dx, dy) in DIRECTIONS
                        if 0 < x + dx < w.SIZE - 1 and 0 < y + dy < w.SIZE - 1
                        and (x + dx, y + dy) not in self.seen
                        and (x + dx, y + dy) not in self.blocked]
                if better and free:
                    actions.append(("put", worst, self.rng.choice(free)))

            if not actions:
                candidates = [(abs(x - senses["at"][0]) + abs(y - senses["at"][1]), (x, y))
                              for x in range(1, w.SIZE - 1) for y in range(1, w.SIZE - 1)
                              if (x, y) not in self.visited and (x, y) not in self.blocked]
                for _, cell in sorted(candidates):
                    step = self._path(senses["at"], cell)
                    if step:
                        actions.append(("move", step))
                        break

        if not actions:
            actions = [("rest",)]
        return list(dict.fromkeys(actions))

    def act(self, senses, experiment_id=None, safe_actions=None, max_experiment_risk=0.05):
        if not self.memory and senses["day"] != self.day:
            # Forget learned models and food effects, but retain the world map,
            # navigation history and body-change observations as Aether's forgetful control does.
            self.core = TrainAgent(seed=self.seed + senses["day"])
            self.inducer = TransitionInducer()
            self.food.clear()
            self.eaten = None
            self.previous_state = self._flat_state(self.before) if self.before is not None else None
            self._pending_experiment = None
        self.day = senses["day"]
        self._reward_transition(senses)
        self._update_senses(senses)
        state = self._flat_state(senses)
        self.core.observe(Observation("island", "observation",
                                      {"at": senses["at"], "day": senses["day"], "night": senses["night"],
                                       "bag": [None if x is None else list(x) for x in senses["bag"]],
                                       "offers": list(senses.get("offers", ())) }))
        actions = self._candidates(senses)
        survival_action = self._survival_action(senses, actions)
        inherited = []
        if self.transfer_skills is not None:
            inherited = [skill for skill in self.transfer_skills.transferable(
                legal_actions=actions, min_attempts=5, min_success=.8, min_domains=2)
                if (skill.preconditions.get("state") == state
                    if "state" in skill.preconditions
                    else all(self._transfer_features(senses, skill.action).get(key) == value
                             for key, value in skill.preconditions.items()))]
        # A preregistered experiment may repeat what was tried before: what counts is that the act can be done here.
        probe = (self.core.choose_experimental_action(
                    experiment_id, state, list(dict.fromkeys(
                        [*actions, *self._experiment_actions(senses, tried=True)])), safe_actions, max_experiment_risk)
                 if experiment_id is not None and survival_action is None else None)
        if survival_action is not None:
            chosen = survival_action
            self._pending_experiment = None
        elif probe is not None:
            chosen = probe["action"]
            self._pending_experiment = (experiment_id, probe["assignment"]["index"])
        else:
            self._pending_experiment = None
            policy_action = self.core.act_exploratory(
                state, actions, exploration_weight=.65)
            chosen = policy_action
            novel_action = self._best_novel_action(senses, actions)
            if novel_action is not None:
                state_key = self.core.learner.key(state)
                q_novel = self.core.learner.q.get((state_key, novel_action), 0.0)
                q_policy = self.core.learner.q.get((state_key, policy_action), 0.0)
                novelty_bonus = .2 * self._novelty(novel_action, senses)
                if q_novel + novelty_bonus >= q_policy:
                    chosen = novel_action
            if inherited:
                # Transfer is a prior, not a command: a strong local Q preference can veto it.
                skill_action = inherited[0].action
                state_key = self.core.learner.key(state)
                q_skill = self.core.learner.q.get((state_key, skill_action), 0.0)
                q_chosen = self.core.learner.q.get((state_key, chosen), 0.0)
                if q_skill >= q_chosen - .1:
                    chosen = skill_action
        self.previous_state = state
        self.before = senses
        self.last_action = chosen
        return chosen

    def _apply(self, verb, a, b=None):
        inputs = (a,) if b is None else (a, b)
        if self.transfer_rules is not None and not self.rote:
            shared = self.transfer_rules.predict(
                verb, inputs, target_domain=self.transfer_domain,
                min_trials=3, min_consistency=.9, min_domains=2)
            if shared is not None and shared[1] >= .9:
                outputs, confidence = shared
                local_outputs, local_confidence = self.inducer.predict_exact(verb, inputs)
                if not local_confidence or local_outputs == outputs:
                    return outputs[0], outputs[1] if b is not None else None, "", confidence
        outputs, confidence = (self.inducer.predict_exact(verb, inputs) if self.rote
                                else self.inducer.predict(verb, inputs))
        if confidence <= 0:
            return a, b, "", 0.0
        return outputs[0], outputs[1] if b is not None else None, "", confidence

    def forecast(self, things, target):
        found = plan(things, target, self._apply, 3, verbs=self.acts)
        if found is None:
            return 0.05
        confidence, bench = 1.0, list(things)
        for verb, *slots in found:
            first, second, _, sure = self._apply(verb, *(bench[s] for s in slots))
            confidence *= sure
            for slot, thing in zip(slots, (first, second), strict=False):
                bench[slot] = thing
        return max(.01, min(1.0, confidence))

    def attempt(self, things, target, left):
        found = plan(things, target, self._apply, min(left, 3), verbs=self.acts)
        if found:
            return found[0]
        options = list(operations(things, self.acts))
        if not options:
            raise RuntimeError("no exam operations available")
        rng = random.Random(f"{self.seed}:{tuple(things)}:{target}:{left}")
        return max(options, key=lambda op: (not self.inducer.tried(op[0], tuple(things[i] for i in op[1:])),
                                            rng.random()))

    def design_experiment(self, question, hypothesis, control, treatment,
                          success_metric="success"):
        """Preregister a test; actual execution still requires explicit safe-action ratings."""
        if success_metric not in ("success", "reward"):
            raise ValueError("island experiments support success or reward metrics")
        hypothesis_record = self.core.hypotheses.propose(hypothesis)
        experiment = self.core.experiments.design(
            question, hypothesis_record.id, control, treatment, success_metric)
        self.core.experiments.preregister(experiment.id)
        return experiment.id

    def save_checkpoint(self, path, metadata=None):
        from .checkpoint import save_island_checkpoint
        return save_island_checkpoint(self, path, metadata)

    def load_checkpoint(self, path):
        from .checkpoint import load_island_checkpoint
        return load_island_checkpoint(self, path)

    def keep(self):
        # The shared transfer library belongs to the experiment, not to one life snapshot.
        state = deepcopy({key: value for key, value in self.__dict__.items()
                          if key not in ("transfer_skills", "transfer_rules")})
        state["__shared_transfer_skills_ref__"] = self.transfer_skills
        state["__shared_transfer_rules_ref__"] = self.transfer_rules
        return state

    def restore(self, kept):
        shared_library = kept.get("__shared_transfer_skills_ref__", self.transfer_skills)
        shared_rules = kept.get("__shared_transfer_rules_ref__", self.transfer_rules)
        state = deepcopy({key: value for key, value in kept.items()
                          if key not in ("__shared_transfer_skills_ref__",
                                         "__shared_transfer_rules_ref__")})
        state["transfer_skills"] = shared_library
        state["transfer_rules"] = shared_rules
        self.__dict__.clear()
        self.__dict__.update(state)

    def harm(self, rng):
        self.inducer.corrupt(rng)
        self.core.learner.q.clear()

__all__ = ["TrainIsland", "TransitionInducer"]
