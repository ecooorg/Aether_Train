"""Conservative cross-world transfer of observed item-transition rules."""
from __future__ import annotations

from collections import defaultdict
from .physics import Thing
from aether_core.models import canonical


def _thing_signature(items):
    return tuple(None if item is None else tuple(item) for item in items)


def _restore_things(items):
    return tuple(None if item is None else Thing(*item) for item in items)


class RuleLibrary:
    """A rule transfers only when the same exact transition replicates in multiple worlds."""

    def __init__(self):
        self.rules = {}

    def record(self, verb, inputs, outputs, domain, evidence_id):
        inputs = tuple(inputs)
        outputs = tuple(outputs)
        if (not inputs or len(outputs) != len(inputs)
                or any(item is None for item in inputs)):
            return False
        evidence_id = str(evidence_id)
        key = (str(verb), _thing_signature(inputs))
        rule = self.rules.setdefault(key, {
            "domains": defaultdict(lambda: {"trials": 0, "outcomes": {}}),
            "evidence_ids": set(),
        })
        if evidence_id in rule["evidence_ids"]:
            return False
        rule["evidence_ids"].add(evidence_id)
        row = rule["domains"][str(domain)]
        signature = canonical(_thing_signature(outputs))
        outcome = row["outcomes"].setdefault(signature, {
            "count": 0, "outputs": _thing_signature(outputs)})
        outcome["count"] += 1
        row["trials"] += 1
        return True

    def predict(self, verb, inputs, target_domain=None, min_trials=3,
                min_consistency=0.9, min_domains=2):
        if (min_trials < 1 or min_domains < 2
                or not 0 <= min_consistency <= 1):
            raise ValueError("invalid rule-transfer evidence threshold")
        key = (str(verb), _thing_signature(tuple(inputs)))
        rule = self.rules.get(key)
        if rule is None:
            return None
        eligible = []
        for domain, row in rule["domains"].items():
            if row["trials"] < min_trials:
                continue
            signature, outcome = max(row["outcomes"].items(),
                                     key=lambda pair: pair[1]["count"])
            consistency = outcome["count"] / row["trials"]
            if consistency >= min_consistency:
                eligible.append((domain, signature, outcome, consistency))
        if len(eligible) < min_domains:
            return None
        signatures = {row[1] for row in eligible}
        if len(signatures) != 1:
            return None
        if target_domain is not None and str(target_domain) in rule["domains"]:
            local = rule["domains"][str(target_domain)]
            # A single contradictory local observation is enough to abstain from transfer.
            if any(signature not in signatures and outcome["count"] > 0
                   for signature, outcome in local["outcomes"].items()):
                return None
        output_signature = eligible[0][2]["outputs"]
        confidence = min(row[3] for row in eligible)
        return _restore_things(output_signature), confidence

    def export(self):
        rows = []
        for (verb, inputs), rule in self.rules.items():
            rows.append({
                "verb": verb,
                "inputs": inputs,
                "domains": {
                    domain: {
                        "trials": value["trials"],
                        "outcomes": {
                            signature: {"count": outcome["count"],
                                        "outputs": outcome["outputs"]}
                            for signature, outcome in value["outcomes"].items()
                        },
                    }
                    for domain, value in rule["domains"].items()
                },
                "evidence_ids": sorted(rule["evidence_ids"]),
            })
        return rows

    @classmethod
    def from_export(cls, rows):
        library = cls()
        for row in rows:
            inputs = tuple(None if item is None else tuple(item) for item in row["inputs"])
            key = (str(row["verb"]), inputs)
            domains = defaultdict(lambda: {"trials": 0, "outcomes": {}})
            for domain, value in row["domains"].items():
                trials = int(value["trials"])
                if trials < 0:
                    raise ValueError("invalid transferred rule trial count")
                outcomes = {}
                total = 0
                for signature, outcome in value["outcomes"].items():
                    count = int(outcome["count"])
                    outputs = tuple(None if item is None else tuple(item)
                                    for item in outcome["outputs"])
                    if len(outputs) != len(inputs):
                        raise ValueError("transferred rule input/output arity mismatch")
                    if count < 0:
                        raise ValueError("invalid transferred rule outcome count")
                    outcomes[signature] = {"count": count, "outputs": outputs}
                    total += count
                if total != trials:
                    raise ValueError("transferred rule outcome totals do not match trials")
                domains[str(domain)] = {"trials": trials, "outcomes": outcomes}
            library.rules[key] = {
                "domains": domains,
                "evidence_ids": set(row.get("evidence_ids", [])),
            }
        return library


__all__ = ["RuleLibrary"]
