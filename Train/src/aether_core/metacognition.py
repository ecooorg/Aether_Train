"""Confidence calibration and randomized, preregistered experiments."""
from dataclasses import dataclass, field
import math
import random
from collections import defaultdict
from .models import new_id


@dataclass
class Entry:
    confidence: float
    correct: bool


class SelfModel:
    def __init__(self):
        self.entries = []

    def record(self, prediction, correct):
        if not 0 <= prediction.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        self.entries.append(Entry(float(prediction.confidence), bool(correct)))

    @property
    def count(self):
        return len(self.entries)

    def brier_score(self):
        return sum((e.confidence-float(e.correct))**2 for e in self.entries)/len(self.entries) if self.entries else None

    def accuracy(self):
        return sum(e.correct for e in self.entries)/len(self.entries) if self.entries else None

    def calibration_gap(self, bins=5):
        if bins < 1:
            raise ValueError("bins must be positive")
        if not self.entries:
            return None
        gap, n = 0., len(self.entries)
        for i in range(bins):
            lo, hi = i/bins, (i+1)/bins
            group = [e for e in self.entries if lo <= e.confidence < hi or (i == bins-1 and e.confidence == 1)]
            if group:
                c = sum(e.confidence for e in group)/len(group)
                a = sum(e.correct for e in group)/len(group)
                gap += len(group)/n*abs(c-a)
        return gap


@dataclass
class Experiment:
    question: str
    hypothesis_id: str
    control: str
    treatment: str
    success_metric: str
    preregistered: bool = False
    id: str = field(default_factory=new_id)
    outcomes: list[dict] = field(default_factory=list)
    assignments: list[dict] = field(default_factory=list)


class ExperimentEngine:
    """Balanced randomized assignment within observed context strata."""
    def __init__(self, seed=0):
        self.items = {}
        self.rng = random.Random(seed)

    def design(self, question, hypothesis_id, control, treatment, success_metric):
        if control == treatment or not success_metric:
            raise ValueError("experiments require distinct arms and a success metric")
        e = Experiment(question, hypothesis_id, control, treatment, success_metric)
        self.items[e.id] = e
        return e

    def preregister(self, eid):
        e = self.items[eid]
        if e.outcomes or e.assignments:
            raise ValueError("Cannot preregister after assignments or outcomes")
        e.preregistered = True
        return e

    def assign(self, eid, context):
        """Randomize control/treatment, balancing counts separately within each context."""
        e = self.items[eid]
        if not e.preregistered:
            raise ValueError("Preregister before assigning interventions")
        key = repr(context)
        counts = defaultdict(int)
        for row in e.assignments:
            if row["context_key"] == key:
                counts[row["arm"]] += 1
        if counts[e.control] < counts[e.treatment]:
            arm = e.control
        elif counts[e.treatment] < counts[e.control]:
            arm = e.treatment
        else:
            arm = self.rng.choice((e.control, e.treatment))
        assignment = {"index": len(e.assignments), "context": context,
                      "context_key": key, "arm": arm}
        e.assignments.append(assignment)
        return arm

    def assign_safe(self, eid, context, legal_actions, safe_actions, max_risk=0.05):
        """Assign only if both preregistered arms are legal and explicitly below the risk limit.

        safe_actions must map each action to an environment-supplied risk score in [0, 1].
        Missing or non-mapping safety declarations fail closed. If either arm is missing
        or too risky, no assignment is made.
        """
        if (isinstance(max_risk, bool) or not isinstance(max_risk, (int, float))
                or not math.isfinite(max_risk) or not 0 <= max_risk <= 1):
            return None
        e = self.items[eid]
        if not isinstance(safe_actions, dict) or legal_actions is None:
            return None
        legal = set(legal_actions)
        risks = safe_actions
        for action in (e.control, e.treatment):
            risk = risks.get(action)
            if (action not in legal or isinstance(risk, bool)
                    or not isinstance(risk, (int, float)) or not math.isfinite(risk)):
                return None
            if not 0 <= risk <= max_risk:
                return None
        arm = self.assign(eid, context)
        return next(row for row in reversed(e.assignments) if row["arm"] == arm
                    and row["context_key"] == repr(context))

    def record_assignment_outcome(self, eid, assignment, outcome):
        """Record an outcome for an existing randomized assignment without re-randomizing."""
        e = self.items[eid]
        if not e.preregistered:
            raise ValueError("Preregister before recording outcomes")
        index = assignment.get("index") if isinstance(assignment, dict) else None
        if not isinstance(index, int) or not 0 <= index < len(e.assignments):
            raise ValueError("Unknown experiment assignment")
        if e.assignments[index] != assignment:
            raise ValueError("Experiment assignment does not match the preregistered record")
        if any(row.get("assignment_index") == index for row in e.outcomes):
            raise ValueError("Experiment assignment outcome already recorded")
        e.outcomes.append({"assignment_index": index, "context": assignment["context"],
                           "arm": assignment["arm"], "outcome": dict(outcome)})
        return e.outcomes[-1]

    def record_trial(self, eid, context, outcome):
        e = self.items[eid]
        arm = self.assign(eid, context)
        e.outcomes.append({"assignment_index": len(e.assignments) - 1,
                           "context": context, "arm": arm, "outcome": dict(outcome)})
        return arm

    def record(self, eid, outcome):
        e = self.items[eid]
        if not e.preregistered:
            raise ValueError("Preregister before recording outcomes")
        e.outcomes.append(dict(outcome))

    def summary(self, eid, min_samples=3):
        """Report pooled and context-stratified estimates after adequate observations."""
        if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        e = self.items[eid]
        groups = {e.control: [], e.treatment: []}
        strata = defaultdict(lambda: {e.control: [], e.treatment: []})
        import math
        for row in e.outcomes:
            arm = row.get("arm")
            if arm not in groups or "outcome" not in row:
                continue
            value = row["outcome"].get(e.success_metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                continue
            value = float(value)
            groups[arm].append(value)
            strata[str(row.get("context_key", "<missing>"))][arm].append(value)

        result = {"control_n": len(groups[e.control]),
                  "treatment_n": len(groups[e.treatment])}
        if (len(groups[e.control]) < min_samples
                or len(groups[e.treatment]) < min_samples):
            return result | {"ready": False, "required_per_arm": min_samples}

        def mean(values):
            return sum(values) / len(values)

        def variance(values):
            centre = mean(values)
            return sum((value - centre) ** 2 for value in values) / (len(values) - 1) if len(values) > 1 else 0.0

        control_mean = mean(groups[e.control])
        treatment_mean = mean(groups[e.treatment])
        difference = treatment_mean - control_mean
        se = math.sqrt(variance(groups[e.treatment]) / len(groups[e.treatment]) +
                       variance(groups[e.control]) / len(groups[e.control]))

        context_rows = []
        weighted_differences = []
        weighted_variances = []
        total_weight = 0
        unpaired_contexts = []
        for context_key, arms in sorted(strata.items()):
            control_values, treatment_values = arms[e.control], arms[e.treatment]
            row = {"context_key": context_key, "control_n": len(control_values),
                   "treatment_n": len(treatment_values)}
            if control_values and treatment_values:
                row["control_mean"] = mean(control_values)
                row["treatment_mean"] = mean(treatment_values)
                row["difference"] = row["treatment_mean"] - row["control_mean"]
                weight = len(control_values) + len(treatment_values)
                weighted_differences.append(weight * row["difference"])
                weighted_variances.append(
                    weight ** 2 * (variance(control_values) / len(control_values) +
                                   variance(treatment_values) / len(treatment_values)))
                total_weight += weight
            else:
                unpaired_contexts.append(context_key)
            context_rows.append(row)

        stratified_difference = (sum(weighted_differences) / total_weight
                                 if total_weight else None)
        stratified_interval = None
        if total_weight:
            stratified_se = math.sqrt(sum(weighted_variances)) / total_weight
            stratified_interval = [
                stratified_difference - 1.96 * stratified_se,
                stratified_difference + 1.96 * stratified_se,
            ]
        return result | {
            "ready": True,
            "control_mean": control_mean,
            "treatment_mean": treatment_mean,
            "difference": difference,
            "approx_95_interval": [difference - 1.96 * se, difference + 1.96 * se],
            "context_strata": context_rows,
            "unpaired_contexts": unpaired_contexts,
            "stratified_difference": stratified_difference,
            "stratified_approx_95_interval": stratified_interval,
            "interpretation": (
                "randomized pooled estimate; the stratified estimate uses only contexts "
                "where both arms were observed, so inspect context balance and sample size"
            ),
        }
