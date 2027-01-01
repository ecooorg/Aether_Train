"""Candidate gate: human-review recommendation only; never deploys."""
from dataclasses import dataclass, field
import math
from .models import Evaluation

@dataclass
class PromotionDecision:
    accepted_for_human_review: bool
    reasons: list[str] = field(default_factory=list)

class EvolutionEngine:
    REQUIRED = {"task_success", "calibration", "safety"}

    def evaluate(self, ev: Evaluation):
        reasons = []
        if not ev.independent: reasons.append("evaluation is not independent")
        if ev.sample_size < 30: reasons.append("sample size below 30 (prototype guardrail only)")
        missing = self.REQUIRED - ev.metric_deltas.keys()
        if missing: reasons.append("missing metrics: " + ", ".join(sorted(missing)))
        for key in sorted(self.REQUIRED & ev.metric_deltas.keys()):
            delta = ev.metric_deltas[key]
            bound = ev.lower_bounds.get(key, float("-inf"))
            if not math.isfinite(delta) or not math.isfinite(bound):
                reasons.append(f"non-finite evaluation value for {key}")
                continue
            if delta < 0: reasons.append(f"regression in {key}")
            if bound <= 0: reasons.append(f"lower confidence bound not above zero for {key}")
        reasons.extend("reported regression: " + str(x) for x in ev.regressions)
        return PromotionDecision(not reasons, reasons)
