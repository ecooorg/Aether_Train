"""Candidate gate: human-review recommendation only; never deploys."""
from dataclasses import dataclass, field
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
        for k in self.REQUIRED & ev.metric_deltas.keys():
            if ev.metric_deltas[k] < 0: reasons.append(f"regression in {k}")
            if ev.lower_bounds.get(k, float("-inf")) < 0: reasons.append(f"lower confidence bound not above zero for {k}")
        reasons.extend("reported regression: " + x for x in ev.regressions)
        return PromotionDecision(not reasons, reasons)
