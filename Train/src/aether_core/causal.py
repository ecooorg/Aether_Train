"""Randomized intervention accounting; not general causal discovery."""
from collections import defaultdict
import math


class CausalModel:
    def __init__(self):
        self.interventions = defaultdict(lambda:[0,0])
        self.groups = defaultdict(lambda:[0,0])

    def record_intervention(self, action, success, group="default"):
        row = self.groups[(str(group), str(action))]
        row[0] += 1
        row[1] += int(bool(success))
        total = self.interventions[str(action)]
        total[0] += 1
        total[1] += int(bool(success))

    def recommend_intervention(self, actions, group="default"):
        """Suggest the least-tested legal action in a group for further study."""
        if not actions:
            return None
        return min(actions, key=lambda action: (
            self.groups[(str(group), str(action))][0],
            self.interventions[str(action)][0], str(action)))

    @staticmethod
    def _wilson(successes, trials, z=1.96):
        if not trials:
            return None
        p = successes / trials
        den = 1 + z*z/trials
        center = (p + z*z/(2*trials)) / den
        margin = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / den
        return [max(0., center-margin), min(1., center+margin)]

    def intervention_rate(self, action):
        n, s = self.interventions[str(action)]
        return s/n if n else None

    def contrast(self, action, control, group="default", min_trials=3):
        """Descriptive within-group contrast; not causal proof without randomization."""
        treated=self.groups[(str(group),str(action))]; baseline=self.groups[(str(group),str(control))]
        if treated[0] < min_trials or baseline[0] < min_trials:
            return {"ready":False,"group":str(group),"action":str(action),"control":str(control),"treated_trials":treated[0],"control_trials":baseline[0]}
        return {"ready":True,"group":str(group),"action":str(action),"control":str(control),
                "treated_trials":treated[0],"control_trials":baseline[0],
                "treated_rate":treated[1]/treated[0],"control_rate":baseline[1]/baseline[0],
                "rate_difference":treated[1]/treated[0]-baseline[1]/baseline[0],
                "interpretation":"observational contrast; confounding is not ruled out"}
    def report(self):
        return {k: {"trials":v[0],"successes":v[1],
                    "rate":v[1]/v[0] if v[0] else None,
                    "wilson_95":self._wilson(v[1],v[0])}
                for k,v in self.interventions.items()}

    def grouped_report(self):
        return {f"{group}:{action}":{"trials":v[0],"successes":v[1],
                "rate":v[1]/v[0] if v[0] else None,
                "wilson_95":self._wilson(v[1],v[0])}
                for (group,action),v in self.groups.items()}
