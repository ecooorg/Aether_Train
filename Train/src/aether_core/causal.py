from collections import defaultdict

class CausalModel:
    """Tracks interventions separately; this is not causal discovery."""
    def __init__(self): self.interventions=defaultdict(lambda:[0,0])
    def record_intervention(self,action,success):
        row=self.interventions[str(action)]; row[0]+=1; row[1]+=int(bool(success))
    def intervention_rate(self,action):
        n,s=self.interventions[str(action)]; return s/n if n else None
    def report(self):
        return {k:{"trials":v[0],"successes":v[1],"rate":v[1]/v[0] if v[0] else None} for k,v in self.interventions.items()}
