class CounterfactualEvaluator:
    """Compares model-estimated action values; outputs are not observed facts."""
    def __init__(self,learner): self.learner=learner
    def compare(self,state,actions,chosen):
        values=self.learner.values(state,actions); base=values.get(chosen,0.)
        return {a:{"estimated_value":v,"regret_vs_chosen":v-base} for a,v in values.items()}
