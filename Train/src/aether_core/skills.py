from dataclasses import dataclass,field

@dataclass
class Skill:
    name:str
    preconditions:dict
    action:str
    effects:dict
    attempts:int=0
    successes:int=0
    provenance:list[str]=field(default_factory=list)
    @property
    def success_rate(self): return self.successes/self.attempts if self.attempts else 0.

class SkillLibrary:
    def __init__(self): self.skills={}
    def record(self,name,state,action,effects,success,evidence_id):
        s=self.skills.get(name)
        if s is None: s=Skill(name,dict(state),action,dict(effects)); self.skills[name]=s
        s.attempts+=1; s.successes+=int(bool(success)); s.provenance.append(evidence_id); return s
    def retrieve(self,state):
        found=[s for s in self.skills.values() if all(state.get(k)==v for k,v in s.preconditions.items())]
        return sorted(found,key=lambda s:(s.success_rate,s.attempts),reverse=True)
    def export(self):
        return [{"name":s.name,"preconditions":s.preconditions,"action":s.action,"effects":s.effects,
                 "attempts":s.attempts,"successes":s.successes,"provenance":s.provenance} for s in self.skills.values()]
