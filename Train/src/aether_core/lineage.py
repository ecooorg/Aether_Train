import json
from pathlib import Path
from .skills import Skill

class LineageStore:
    """Versioned explicit inheritance of learned policy and procedural skills."""
    def __init__(self,path): self.path=Path(path)
    def save(self,generation,parent,learner,skills,metrics):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        record={"generation":generation,"parent":parent,"policy":learner.export_policy(),
                "skills":skills.export(),"metrics":dict(metrics)}
        self.path.write_text(json.dumps(record,sort_keys=True,indent=2),encoding="utf-8"); return record
    def inherit(self,learner,skills):
        if not self.path.exists(): return False
        r=json.loads(self.path.read_text(encoding="utf-8")); learner.import_policy(r.get("policy",{}))
        for x in r.get("skills",[]): skills.skills[x["name"]]=Skill(**x)
        return True
