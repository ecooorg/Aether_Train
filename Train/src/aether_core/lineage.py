import json
from pathlib import Path
from .skills import Skill
from .models import Observation

class LineageStore:
    """Versioned inheritance of policy, skills and episodic evidence."""
    def __init__(self,path): self.path=Path(path)
    def save(self,generation,parent,learner,skills,metrics,episodic=None):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        episodes=[r.payload for r in episodic.records()] if episodic else []
        record={"generation":generation,"parent":parent,"policy":learner.export_policy(),
                "skills":skills.export(),"episodes":episodes,"metrics":dict(metrics)}
        self.path.write_text(json.dumps(record,sort_keys=True,indent=2),encoding="utf-8")
        return record
    def inherit(self,learner,skills,episodic=None):
        if not self.path.exists(): return False
        r=json.loads(self.path.read_text(encoding="utf-8"))
        learner.import_policy(r.get("policy",{}))
        for x in r.get("skills",[]): skills.skills[x["name"]]=Skill(**x)
        if episodic is not None:
            for payload in r.get("episodes",[]):
                episodic.append(Observation(**payload))
        return True
