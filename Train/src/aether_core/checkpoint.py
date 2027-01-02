"""Checksummed, atomic persistence for the complete useful Train learning state."""
from __future__ import annotations
import json, os
from hashlib import sha256
from pathlib import Path
from .models import Observation, canonical
from .skills import Skill

SCHEMA_VERSION = 1

def _tuplify(value):
    if isinstance(value,list): return tuple(_tuplify(x) for x in value)
    if isinstance(value,dict): return {k:_tuplify(v) for k,v in value.items()}
    return value

def save_agent_checkpoint(agent,path,metadata=None):
    body={"schema_version":SCHEMA_VERSION,"metadata":dict(metadata or {}),
          "learner":{"alpha":agent.learner.alpha,"gamma":agent.learner.gamma,"epsilon":agent.learner.epsilon,
                     "policy":agent.learner.export_policy(),
                     "replay":[[s,a,r,ns,list(na),d] for s,a,r,ns,na,d in agent.learner.replay_buffer]},
          "episodes":[r.payload for r in agent.episodic.records()],"skills":agent.skills.export(),
          "outcomes":[[s,a,n,success] for (s,a),(n,success) in agent.outcomes.counts.items()],
          "causal":[[g,a,n,s] for (g,a),(n,s) in agent.causal.groups.items()],
          "curriculum":{k:[int(v[0]),float(v[1])] for k,v in agent.curriculum.stats.items()},
          "counters":{"episodes_run":agent.episodes_run,"learning_steps":agent.learning_steps}}
    envelope={"record":body,"digest":sha256(canonical(body).encode()).hexdigest()}
    target=Path(path); target.parent.mkdir(parents=True,exist_ok=True); temporary=target.with_name(target.name+".tmp")
    try:
        with temporary.open("w",encoding="utf-8") as stream:
            json.dump(envelope,stream,sort_keys=True,separators=(",",":"),ensure_ascii=False); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary,target)
    finally:
        if temporary.exists(): temporary.unlink()
    return {"path":str(target),"digest":envelope["digest"],"episodes":len(body["episodes"]),"policy_entries":len(body["learner"]["policy"]),"replay_entries":len(body["learner"]["replay"])}

def load_agent_checkpoint(agent,path):
    envelope=json.loads(Path(path).read_text(encoding="utf-8")); body=envelope.get("record")
    if not isinstance(body,dict) or envelope.get("digest")!=sha256(canonical(body).encode()).hexdigest(): raise ValueError("Agent checkpoint integrity check failed")
    if body.get("schema_version")!=SCHEMA_VERSION: raise ValueError("Unsupported agent checkpoint schema")
    learner=body.get("learner",{}); policy=learner.get("policy",{}); replay=learner.get("replay",[])
    episodes=body.get("episodes",[]); skill_rows=body.get("skills",[])
    if not isinstance(policy,dict) or not all(isinstance(x,list) and len(x)==4 for x in body.get("outcomes",[])): raise ValueError("Invalid checkpoint structure")
    probe=type(agent.learner)(alpha=float(learner["alpha"]),gamma=float(learner["gamma"]),epsilon=float(learner["epsilon"]),seed=0)
    probe.import_policy(policy)
    parsed_replay=[]
    for row in replay:
        if not isinstance(row,list) or len(row)!=6: raise ValueError("Invalid replay entry")
        st,ac,reward,nst,na,done=row
        parsed_replay.append((_tuplify(st),_tuplify(ac),float(reward),_tuplify(nst),tuple(_tuplify(na)),bool(done)))
    parsed_episodes=[Observation(**row) for row in episodes]; parsed_skills=[Skill(row["name"],_tuplify(row["preconditions"]),row["action"],_tuplify(row["effects"]),int(row.get("attempts",0)),int(row.get("successes",0)),list(row.get("provenance",[]))) for row in skill_rows]
    for row in body.get("outcomes",[])+body.get("causal",[]):
        if len(row)!=4 or int(row[2])<0 or not 0<=int(row[3])<=int(row[2]): raise ValueError("Invalid checkpoint statistics")
    agent.learner.alpha=probe.alpha; agent.learner.gamma=probe.gamma; agent.learner.epsilon=probe.epsilon; agent.learner.q=probe.q
    agent.learner.replay_buffer.clear(); agent.learner.replay_buffer.extend(parsed_replay)
    from .memory import EpisodicMemory
    agent.episodic=EpisodicMemory()
    for obs in parsed_episodes: agent.episodic.append(obs)
    agent.skills.skills={skill.name:skill for skill in parsed_skills}; agent.outcomes.counts.clear()
    for st,ac,n,success in body.get("outcomes",[]): agent.outcomes.counts[(str(st),str(ac))]=[int(n),int(success)]
    agent.causal.groups.clear(); agent.causal.interventions.clear()
    for group,action,n,success in body.get("causal",[]):
        agent.causal.groups[(str(group),str(action))]=[int(n),int(success)]; total=agent.causal.interventions[str(action)]; total[0]+=int(n); total[1]+=int(success)
    agent.curriculum.stats.clear()
    for key,value in body.get("curriculum",{}).items(): agent.curriculum.stats[key]=[int(value[0]),float(value[1])]
    counters=body.get("counters",{}); agent.episodes_run=int(counters.get("episodes_run",0)); agent.learning_steps=int(counters.get("learning_steps",0))
    return {"loaded":True,"episodes":len(parsed_episodes),"policy_entries":len(probe.q),"replay_entries":len(parsed_replay),"skills":len(parsed_skills),"metadata":body.get("metadata",{})}