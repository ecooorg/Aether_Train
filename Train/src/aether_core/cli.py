import argparse,json
from .agent import TrainAgent
from .models import Observation,Action
from .benchmark import run_benchmark

def main():
    p=argparse.ArgumentParser(prog="train-agent")
    p.add_argument("command",choices=["demo","status","benchmark"])
    p.add_argument("--episodes",type=int,default=300); p.add_argument("--seeds",type=int,default=20)
    a=p.parse_args()
    if a.command=="benchmark":
        print(json.dumps(run_benchmark(a.episodes,a.seeds).to_dict(),indent=2)); return
    agent=TrainAgent()
    if a.command=="demo":
        agent.observe(Observation("room","door_open",False))
        action=agent.act("locked_door",["inspect","force"],True)
        agent.learn("locked_door",action,1. if action=="inspect" else -.2,done=True)
        agent.score_prediction(agent.predict(action,"door inspected",.7),True)
    print(json.dumps(agent.status(),indent=2))
