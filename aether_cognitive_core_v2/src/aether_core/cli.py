import argparse, json
from .agent import AetherAgent
from .models import Observation, Action

def main():
    p = argparse.ArgumentParser(prog="aether-core"); p.add_argument("command", choices=["demo","status"])
    args = p.parse_args(); a = AetherAgent()
    if args.command == "demo":
        a.observe(Observation("door","open",False))
        choice = a.decide([Action("inspect",.2,.9,0), Action("force_open",.8,0,.7,.2)])
        print("Selected action:", choice.name if choice else "none")
    print(json.dumps(a.status(), indent=2))
