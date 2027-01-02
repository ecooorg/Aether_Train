"""Kaggle, two T4, internet, no secrets: the trial of `records/experimenter.md` (at most 2 hours, both forms at once)."""

import os
import subprocess
import sys
import time

LAB, SCHOOL = "3c9f139b79a130fc44df7a5446aba592cba4fd58", "SCHOOL_COMMIT"
MINUTES = 88
START = time.time()


def fetched(name: str, commit: str) -> None:
    subprocess.run(["git", "clone", "-q", f"https://github.com/ecooorg/{name}.git", f"/tmp/{name}"], check=True)
    subprocess.run(["git", "-C", f"/tmp/{name}", "checkout", "-q", commit], check=True)


def started(log: str, *more: str) -> subprocess.Popen:
    line = [sys.executable, "-u", "-m", "school.experimenter", "--reader", "/tmp/Aether_Lab/island/reader.npz", *more]
    return subprocess.Popen(line, cwd="/tmp/Aether_Train", stdout=open(f"/kaggle/working/{log}", "w"),
                            stderr=subprocess.STDOUT, env=os.environ | {"PYTHONPATH": "/tmp/Aether_Lab:."})


def finished(runs: dict) -> bool:
    good = True
    for log, run in runs.items():
        good &= run.wait() == 0
        print(f"=== {log} after {(time.time() - START) / 60:.0f} minutes", flush=True)
        print(open(f"/kaggle/working/{log}").read(), flush=True)
    return good


fetched("Aether_Lab", LAB)
fetched("Aether_Train", SCHOOL)
subprocess.run(["nvidia-smi", "-L"])
FORMS = {"head": ["--gpu", "0"], "whole": ["--gpu", "1", "--whole", "--rate", "2e-4"]}
# a few steps and a small exam first: a fault is to cost minutes, not hours
for more in (["--steps", "20", "--every", "10"], ["--exam", "", "--worlds", "64", "--acts", "2"]):
    runs = {}
    for name, own in FORMS.items():
        saved = f"/kaggle/working/quick-{name}.pt"
        line = [saved if part == "" else part for part in more]
        runs[f"quick-{name}-{more[0][2:]}.log"] = started(f"quick-{name}-{more[0][2:]}.log", *own, *line, "--out", saved)
    if not finished(runs):
        sys.exit("the quick run failed")
trained = {f"train-{name}.log": started(f"train-{name}.log", *own, "--minutes", str(MINUTES), "--every", "250",
                                        "--out", f"/kaggle/working/experimenter-{name}.pt") for name, own in FORMS.items()}
if finished(trained):
    finished({f"exam-{name}.log": started(f"exam-{name}.log", *own, "--exam", f"/kaggle/working/experimenter-{name}.pt",
                                          "--worlds", "128", "--seed", "73") for name, own in FORMS.items()})
