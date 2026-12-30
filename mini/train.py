"""Trains Aether's own network: learn from programs the world runs, try the open sequences,
learn from what was found, again. Run by mini/aether_mini.ipynb on a free GPU; resumes after a drop.

Everything worth looking at goes to the repository while it runs: loss, solved rows, errors.
"""

import base64
import gzip
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback

import requests
import torch
import torch.nn.functional as F

REPO = "ecooorg/Aether_Train"
LAB_COMMIT = "1b554f94e350a2fa441a251a015e91acff797cc2"
SMOKE = os.environ.get("SMOKE") == "1"
LOCAL = os.environ.get("LOCAL_REPO")  # testing: a folder instead of GitHub
SIZE = os.environ.get("SIZE") or ("tiny-test" if SMOKE else "mini")
ROUNDS = int(os.environ.get("ROUNDS") or (3 if not SMOKE else 2))  # in all, with those already done
TRAIN_SECONDS = 4200 if not SMOKE else 20  # of each round
EXPLORE_SECONDS = 1200 if not SMOKE else 5
FINAL_SECONDS = 1500 if not SMOKE else 10
TOKENS_AT_ONCE = 48_000 if not SMOKE else 800  # padded tokens in a training batch
MOST_ROWS = 768 if not SMOKE else 16
REPORT_EVERY = 300 if not SMOKE else 5
CHECK_EVERY = 1200 if not SMOKE else 8
SAVE_EVERY = int(os.environ.get("SAVE_EVERY") or (900 if not SMOKE else 6))  # every save grows the history
FIRST_SAVE = min(300, SAVE_EVERY)  # a runtime can vanish early; do not wait a whole period for the first save
PART = 20 * 2**20
RUN = "mini-" + time.strftime("%Y%m%d-%H%M", time.gmtime())


# ---- repository --------------------------------------------------------------------------------
def secret():
    if os.environ.get("GH_TOKEN"):
        return os.environ["GH_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("GH_TOKEN")
    except ImportError:
        from google.colab import userdata

        return userdata.get("GH_TOKEN")


TOKEN = None if LOCAL else secret().strip()


def api(method, path, accept="application/vnd.github+json", **options):
    headers = {"Authorization": f"Bearer {TOKEN}", "Accept": accept}
    url = f"https://api.github.com/repos/{REPO}/contents/{path}"
    return requests.request(method, url, headers=headers, timeout=600, **options)


def stored(path):
    """A file of the repository, or None when it is not there."""
    if LOCAL:
        full = os.path.join(LOCAL, path)
        return open(full, "rb").read() if os.path.isfile(full) else None
    answer = api("GET", path, accept="application/vnd.github.raw+json")
    if answer.status_code == 404:
        return None
    answer.raise_for_status()
    return answer.content


def put(path, data, must=False):
    """Writes a file, over an earlier one. A failed upload is tried again and never stops training."""
    if LOCAL:
        full = os.path.join(LOCAL, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(data)
        return True
    status = None
    for attempt in range(4):
        try:
            body = {"message": f"Mini network {RUN}: {path}", "content": base64.b64encode(data).decode()}
            old = api("GET", path, accept="application/vnd.github.object+json")
            if old.status_code == 200:
                body["sha"] = old.json()["sha"]
            status = api("PUT", path, json=body).status_code
            if status in (200, 201):
                print("saved", path, flush=True)
                return True
        except requests.RequestException as error:
            status = type(error).__name__
        time.sleep(5 * (attempt + 1))
    print("NOT saved", path, status, flush=True)
    if must:
        raise SystemExit("The key cannot write to Aether_Train: check the secret GH_TOKEN.")
    return False


def report_errors():
    try:
        shell = get_ipython()  # noqa: F821
    except NameError:
        return

    def handler(shell, kind, value, trace, tb_offset=None):
        shell.showtraceback((kind, value, trace), tb_offset=tb_offset)
        text = "".join(traceback.format_exception(kind, value, trace))[-6000:]
        put(f"results/{RUN}/error-{time.strftime('%H%M%S', time.gmtime())}.txt", text.encode())

    shell.set_custom_exc((Exception,), handler)


# ---- checkpoint: parts first, the list of parts last, two places in turn ------------------------
def save_checkpoint(net, state, folder="checkpoint-mini"):
    blob = io.BytesIO()
    torch.save({name: value.half().cpu() for name, value in net.state_dict().items()}, blob)
    data = blob.getvalue()
    slot = "b" if state.get("slot") == "a" else "a"
    parts = [data[k : k + PART] for k in range(0, len(data), PART)]
    if not all(put(f"{folder}/{slot}/part{number:02d}", part) for number, part in enumerate(parts)):
        return
    listing = {**state, "slot": slot, "parts": len(parts), "size": SIZE,
               "sha256": hashlib.sha256(data).hexdigest()}
    if put(f"{folder}/state.json", json.dumps(listing).encode()):
        state["slot"] = slot


def load_checkpoint(net):
    text = stored("checkpoint-mini/state.json")
    if text is None:
        return {"round": 0, "seconds": 0, "step": 0, "stage": "train"}
    state = json.loads(text)
    if state["size"] != SIZE:
        raise SystemExit(f"The stored network is of size {state['size']}, not {SIZE}.")
    data = b"".join(stored(f"checkpoint-mini/{state['slot']}/part{n:02d}") for n in range(state["parts"]))
    if hashlib.sha256(data).hexdigest() != state["sha256"]:
        raise SystemExit("The stored network is damaged.")
    weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    net.load_state_dict({name: value.float() for name, value in weights.items()})
    print("resuming from round", state["round"] + 1, state["stage"], "after", state["step"], "steps", flush=True)
    return {key: state[key] for key in ("round", "seconds", "step", "stage", "slot")}


# ---- setup -------------------------------------------------------------------------------------
report_errors()
put(f"results/{RUN}/started.json", json.dumps(
    {"run": RUN, "size": SIZE, "gpu": torch.cuda.is_available()}).encode(), must=True)
if not SMOKE and not torch.cuda.is_available():
    raise SystemExit("No GPU: choose the accelerator in the notebook settings and run again.")
if not os.environ.get("LAB"):
    if not os.path.isdir("lab"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ecooorg/Aether_Lab", "lab"], check=True)
    subprocess.run(["git", "-C", "lab", "checkout", "-q", LAB_COMMIT], check=True)
    sys.path.insert(0, "lab")
import mini  # noqa: E402
from world.language.reader import read  # noqa: E402


def lines(path):
    return [json.loads(line) for line in gzip.decompress(stored(path)).decode().splitlines()]


pairs, open_rows, eval_rows = (lines(f"data/{name}.jsonl.gz") for name in ("pairs", "open", "eval"))
if SMOKE:
    pairs, open_rows, eval_rows = pairs[:40], open_rows[:8], eval_rows[:6]
open_rows = [row["t"] for row in open_rows]
eval_rows = [row["t"] for row in eval_rows]
forbidden = set(stored("data/probe_hashes.txt").decode().split())
forbidden |= {mini.key(terms) for terms in eval_rows}
known = []
for row in pairs:
    try:
        tree = read(row["p"])
    except ValueError:
        continue
    if len(mini.program_ids(tree, [])) <= mini.MOST_PROGRAM:
        known.append(tree)
print("known programs", len(known), "open rows", len(open_rows), "eval rows", len(eval_rows), flush=True)

# held-out made pairs: easier than the real rows, they show whether learning happens at all
maker = mini.Maker(known, forbidden, seed=7)
made_rows = []
for _ in range(200 if not SMOKE else 6):
    head, body = maker.pair()
    values = mini.evaluate_body(maker, body)
    if values is not None:
        made_rows.append(values)
forbidden |= {mini.key(terms) for terms in made_rows}

torch.manual_seed(20261227)
device = "cuda" if torch.cuda.is_available() else "cpu"
net = mini.Net(SIZE)
state = load_checkpoint(net)
net.to(device)
text = stored("checkpoint-mini/found.json")
found = [tuple(item) for item in json.loads(text)["found"]] if text else []
text = stored("checkpoint-mini/metrics.json")
metrics = json.loads(text) if text else []
print("weights", sum(p.numel() for p in net.parameters()), "found before", len(found), flush=True)


def note(**values):
    metrics.append({"run": RUN, "time": time.strftime("%H:%M", time.gmtime()), "round": state["round"] + 1,
                    "step": state["step"], **values})
    print(metrics[-1], flush=True)
    put("checkpoint-mini/metrics.json", json.dumps(metrics, separators=(",", ":")).encode())


def check(rows, tries, seconds, label):
    result, _ = mini.judge_rows(net, rows, tries, seconds, most_at_once=1024 if not SMOKE else 16)
    note(check=label, judged=result["judged"], solved=len(result["solved"]), false=len(result["false"]),
         first_100=result["solved_first_100"])
    put(f"results/{RUN}/{label}.json", json.dumps(result).encode())


def batches(number):
    """Pairs of similar length together; a batch never holds more padded tokens than the card takes."""
    stream = mini.Stream(known, forbidden, found, 2048 if not SMOKE else 16, seed=number)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=2, prefetch_factor=4)
    for x, y in loader:
        # rows come sorted by length
        start = 0
        while start < len(x):
            stop = min(start + MOST_ROWS, len(x))
            while True:
                width = int((x[start:stop] != 0).sum(1).max())
                if (stop - start) * width <= TOKENS_AT_ONCE or stop - start <= 1:
                    break
                stop = start + max(1, TOKENS_AT_ONCE // width)
            yield x[start:stop, :width], y[start:stop, :width]
            start = stop


def train_round():
    total = TRAIN_SECONDS
    optim = torch.optim.AdamW(net.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    done_before = state["seconds"]
    began = reported = checked = time.time()
    saved = began - SAVE_EVERY + FIRST_SAVE
    recent, fresh, examples = [], 0, 0
    supply = batches(state["round"] * 1000 + int(done_before))
    while done_before + time.time() - began < total:
        x, y = (t.to(device) for t in next(supply))
        spent = done_before + time.time() - began
        warm = min(1.0, (fresh + 1) / (600 if state["round"] == 0 and done_before == 0 else 100))
        base = 6e-4 * (0.7 ** state["round"])
        for group in optim.param_groups:
            group["lr"] = base * warm * max(0.1, 0.5 * (1 + math.cos(math.pi * spent / total)))
        net.train()
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits, _ = net(x)
            wanted = y != 0
            loss = F.cross_entropy(logits[wanted].float(), y[wanted])
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        state["step"] += 1
        fresh += 1
        examples += len(x)
        recent = (recent + [loss.item()])[-200:]
        now = time.time()
        if now - reported >= REPORT_EVERY:
            reported = now
            note(loss=round(sum(recent) / len(recent), 4), pairs_per_second=round(examples / (now - began)))
        if now - checked >= CHECK_EVERY:
            checked = now
            check(made_rows, 16 if not SMOKE else 2, 60, f"made-{state['round'] + 1}-{state['step']}")
            check(eval_rows[:100], 32 if not SMOKE else 2, 150, f"during-{state['round'] + 1}-{state['step']}")
        if now - saved >= SAVE_EVERY:
            saved = now
            state["seconds"] = done_before + now - began
            save_checkpoint(net, state)
    note(loss=round(sum(recent) / max(1, len(recent)), 4), end_of="train")


def explore():
    """The open sequences the network has not solved yet; what the world confirms is kept for learning."""
    have = {tuple(head) for head, _ in found}
    waiting = [terms for terms in open_rows if tuple(mini.prompt_ids(terms)) not in have]
    random.Random(state["round"]).shuffle(waiting)
    result, new = mini.judge_rows(net, waiting[:40000], 64 if not SMOKE else 2, EXPLORE_SECONDS,
                                  most_at_once=1024 if not SMOKE else 16)
    found.extend(new)
    note(explored=result["judged"], new=len(new), found_in_all=len(found))
    put("checkpoint-mini/found.json", json.dumps({"found": found}, separators=(",", ":")).encode())


while state["round"] < ROUNDS:
    if state["stage"] == "train":
        train_round()
        state.update(stage="explore", seconds=0)
        save_checkpoint(net, state)
    explore()
    check(eval_rows[:200], 64 if not SMOKE else 2, 400, f"round{state['round'] + 1}")
    state.update(round=state["round"] + 1, stage="train", seconds=0)
    save_checkpoint(net, state)

check(eval_rows, 256 if not SMOKE else 2, FINAL_SECONDS, "final")
save_checkpoint(net, {"slot": "b", "round": state["round"], "step": state["step"]}, folder=f"results/{RUN}/model")
print("DONE: results are in", REPO, "under results/" + RUN)
