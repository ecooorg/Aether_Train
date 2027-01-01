"""Trains the network for language 3 on Kaggle (two T4): one card learns, the other searches the practice sequences with
the newest weights; right finds go back into learning at once. Also runs on one card or none (then search and learning
take turns). Everything worth keeping goes to Aether_Train while it runs; a new run goes on from there.
"""

import os

os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")  # asking for cards must not take hold of one before the fork
import base64
import gzip
import hashlib
import io
import json
import math
import random
import subprocess
import sys
import time
import traceback

import requests
import torch
import torch.nn.functional as F

REPO = "ecooorg/Aether_Train"
LAB_COMMIT = "8c4c8812cfe3ac56d50f53532b11f467b06c114a"
SMOKE = os.environ.get("SMOKE") == "1"
LOCAL = os.environ.get("LOCAL_REPO")  # testing: a folder instead of GitHub
SIZE = os.environ.get("SIZE") or ("tiny-test" if SMOKE else "mini")
HOURS = float(os.environ.get("HOURS") or 9)
SHELF = int(os.environ.get("SHELF") or (3_000_000 if not SMOKE else 100_000))
TOKENS_AT_ONCE, MOST_ROWS = (48_000, 768) if not SMOKE else (4000, 64)
RATE = 5e-4 if not SMOKE else 2e-3
NOTE_EVERY, WEIGHTS_EVERY, STORE_EVERY, EXAM_EVERY = (600, 240, 9000, 2700) if not SMOKE else (10, 10, 40, 30)
FINAL = 1200 if not SMOKE else 15  # seconds kept for the last exam
PART = 20 * 2**20
RUN = "net3-" + time.strftime("%Y%m%d-%H%M", time.gmtime())
HOME, WORK = "checkpoint-net3", os.environ.get("WORK") or os.getcwd()
FOUND, WEIGHTS = os.path.join(WORK, "found.json"), os.path.join(WORK, "weights.pt")


def secret():
    if os.environ.get("GH_TOKEN"):
        return os.environ["GH_TOKEN"]
    from kaggle_secrets import UserSecretsClient

    return UserSecretsClient().get_secret("GH_TOKEN")


TOKEN = None if LOCAL else secret().strip()


def api(method, path, accept="application/vnd.github+json", **options):
    url = f"https://api.github.com/repos/{REPO}/contents/{path}"
    headers = {"Authorization": f"Bearer {TOKEN}", "Accept": accept}
    return requests.request(method, url, headers=headers, timeout=600, **options)


def stored(path):
    if LOCAL:
        full = os.path.join(LOCAL, path)
        return open(full, "rb").read() if os.path.isfile(full) else None
    answer = api("GET", path, accept="application/vnd.github.raw+json")
    if answer.status_code == 404:
        return None
    answer.raise_for_status()
    return answer.content


def put(path, data, must=False):
    """Writes a file, over an earlier one. A failed upload is tried again and never stops the training."""
    if LOCAL:
        full = os.path.join(LOCAL, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(data)
        return True
    status = None
    for attempt in range(6):
        try:
            body = {"message": f"Network 3 {RUN}: {path}", "content": base64.b64encode(data).decode()}
            old = api("GET", path, accept="application/vnd.github.object+json")
            if old.status_code == 200:
                body["sha"] = old.json()["sha"]
            status = api("PUT", path, json=body).status_code
            if status in (200, 201):
                return True
        except requests.RequestException as error:
            status = type(error).__name__
        time.sleep(random.uniform(2, 8) * (attempt + 1))  # two processes write to one branch
    print("NOT saved", path, status, flush=True)
    if must:
        raise SystemExit("The key cannot write to Aether_Train.")
    return False


def only_one():
    """Several copies may wait in Kaggle's queue; the first to start takes the mark, the others end at once."""
    if LOCAL:
        return
    path = f"{HOME}/running.json"
    mark = {"run": RUN, "since": time.time(), "until": time.time() + HOURS * 3600 + 1800}
    body = {"message": f"Network 3 {RUN}: takes the mark", "content": base64.b64encode(json.dumps(mark).encode()).decode()}
    old = api("GET", path, accept="application/vnd.github.object+json")
    if old.status_code == 200:
        if json.loads(base64.b64decode(old.json()["content"]))["until"] > time.time():
            print("Another copy is at work; this one ends.", flush=True)
            sys.exit(0)
        body["sha"] = old.json()["sha"]
    status = api("PUT", path, json=body).status_code  # refused when another copy was quicker
    if status in (409, 422):
        print("Another copy was quicker; this one ends.", flush=True)
        sys.exit(0)
    if status not in (200, 201):
        raise RuntimeError(f"The key cannot write to Aether_Train: {status}")


def lines(path):
    return [json.loads(line)["t"] for line in gzip.decompress(stored(path)).decode().splitlines()]


def store_network(net, step, spent, slot):
    blob = io.BytesIO()
    torch.save({name: value.half().cpu() for name, value in net.state_dict().items()}, blob)
    data = blob.getvalue()
    parts = [data[k : k + PART] for k in range(0, len(data), PART)]
    if all([put(f"{HOME}/{slot}/part{number:02d}", part) for number, part in enumerate(parts)]):
        put(f"{HOME}/state.json", json.dumps({"slot": slot, "parts": len(parts), "size": SIZE, "step": step, "seconds": spent,
                                              "sha256": hashlib.sha256(data).hexdigest()}).encode())


def load_network(net):
    text = stored(f"{HOME}/state.json")
    if text is None:
        return {"slot": "b", "step": 0, "seconds": 0}
    state = json.loads(text)
    data = b"".join(stored(f"{HOME}/{state['slot']}/part{n:02d}") for n in range(state["parts"]))
    if state["size"] != SIZE or hashlib.sha256(data).hexdigest() != state["sha256"]:
        raise SystemExit("The stored network is damaged or of another size.")
    weights = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    net.load_state_dict({name: value.float() for name, value in weights.items()})
    return state


class Book:
    """What happened, in one file of the repository for each of the two processes."""

    def __init__(self, name):
        self.path, self.rows, self.began = f"results/{RUN}/{name}.json", [], time.time()

    def note(self, **values):
        self.rows.append({"minute": round((time.time() - self.began) / 60, 1), **values})
        print(self.path, self.rows[-1], flush=True)
        put(self.path, json.dumps(self.rows, separators=(",", ":")).encode())


# ---- search -----------------------------------------------------------------------------------------
class Search:
    def __init__(self, device, shelf, rows, exam, forbidden):
        import net3

        self.net3, self.device, self.exam = net3, device, exam
        self.net = net3.Net(SIZE).to(device)
        self.finds, self.book, self.rng = net3.Finds(rows, forbidden, FOUND), Book("search"), random.Random(time.time())
        text = stored(f"{HOME}/found.json.gz")
        if text:
            for row, program in json.loads(gzip.decompress(text)):
                self.finds.offer(program, tuple(row))
        import numpy as np

        whole = [place for place, t in enumerate(rows) if max(map(abs, t[:12])) < net3.BIG]
        for place, entry in zip(whole, shelf.shorter(np.array([rows[p][:12] for p in whole], np.int64)).tolist()):
            if entry >= 0:
                self.finds.offer(shelf.listing.text(entry), tuple(rows[place][:12]))
        self.finds.save()
        self.groups = net3.by_length(rows)
        self.sizes = [len(group) for group in self.groups.values()]
        self.seen, self.tried, self.exams = 0.0, 0, 0
        self.saved = self.noted = self.kept = self.examined = time.time()
        self.book.note(found=len(self.finds.right), found_before_learning=True)

    def fresh(self):
        try:
            changed = os.path.getmtime(WEIGHTS)
        except OSError:
            return False
        if changed != self.seen:
            weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
            self.net.load_state_dict({name: value.float() for name, value in weights.items()})
            self.net.eval()
            self.seen = changed
        return True

    def step(self):
        group = self.rng.choices(list(self.groups.values()), self.sizes)[0]
        tries = self.rng.choice((16, 32, 64)) if not SMOKE else 4
        batch = self.rng.sample(group, min(len(group), max(1, (self.net3.at_once(group) if not SMOKE else 64) // tries)))
        batch = [b for b in batch if b[0] not in self.finds.right or self.rng.random() < 0.15] or batch[:1]
        made = self.net3.answers(self.net, batch, tries, self.rng.choice((0.8, 1.0, 1.0, 1.2)))
        for _, text, row in made:
            self.finds.offer(text, row)
        self.tried += len(batch) * tries
        now = time.time()
        if now - self.saved > (180 if not SMOKE else 5):
            self.saved = now
            self.finds.save()
        if now - self.noted > NOTE_EVERY:
            self.noted = now
            self.book.note(found=len(self.finds.right), near=len(self.finds.near), tried=self.tried)
        if now - self.kept > 3600:
            self.kept = now
            self.keep()
        if now - self.examined > EXAM_EVERY:
            self.examined = now
            self.examine(64 if not SMOKE else 4)

    def keep(self):
        made = [(self.finds.rows[p][:12], t) for p, t in self.finds.right.items()]
        put(f"{HOME}/found.json.gz", gzip.compress(json.dumps(made).encode()))

    def examine(self, tries, name=None):
        """The exam rows are only judged: nothing of them goes to the finds."""
        result = self.net3.judge(self.net, self.exam, tries)
        self.book.note(exam=len(result["right"]), false=len(result["false"]), tries=tries, judged=result["judged"],
                       seconds=result["seconds"])
        put(f"results/{RUN}/{name or 'exam-last'}.json", json.dumps(result).encode())


def search_process(device, shelf, rows, exam, forbidden, stop_at):
    try:
        search = Search(device, shelf, rows, exam, forbidden)
        while time.time() < stop_at:
            if search.fresh():
                search.step()
            else:
                time.sleep(5)
        search.finds.save()
        search.keep()
        search.book.note(found=len(search.finds.right), near=len(search.finds.near), tried=search.tried, end=True)
    except Exception:
        put(f"results/{RUN}/error-search.txt", traceback.format_exc()[-6000:].encode())
        raise


# ---- learning ---------------------------------------------------------------------------------------
def batches(net3, shelf, forbidden, seed):
    stream = net3.Stream(shelf, forbidden, FOUND, 4096 if not SMOKE else 256, seed)
    for x, y in torch.utils.data.DataLoader(stream, batch_size=None, num_workers=2 if not SMOKE else 1, prefetch_factor=4):
        cuts, start = [], 0
        while start < len(x):  # rows come sorted by length
            stop = min(start + MOST_ROWS, len(x))
            while (stop - start) * int((x[start:stop] != 0).sum(1).max()) > TOKENS_AT_ONCE:
                stop -= max(1, (stop - start) // 8)
            cuts.append((start, stop))
            start = stop
        random.shuffle(cuts)
        for start, stop in cuts:
            width = int((x[start:stop] != 0).sum(1).max())
            yield x[start:stop, :width], y[start:stop, :width]


def share_weights(net):
    torch.save({name: value.half().cpu() for name, value in net.state_dict().items()}, WEIGHTS + ".part")
    os.replace(WEIGHTS + ".part", WEIGHTS)


def main():
    began = time.time()
    put(f"results/{RUN}/started.json", json.dumps({"run": RUN, "size": SIZE, "hours": HOURS, "cards": torch.cuda.device_count()}).encode(), must=True)
    if not SMOKE and not torch.cuda.is_available():
        raise SystemExit("No GPU.")
    if not os.environ.get("LAB"):
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/ecooorg/Aether_Lab", "lab"], check=True)
        subprocess.run(["git", "-C", "lab", "checkout", "-q", LAB_COMMIT], check=True)
        sys.path.insert(0, "lab")
    import net3

    rows, exam = lines("data/pairs.jsonl.gz") + lines("data/open.jsonl.gz"), lines("data/eval.jsonl.gz")
    if SMOKE:
        rows, exam = rows[:6000], exam[:60]
    forbidden = set(stored("data/probe_hashes.txt").decode().split()) | {net3.key(terms) for terms in exam}
    rows = [terms for terms in rows if net3.key(terms) not in forbidden]
    shelf = net3.Shelf(SHELF)
    print("shelf", len(shelf.entries), "practice", len(rows), "exam", len(exam), round(time.time() - began), "s", flush=True)
    end = began + HOURS * 3600 - FINAL
    cards = torch.cuda.device_count()
    apart = cards > 1
    if apart:
        import multiprocessing  # started before this process touches a card

        searcher = multiprocessing.get_context("fork").Process(
            target=search_process, args=("cuda:1", shelf, rows, exam, forbidden, end), daemon=True)
        searcher.start()
        while not os.path.exists(FOUND) and searcher.is_alive():
            time.sleep(2)
    device = "cuda:0" if cards else "cpu"
    supply = batches(net3, shelf, forbidden, int(began) % 10**6)
    first = next(supply)  # the makers start before the card is used here
    torch.manual_seed(int(began))
    net = net3.Net(SIZE)
    state = load_network(net)
    net.to(device)
    own = None if apart else Search(device, shelf, rows, exam, forbidden)
    book = Book("learning")
    book.note(weights=sum(p.numel() for p in net.parameters()), step=state["step"], cards=cards)
    decay = [p for p in net.parameters() if p.dim() > 1]
    plain = [p for p in net.parameters() if p.dim() == 1]
    optim = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": plain, "weight_decay": 0.0}], lr=RATE, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(enabled=cards > 0)
    step, start_step, examples, losses, slot = state["step"], state["step"], 0, [], state["slot"]
    noted = shared = kept = time.time()
    learning_began = time.time()
    share_weights(net)
    while time.time() < end:
        x, y = first or next(supply)
        first = None
        part = (time.time() - learning_began) / max(1.0, end - learning_began)
        rate = RATE * min(1.0, (step - start_step + 1) / 800) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * part)))
        for group in optim.param_groups:
            group["lr"] = rate
        x, y = x.to(device), y.to(device)
        net.train()
        with torch.autocast("cuda", dtype=torch.float16, enabled=cards > 0):
            wanted = y != 0
            logits = net(x)[wanted]
        loss = F.cross_entropy(logits.float(), y[wanted])
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        step, examples = step + 1, examples + len(x)
        losses = (losses + [loss.detach()])[-200:]
        now = time.time()
        if now - shared > WEIGHTS_EVERY:
            shared = now
            share_weights(net)
        if own and own.fresh() and step % 4 == 0:
            own.step()
        if now - noted > NOTE_EVERY:
            noted = now
            book.note(step=step, loss=round(float(torch.stack(losses).mean()), 4), pairs_per_second=round(examples / (now - learning_began)))
            if apart and not searcher.is_alive():
                raise SystemExit("The search has stopped; see error-search.txt.")
        if now - kept > STORE_EVERY:
            kept, slot = now, "a" if slot == "b" else "b"
            store_network(net, step, state["seconds"] + now - began, slot)
    share_weights(net)
    store_network(net, step, state["seconds"] + time.time() - began, "a" if slot == "b" else "b")
    book.note(step=step, loss=round(float(torch.stack(losses).mean()), 4), end=True)
    if apart:
        searcher.join(600)
    net.eval()
    result = net3.judge(net, exam, 256 if not SMOKE else 8, FINAL - 120 if not SMOKE else 10)
    put(f"results/{RUN}/exam-final.json", json.dumps(result).encode())
    book.note(exam=len(result["right"]), false=len(result["false"]), tries=result["tries"], judged=result["judged"], final=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    only_one()
    try:
        main()
        put(f"{HOME}/running.json", json.dumps({"run": RUN, "until": 0}).encode())
    except (Exception, SystemExit) as error:
        put(f"{HOME}/running.json", json.dumps({"run": RUN, "until": 0}).encode())
        put(f"results/{RUN}/error.txt", ("".join(traceback.format_exception(error)))[-6000:].encode())
        raise
