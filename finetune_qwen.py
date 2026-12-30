# %% [markdown]
# Fine-tuning the outside adviser (step 03.17)
# Base: Qwen2.5-Coder 0.5B (Apache-2.0) with a small LoRA adapter. Needs: GPU, Internet, secret GH_TOKEN
# (fine-grained, this repository only, Contents read and write). Run all; results are saved to Aether_Train.

# %%
import base64, gzip, hashlib, io, json, os, random, subprocess, sys, tarfile, time, traceback

SMOKE = os.environ.get("SMOKE") == "1"  # a tiny stand-in model, for testing the code without downloads
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "peft"], check=True)

import requests
import torch

REPO = "ecooorg/Aether_Train"
LAB_COMMIT = "1b554f94e350a2fa441a251a015e91acff797cc2"
BASE = "Qwen/Qwen2.5-Coder-0.5B"
SEED = 20261227
TRIES = 6 if not SMOKE else 2
MORE_TRIES = 32 if not SMOKE else 3
MORE_ROWS = 200
CHECKPOINT_EVERY = 1200 if not SMOKE else 0  # seconds; a dropped runtime resumes from here
RUN = time.strftime("%Y%m%d-%H%M", time.gmtime())
random.seed(SEED)
torch.manual_seed(SEED)

# %% [markdown]
# Access. The token is never printed.

# %%
def secret():
    if os.environ.get("GH_TOKEN"):
        return os.environ["GH_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("GH_TOKEN")
    except ImportError:
        from google.colab import userdata
        return userdata.get("GH_TOKEN")


LOCAL = os.environ.get("LOCAL_REPO")  # testing: a folder instead of GitHub
TOKEN = None if LOCAL else secret().strip()


def api(method, path, **options):
    headers = {"Authorization": f"Bearer {TOKEN}", "Accept": options.pop("accept", "application/vnd.github+json")}
    return requests.request(method, f"https://api.github.com/repos/{REPO}/contents/{path}",
                            headers=headers, timeout=300, **options)


def fetch(path):
    if LOCAL:
        return open(os.path.join(LOCAL, path), "rb").read()
    answer = api("GET", path, accept="application/vnd.github.raw+json")
    answer.raise_for_status()
    return answer.content


def save(name, data):
    os.makedirs("out", exist_ok=True)
    with open(os.path.join("out", name), "wb") as f:
        f.write(data)
    if LOCAL:
        return
    answer = api("PUT", f"results/{RUN}/{name}", json={
        "message": f"Fine-tuning run {RUN}: {name}", "content": base64.b64encode(data).decode()})
    print("saved", name, answer.status_code, flush=True)
    if answer.status_code != 201 and name == "started.json":
        raise SystemExit("The key cannot write to Aether_Train: check the secret GH_TOKEN.")


def report_errors():
    """A failed cell leaves its traceback in the repository, so nobody has to photograph the screen."""
    try:
        shell = get_ipython()  # noqa: F821
    except NameError:
        return

    def handler(shell, kind, value, trace, tb_offset=None):
        shell.showtraceback((kind, value, trace), tb_offset=tb_offset)
        text = "".join(traceback.format_exception(kind, value, trace))[-6000:]
        save(f"error-{time.strftime('%H%M%S', time.gmtime())}.txt", text.encode())

    shell.set_custom_exc((Exception,), handler)


report_errors()
# write access is tested before hours of work are spent
save("started.json", json.dumps({"run": RUN, "base": BASE, "gpu": torch.cuda.is_available()}).encode())
if not SMOKE and not torch.cuda.is_available():
    raise SystemExit("No GPU: choose the accelerator in the notebook settings and run again.")


def lines(path):
    return [json.loads(line) for line in gzip.decompress(fetch(path)).decode().splitlines()]


pairs, open_rows, eval_rows = lines("data/pairs.jsonl.gz"), lines("data/open.jsonl.gz"), lines("data/eval.jsonl.gz")
probe_hashes = set(fetch("data/probe_hashes.txt").decode().split())
if SMOKE:
    pairs, open_rows, eval_rows = pairs[:40], open_rows[:4], eval_rows[:3]
print("pairs", len(pairs), "open", len(open_rows), "eval", len(eval_rows))

# %% [markdown]
# The world (language, engine, judge) from the public Lab repository, at a fixed commit.

# %%
if not os.path.isdir("lab"):
    subprocess.run(["git", "clone", "-q", "https://github.com/ecooorg/Aether_Lab", "lab"], check=True)
    subprocess.run(["git", "-C", "lab", "checkout", "-q", LAB_COMMIT], check=True)
sys.path.insert(0, "lab")
from world.adviser import judge, prompt_head  # noqa: E402
from world.language.engine import evaluate  # noqa: E402
from world.language.reader import read, write  # noqa: E402


def key(terms):
    return hashlib.sha1(",".join(map(str, terms[:12])).encode()).hexdigest()


def shown(terms):
    return f"sequence: {', '.join(map(str, terms[:12]))}\nprogram:"


# %% [markdown]
# More training material: variations of checked programs, run by the engine. Probe sequences are left out.

# %%
def paths(tree, path=()):
    yield path, tree
    if isinstance(tree, tuple) and tree[0] not in ("a", "first"):
        for i in range(1, len(tree)):
            yield from paths(tree[i], (*path, i))


def put(tree, path, part):
    if not path:
        return part
    i = path[0]
    return (*tree[:i], put(tree[i], path[1:], part), *tree[i + 1:])


def variations(count, seconds):
    trees = [read(row["p"]) for row in pairs]
    parts = [sub for tree in trees[:4000] for _, sub in paths(tree)]
    seen, made, began = {key(row["t"]) for row in pairs}, [], time.time()
    while len(made) < count and time.time() - began < seconds:
        tree = random.choice(trees)
        path, _ = random.choice(list(paths(tree)))
        tree = put(tree, path, random.choice(parts))
        try:
            text = write(tree)
            if len(text) > 200:
                continue
            read(text)
            first = tuple(random.randint(0, 3) for _ in range(6))
            terms = evaluate(tree, 15, terms=first if "(first" in text else ()).values
        except (ValueError, KeyError, RecursionError):
            continue
        if not all(isinstance(v, int) for v in terms) or len(set(terms)) < 4:
            continue
        if key(terms) in seen or key(terms) in probe_hashes or judge(text, terms) != "right":
            continue
        seen.add(key(terms))
        made.append({"t": list(terms), "p": text})
    return made


synthetic = variations(60000 if not SMOKE else 30, 900 if not SMOKE else 20)
print("variations", len(synthetic))

# %%
if SMOKE:
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = {"<eos>": 0, "<unk>": 1, **{chr(c): i + 2 for i, c in enumerate([10, *range(32, 127)])}}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", pad_token="<eos>")
    tokenizer.decode = lambda ids, **_: "".join(tokenizer.convert_ids_to_tokens(int(i)) for i in ids if int(i) > 1)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1))
    device = "cpu"
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE).float().cuda()
    device = "cuda"
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
end = tokenizer.eos_token_id


@torch.no_grad()
def propose(prompt, tries, max_new=96):
    """Greedy first, then sampled; only the first line of each answer is the program."""
    model.eval()
    ids = torch.tensor([tokenizer(prompt)["input_ids"]], device=device)
    for count, options in ((1, {"do_sample": False}),
                           (tries - 1, {"do_sample": True, "temperature": 0.8, "top_p": 0.95})):
        while count > 0:
            batch = min(count, 32)
            count -= batch
            made = model.generate(ids, max_new_tokens=max_new, num_return_sequences=batch,
                                  pad_token_id=tokenizer.pad_token_id, eos_token_id=end, **options)
            for row in made[:, ids.shape[1]:]:
                text = tokenizer.decode(row, skip_special_tokens=True)
                yield (text.split("\n")[0] if text else "")


def check(rows, tries, head, label):
    """For each row the first program that fits the 12 shown terms is the answer (as in the Actions trial)."""
    solved, false, began = [], [], time.time()
    for place, row in enumerate(rows):
        for text in propose(head + shown(row["t"]), tries):
            outcome = judge(text, row["t"])
            if outcome in ("right", "wrong"):
                (solved if outcome == "right" else false).append(place)
                break
    result = {"rows": len(rows), "tries": tries, "solved": solved, "false": false,
              "solved_first_100": sum(p < 100 for p in solved), "seconds": round(time.time() - began)}
    print(label, "solved", len(solved), "of", len(rows), "(first 100:", result["solved_first_100"], ")",
          "false", len(false), flush=True)
    save(f"{label}.json", json.dumps(result).encode())
    return result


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


def put_fixed(path, data):
    """Writes a file at a fixed path, over the earlier one."""
    if LOCAL:
        full = os.path.join("out", path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        open(full, "wb").write(data)
        return
    body = {"message": f"Fine-tuning run {RUN}: {path}", "content": base64.b64encode(data).decode()}
    old = api("GET", path)
    if old.status_code == 200:
        body["sha"] = old.json()["sha"]
    print("saved", path, api("PUT", path, json=body).status_code, flush=True)


# the untrained model is measured once; later runs keep that number
if stored("checkpoint/before.json") is None:
    put_fixed("checkpoint/before.json", json.dumps(check(eval_rows[:100], TRIES, prompt_head(), "before")).encode())

# %% [markdown]
# Training: only the small added weights (LoRA) learn.

# %%
from peft import LoraConfig, get_peft_model  # noqa: E402

model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))


def encode(row):
    head = tokenizer(shown(row["t"]))["input_ids"]
    body = tokenizer(" " + row["p"] + "\n")["input_ids"] + [end]
    if len(head) + len(body) > 384:
        return None
    return head + body, [-100] * len(head) + body


# recompute each layer on the way back instead of keeping it: without this a T4 runs out of memory
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()


def weights_blob(state):
    weights = {name: p.detach().half().cpu() for name, p in model.named_parameters() if "lora_" in name}
    blob = io.BytesIO()
    torch.save({"weights": weights, **state}, blob)
    return blob.getvalue()


# where an earlier run stopped: round 0 is nothing done, "finished" means the round was trained in full
state = {"round": 0, "step": 0, "finished": False}
earlier = stored("checkpoint/adapter.pt")
if earlier is not None:
    earlier = torch.load(io.BytesIO(earlier), map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.copy_(earlier["weights"][name].to(p.dtype))
    state = {key: earlier[key] for key in state}
    print("resuming from", state, flush=True)


def checkpoint(number, step, finished):
    put_fixed("checkpoint/adapter.pt", weights_blob({"round": number, "step": step, "finished": finished}))


def program_loss(lm_head, hidden, targets):
    """Mean cross-entropy, 256 positions at a time: all 151936 scores of every position never exist at once."""
    def part(h, t):
        return torch.nn.functional.cross_entropy(lm_head(h).float(), t, reduction="sum")

    parts = [torch.utils.checkpoint.checkpoint(part, h, t, use_reentrant=False)
             for h, t in zip(hidden.split(256), targets.split(256))]
    return sum(parts) / len(targets)


def train(rows, epochs, seconds, label, number):
    if state["round"] > number or (state["round"] == number and state["finished"]):
        return
    start = state["step"] if state["round"] == number else 0
    data = [item for item in map(encode, rows) if item]
    data.sort(key=lambda item: len(item[0]))
    size = 48 if not SMOKE else 8
    batches, batch = [], []
    for item in data:  # sorted by length, so the newest item is the widest of its batch
        if batch and (len(batch) == size or (len(batch) + 1) * len(item[0]) > 8000):
            batches.append(batch)
            batch = []
        batch.append(item)
    if batch:
        batches.append(batch)
    total = len(batches) * epochs
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-4)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min((s + 1) / warm, max(0.1, 1 - s / (total + 1))))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    for _ in range(start):
        sched.step()
    began, step, recent = time.time(), 0, []
    saved = began
    skipped = 0
    model.train()
    for epoch in range(epochs):
        random.shuffle(batches)
        for batch in batches:
            if step < start:
                step += 1
                continue
            if time.time() - began > seconds:
                print(label, "stopped by the time limit at step", step, "of", total)
                checkpoint(number, step, True)
                return
            try:
                width = max(len(ids) for ids, _ in batch)
                x = torch.tensor([ids + [tokenizer.pad_token_id] * (width - len(ids)) for ids, _ in batch], device=device)
                y = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in batch], device=device)
                mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch], device=device)
                with torch.autocast("cuda", enabled=device == "cuda"):
                    base = model.get_base_model()  # the LoRA layers are inside it
                    hidden = base.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
                    wanted = y[:, 1:] != -100  # only the program is scored, not the sequence or the padding
                    loss = program_loss(base.lm_head, hidden[:, :-1][wanted], y[:, 1:][wanted])
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
            except torch.OutOfMemoryError:
                skipped += 1
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(label, "batch skipped, not enough GPU memory:", len(batch), "rows", flush=True)
                if skipped > 30:
                    raise
                sched.step()
                step += 1
                continue
            sched.step()
            step += 1
            recent = (recent + [loss.item()])[-100:]
            if time.time() - saved > CHECKPOINT_EVERY:
                checkpoint(number, step, False)
                saved = time.time()
            if step == start + 1 or step % 50 == 0:
                print(label, f"step {step}/{total} loss {sum(recent) / len(recent):.3f} {time.time() - began:.0f}s",
                      flush=True)
            if step == start + 20:  # tells the repository that training really runs
                memory = torch.cuda.max_memory_allocated() // 2**20 if device == "cuda" else 0
                save(f"training-{number}.json", json.dumps(
                    {"step": step, "of": total, "seconds": round(time.time() - began), "peak_mib": memory, "skipped": skipped}).encode())
    checkpoint(number, step, True)


def keep(label):
    """The adapter only, in half precision."""
    save(f"adapter-{label}.pt", weights_blob({}))


train(pairs * 8 + synthetic, 2 if not SMOKE else 1, 2 * 3600 if not SMOKE else 30, "round 1", 1)
if stored("checkpoint/after-round1.json") is None:
    keep("round1")
    put_fixed("checkpoint/after-round1.json", json.dumps(check(eval_rows[:100], TRIES, "", "after-round1")).encode())
    check(eval_rows[:MORE_ROWS], MORE_TRIES, "", "after-round1-more-tries")

# %% [markdown]
# Self-training: propose for training rows without a program, keep what the world confirms, train again.

# %%
def explore(rows, tries, seconds):
    found, began, done = [], time.time(), 0
    order = random.sample(range(len(rows)), len(rows))
    for i in order:
        if time.time() - began > seconds:
            break
        done += 1
        for text in propose(shown(rows[i]["t"]), tries):
            outcome = judge(text, rows[i]["t"])
            if outcome in ("right", "wrong"):
                if outcome == "right":  # training rows: all 15 terms may be used to select
                    found.append({"t": rows[i]["t"], "p": text.strip()})
                break
        if done % 500 == 0:
            print("explored", done, "found", len(found), flush=True)
    print("explored", done, "new programs", len(found), flush=True)
    save("found.json", json.dumps({"explored": done, "found": found}, separators=(",", ":")).encode())
    return found


kept = stored("checkpoint/found.json")
if kept is None:
    found = explore(open_rows, 16 if not SMOKE else 2, 2700 if not SMOKE else 10)
    put_fixed("checkpoint/found.json", json.dumps(found, separators=(",", ":")).encode())
else:
    found = json.loads(kept)
train(pairs * 8 + found * 8 + synthetic[:30000], 1, 2400 if not SMOKE else 20, "round 2", 2)
keep("round2")
check(eval_rows[:100], TRIES, "", "after-round2")
check(eval_rows[:MORE_ROWS], MORE_TRIES, "", "after-round2-more-tries")
print("DONE: results are in", REPO, "under results/" + RUN)
