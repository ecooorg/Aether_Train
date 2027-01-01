# Queued in the open notebook behind the first run: it is read only when that run has ended, so what
# it does can still be changed until then. It goes on from the stored network with the newest code.
import gc
import os
import sys

import torch

os.environ["ROUNDS"] = os.environ.get("NEXT_ROUNDS") or "8"  # in all; three are done by the first run
os.environ["SAVE_EVERY"] = os.environ.get("SAVE_EVERY") or "1800"
net = None  # give the card's memory back before the network is loaded again
gc.collect()
torch.cuda.empty_cache()
sys.modules.pop("mini", None)

for name in ("mini.py", "train.py"):
    if os.environ.get("LOCAL_REPO"):
        source = open(os.path.join(os.environ["LOCAL_REPO"], "mini", name), "rb").read()
    else:
        import requests

        answer = requests.get(f"https://api.github.com/repos/ecooorg/Aether_Train/contents/mini/{name}",
                              timeout=60, headers={"Authorization": f"Bearer {secret().strip()}",  # noqa: F821
                                                   "Accept": "application/vnd.github.raw+json"})
        answer.raise_for_status()
        source = answer.content
    with open(name, "wb") as handle:
        handle.write(source)
sys.path.insert(0, ".")
exec(compile(open("train.py").read(), "train.py", "exec"), globals())
