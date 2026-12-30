# The open notebook loads this file. Since 27.12.2026 (Owner's decision) it starts Aether's own network
# instead of the fine-tuning of the outside model, which is kept in finetune_qwen.py.
import os
import sys

for name in ("mini.py", "train.py"):
    if os.environ.get("LOCAL_REPO"):
        source = open(os.path.join(os.environ["LOCAL_REPO"], "mini", name), "rb").read()
    else:
        import requests

        answer = requests.get(f"https://api.github.com/repos/ecooorg/Aether_Train/contents/mini/{name}",
                              timeout=60, headers={"Authorization": f"Bearer {key().strip()}",  # noqa: F821
                                                   "Accept": "application/vnd.github.raw+json"})
        answer.raise_for_status()
        source = answer.content
    with open(name, "wb") as handle:
        handle.write(source)
sys.path.insert(0, ".")
exec(compile(open("train.py").read(), "train.py", "exec"), globals())
