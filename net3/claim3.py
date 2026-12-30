"""The network as a proposer that claims less: it answers only where its own tries give it reason to.

For each row the shortest program that fits the 12 shown terms is the proposal. It is claimed only when it is short
enough, when enough different fitting programs continue the sequence as it does, and when few continue it otherwise.
The three limits are chosen on practice rows that practice never solved, then applied once to the exam rows.
"""

import gzip
import json
import random

from tournament import lang3

import net3
import train3

TRIES, MOST_FALSE, FEWEST_CLAIMS, PRACTICE = 256, 0.15, 20, 4000
LIMITS = [(long, agree, against) for long in (6, 8, 10, 12, 14, 16, 20, 24, 32, 48) for agree in (1, 2, 3, 5, 8, 12)
          for against in (0, 1, 2, 10**6)]


def proposals(net, rows, tries=TRIES):
    """For each row with a fitting program: (row, length, agreeing, against, right)."""
    made = []
    for group in net3.by_length(rows).values():
        size = max(1, net3.at_once(group) // tries)
        for k in range(0, len(group), size):
            fitting = {}
            for place, text, row in net3.answers(net, group[k : k + size], tries, 1.0):
                if row == tuple(rows[place][: net3.SHOWN]):
                    fitting.setdefault(place, []).append(text)
            for place, texts in fitting.items():
                best = min(texts, key=len)
                ahead = [tuple(lang3.values(t, net3.TERMS)[net3.SHOWN :]) for t in texts]
                same = ahead.count(tuple(lang3.values(best, net3.TERMS)[net3.SHOWN :]))
                made.append((place, len(best), same, len(texts) - same, net3.fits(rows[place], best)))
    return made


def counted(made, limits):
    long, agree, against = limits
    claimed = [p[4] for p in made if p[1] <= long and p[2] >= agree and p[3] <= against]
    return sum(claimed), len(claimed) - sum(claimed)


def chosen(made):
    """The limits with the most right claims among those with few enough false ones."""
    fit = [(counted(made, limits), limits) for limits in LIMITS]
    fit = [(right, -false, limits) for (right, false), limits in fit
           if right + false >= FEWEST_CLAIMS and false <= MOST_FALSE * (right + false)]
    return max(fit)[2] if fit else None


def main():
    import torch

    rows, exam = train3.lines("data/open.jsonl.gz"), train3.lines("data/eval.jsonl.gz")
    forbidden = set(train3.stored("data/probe_hashes.txt").decode().split()) | {net3.key(t) for t in exam}
    solved = {tuple(t) for t, _ in json.loads(gzip.decompress(train3.stored(f"{train3.HOME}/found.json.gz")))}
    rows = [t for t in rows if len(t) == net3.TERMS and net3.key(t) not in forbidden and tuple(t[: net3.SHOWN]) not in solved]
    rows = random.Random(20261229).sample(rows, min(PRACTICE, len(rows)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net3.Net(train3.SIZE)
    state = train3.load_network(net)
    net.to(device).eval()
    torch.manual_seed(20261229)
    practice = proposals(net, rows, TRIES if device == "cuda" else 4)
    limits = chosen(practice)
    tested = proposals(net, exam, TRIES if device == "cuda" else 4)
    result = {"step": state["step"], "practice_rows": len(rows), "practice_all": counted(practice, (48, 1, 10**6)),
              "limits": limits, "practice_claimed": counted(practice, limits) if limits else None,
              "exam_rows": len(exam), "exam_all": counted(tested, (48, 1, 10**6)),
              "exam_claimed": counted(tested, limits) if limits else (0, 0)}
    train3.put(f"results/{train3.RUN}/claim.json", json.dumps(result).encode(), must=True)
    print(result, flush=True)


if __name__ == "__main__":
    main()
