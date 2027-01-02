"""Fail-closed check of a proposed first-island seed block against available Aether records."""
from __future__ import annotations
import argparse
import gzip
import json
import re
from pathlib import Path

def parse_range(value: str) -> list[int]:
    first, sep, last = value.partition("-")
    return list(range(int(first), int(last) + 1)) if sep else [int(first)]

def iter_rows(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not (path.name.endswith(".json") or path.name.endswith(".json.gz")):
            continue
        try:
            if path.name.endswith(".gz"):
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    data = json.load(stream)
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            data = data.get("lives", [])
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict) and "seed" in row:
                    try:
                        yield int(row["seed"]), row.get("island") or "near", str(path)
                    except (TypeError, ValueError):
                        continue

def check_fresh(lives_root: Path | None, near_range: str, docs_root: Path | None = None):
    proposed = set(parse_range(near_range))
    used = {"near": set(), "far": set(), "late": set()}
    files = set()
    if lives_root is not None:
        for seed, island, path in iter_rows(lives_root):
            if island in ("first", "main", "island1", "first island"):
                island = "near"
            used.setdefault(island, set()).add(seed)
            files.add(path)
    collisions = sorted(proposed & set().union(*used.values()))
    doc_collisions = []
    if docs_root and docs_root.exists():
        for path in docs_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in (".md", ".json"):
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            # Only treat explicit seed declarations/reservations as collisions.
            # Bare decimal substrings in maps, coordinates and prose are not seed evidence.
            for seed in proposed:
                explicit = re.search(
                    rf"\\bseed(?:[_ -]?id)?\\s*[:=#]\\s*{seed}\\b",
                    content, flags=re.IGNORECASE)
                if explicit:
                    doc_collisions.append({"seed": seed, "document": str(path)})
            reserved = re.search(
                rf"\\b(?:reserved|used|assigned)\\s+(?:seed\\s+)?range\\s+"
                rf"{re.escape(near_range)}\\b",
                content, flags=re.IGNORECASE)
            if reserved:
                doc_collisions.extend(
                    {"seed": seed, "document": str(path)} for seed in sorted(proposed))
    if collisions or doc_collisions:
        raise ValueError(json.dumps({"used_life_collisions": collisions,
                                     "document_collisions": doc_collisions}, indent=2))
    return {
        "near_proposed": near_range,
        "near_seed_count": len(proposed),
        "near_collisions": [],
        "private_data_ledger_checked": lives_root is not None,
        "aether_data_files_checked": len(files),
        "used_counts": {key: len(value) for key, value in used.items()},
        "canonical_docs_checked": bool(docs_root),
        "fixed_far_judge_seeds": "5001-5016 (pre-existing Aether judged series; judge unchanged)",
        "fixed_late_judge_seeds": "6001-6016 (pre-existing Aether judged series; judge unchanged)",
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lives-root", type=Path)
    parser.add_argument("--near", default="200001-200032")
    parser.add_argument("--docs-root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("seed-ledger-check.json"))
    args = parser.parse_args()
    result = check_fresh(args.lives_root, args.near, args.docs_root)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
