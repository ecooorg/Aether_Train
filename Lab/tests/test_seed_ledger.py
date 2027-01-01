import gzip
import json
import pytest
from check_fresh_seeds import check_fresh

def test_fresh_seed_check_reads_plain_and_gzip_lives(tmp_path):
    root = tmp_path / "aether-data" / "lab" / "island"
    root.mkdir(parents=True)
    (root / "near.json").write_text(json.dumps([{"seed": 1001}]))
    with gzip.open(root / "far.json.gz", "wt", encoding="utf-8") as stream:
        json.dump([{"seed": 5001, "island": "far"}], stream)
    result = check_fresh(root, "200001-200032")
    assert result["near_seed_count"] == 32
    assert result["used_counts"]["near"] == 1
    assert result["used_counts"]["far"] == 1

def test_fresh_seed_check_fails_closed_on_used_seeds_and_document_mentions(tmp_path):
    root = tmp_path / "lives"
    root.mkdir()
    (root / "lives.json").write_text(json.dumps([{"seed": 200004, "island": "far"}]))
    with pytest.raises(ValueError):
        check_fresh(root, "200001-200032")
    (root / "lives.json").write_text("[]")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "plan.md").write_text("Reserved range 200001-200032")
    with pytest.raises(ValueError):
        check_fresh(root, "200001-200032", docs)
