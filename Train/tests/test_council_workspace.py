import pytest
from aether_core.council import Specialist, MultiAgentCouncil
from aether_core.workspace import ReadOnlyWorkspace
from aether_core.models import Observation


def test_council_keeps_specialist_state_isolated_and_reports_disagreement():
    first = Specialist("planner", "planning", seed=1)
    second = Specialist("critic", "risk", seed=2)
    council = MultiAgentCouncil([first, second])
    council.observe(Observation("task", "state", "start"))
    assert len(first.memory.records()) == len(second.memory.records()) == 1
    assert first.memory is not second.memory
    first.learn("s", "left", 1, done=True)
    assert first.learner.q[("s", "left")] > 0
    assert second.learner.q[("s", "left")] == 0
    result = council.deliberate("unknown", ["left", "right"])
    assert result["action"] in {"left", "right"}
    assert 0 <= result["agreement"] <= 1
    assert len(result["votes"]) == 2


def test_council_requires_unique_specialists():
    with pytest.raises(ValueError):
        MultiAgentCouncil([Specialist("same", "a"), Specialist("same", "b")])


def test_workspace_analysis_is_read_only_and_traversal_safe():
    workspace = ReadOnlyWorkspace({"src/a.py": "import os\n# TODO: review\n",
                                   "src/b.py": "from os.path import join\n"})
    report = workspace.analyze()
    assert report["files"] == 2 and report["python_files"] == 2
    assert report["top_imports"]["os"] == 2
    assert report["todos"][0]["path"] == "src/a.py"
    assert report["read_only"] and not report["code_executed"]
    with pytest.raises(ValueError):
        ReadOnlyWorkspace({"../secret": "x"})
