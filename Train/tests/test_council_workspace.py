import pytest
from aether_core.council import Specialist, MultiAgentCouncil
from aether_core.workspace import ReadOnlyWorkspace
from aether_core.models import Observation
from aether_core.benchmark import run_council_benchmark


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


def test_council_benchmark_uses_validation_selection_and_heldout_test():
    first = run_council_benchmark(80, 4, 20, 3).to_dict()
    second = run_council_benchmark(80, 4, 20, 3).to_dict()
    assert first == second
    assert first["trials"] == 4 * 4 * 20
    assert 0 <= first["council_accuracy"] <= 1
    assert 0 <= first["selected_specialist_accuracy"] <= 1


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
    with pytest.raises(ValueError):
        ReadOnlyWorkspace({r"..\secret.txt": "x"})


def test_workspace_reports_syntax_and_dynamic_execution_patterns_without_running_code():
    workspace = ReadOnlyWorkspace({"bad.py": "def broken(:\n pass\n",
        "risk.py": "result = eval(user_input)\n"})
    report = workspace.analyze()
    assert report["syntax_errors"][0]["path"] == "bad.py"
    assert report["security_findings"][0]["call"] == "eval"
    assert report["code_executed"] is False


def test_workspace_returns_review_diff_without_applying_candidate():
    workspace = ReadOnlyWorkspace({"src/app.py": "value = 1\n"})
    result = workspace.compare({"src/app.py": "value = 2\n"}, allowed_paths=["src/app.py"])
    assert result["changed_files"] == ["src/app.py"]
    assert "-value = 1" in result["diff"] and "+value = 2" in result["diff"]
    assert not result["applied"] and workspace.read("src/app.py") == "value = 1\n"
    with pytest.raises(ValueError):
        workspace.compare({"other.py": "x=1"}, allowed_paths=["src/app.py"])
    with pytest.raises(ValueError):
        workspace.compare({r"..\secret.py": "x=1"})
