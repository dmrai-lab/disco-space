"""tools/gate_job.py takes no default repository or commit: ``--repo`` and ``--sha`` are required, whatever the environment says."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gate_job():
    spec = importlib.util.spec_from_file_location("gate_job_target", os.path.join(ROOT, "tools", "gate_job.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_job_without_repo_or_sha_is_refused_even_with_an_environment_default(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_SHA", "0" * 40)
    for argv in ([], ["--repo", "o/r"], ["--sha", "0" * 40]):
        with pytest.raises(SystemExit) as e:
            _gate_job().main(argv)
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert "--repo" in err or "--sha" in err


def test_gate_job_refuses_a_moving_name_for_the_commit():
    with pytest.raises(SystemExit, match="40-hex"):
        _gate_job().script("o/r", "main")


def test_gate_job_names_its_repo_and_commit_in_every_workflow_call():
    for name in sorted(os.listdir(os.path.join(ROOT, ".github", "workflows"))):
        with open(os.path.join(ROOT, ".github", "workflows", name)) as f:
            for line in f:
                if "tools/gate_job.py" in line and not line.lstrip().startswith("#"):
                    assert "--repo" in line and "--sha" in line, (name, line)
