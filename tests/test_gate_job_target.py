"""tools/gate_job.py, like tools/deploy.py, takes no default Space: ``--space`` is required, whatever the environment says."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gate_job():
    spec = importlib.util.spec_from_file_location("gate_job_target", os.path.join(ROOT, "tools", "gate_job.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate_job_without_space_is_refused_even_with_the_old_environment_default(monkeypatch, capsys):
    monkeypatch.setenv("DISCO_SPACE", "rfick/disco")
    with pytest.raises(SystemExit) as e:
        _gate_job().main([])
    assert e.value.code == 2 and "--space" in capsys.readouterr().err


def test_gate_job_names_its_space_in_every_workflow_call():
    for name in sorted(os.listdir(os.path.join(ROOT, ".github", "workflows"))):
        with open(os.path.join(ROOT, ".github", "workflows", name)) as f:
            for line in f:
                if "tools/gate_job.py" in line and not line.lstrip().startswith("#"):
                    assert "--space" in line, (name, line)
