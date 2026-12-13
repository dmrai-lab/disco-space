"""The deploy targets are named, never defaulted: ``tools/deploy.py`` refuses to run without ``--space``, a ``--zero`` deploy
never targets the staging Docker Space (nor the Docker build a ZeroGPU one), and ``deploy.yml`` has ONE target: the demo,
``--zero``, on a tag behind the zero smoke and the acceptance test. The Docker Space ``rfick/disco`` is no target at all."""
import hashlib
import importlib.util
import json
import os
import re

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACES = os.path.join(ROOT, "tests", "fixtures", "spaces.json")
# The lab's list of demo Spaces, copied from the file it is kept in (spaces.json: rfick/disco-replay is the one marked required).
SPACES_SHA256 = "2c01602d7e6bd8971c1789f428364a481034229f573d250ea646b8e870a51334"
STAGING_SPACE = "rfick/disco-staging"            # the acceptance test's Space: a Docker Space, no release target
RETIRED_DOCKER_SPACE = "rfick/disco"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test here talks to the Hub, whatever a defect lets ``main`` reach: the client is a stub that fails the test."""
    import huggingface_hub

    def refuse(*a, **k):
        raise AssertionError("deploy.main reached the Hub client")
    monkeypatch.setattr(huggingface_hub, "HfApi", refuse)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _deploy():
    spec = importlib.util.spec_from_file_location("deploy_tool", os.path.join(ROOT, "tools", "deploy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _workflow():
    with open(os.path.join(ROOT, ".github", "workflows", "deploy.yml")) as f:
        return yaml.safe_load(f)


def _deploy_commands(job):
    """The ``tools/deploy.py ...`` command lines of a job's run steps."""
    return [l.strip() for step in job.get("steps", []) for l in step.get("run", "").splitlines() if "tools/deploy.py" in l]


def _required_space():
    with open(SPACES, "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == SPACES_SHA256
    return [s["id"] for s in json.loads(raw)["spaces"] if s["required"]]


def test_the_copy_of_the_demo_list_is_the_recorded_one_and_names_one_required_space():
    assert _required_space() == ["rfick/disco-replay"]


def test_deploy_without_space_refuses_by_name(capsys):
    d = _deploy()
    for argv in ([], ["--zero"], ["--sha", "abc"]):
        with pytest.raises(SystemExit) as e:
            d.main(argv)
        assert e.value.code == 2
        assert "--space" in capsys.readouterr().err


def test_deploy_has_no_space_default_and_no_environment_fallback(monkeypatch, capsys):
    monkeypatch.setenv("DISCO_SPACE", STAGING_SPACE)
    with pytest.raises(SystemExit):
        _deploy().main([])
    assert "--space" in capsys.readouterr().err


def test_a_zero_deploy_never_targets_the_docker_space_and_the_reverse():
    d = _deploy()
    for docker in d.ACCEPTANCE_SPACES:
        with pytest.raises(SystemExit, match="Docker Space"):
            d.check_target(docker, zero=True)
    for zero in d.ZERO_SPACES:
        with pytest.raises(SystemExit, match="ZeroGPU Space"):
            d.check_target(zero, zero=False)
    d.check_target("rfick/disco-replay", zero=True)
    d.check_target(STAGING_SPACE, zero=False)


def test_the_required_demo_space_is_a_zero_target_and_the_staging_space_is_not():
    d = _deploy()
    assert _required_space()[0] in d.ZERO_SPACES
    assert STAGING_SPACE in d.ACCEPTANCE_SPACES and STAGING_SPACE not in d.ZERO_SPACES
    assert not hasattr(d, "DOCKER_SPACES") and RETIRED_DOCKER_SPACE not in d.ACCEPTANCE_SPACES + d.ZERO_SPACES


def test_main_refuses_a_mismatched_target_before_anything_else(capsys):
    d = _deploy()
    with pytest.raises(SystemExit, match="Docker Space"):
        d.main(["--zero", "--space", STAGING_SPACE])
    with pytest.raises(SystemExit, match="ZeroGPU Space"):
        d.main(["--space", "rfick/disco-replay"])


def test_the_workflow_demo_step_is_zero_onto_the_required_space_on_a_tag_behind_the_smoke_and_acceptance():
    wf = _workflow(); demo = wf["jobs"]["demo"]
    (cmd,) = _deploy_commands(demo)
    assert re.search(r"--zero\b", cmd) and re.search(rf"--space {re.escape(_required_space()[0])}(\s|$)", cmd), cmd
    assert "refs/tags/v" in demo["if"]
    assert set(demo["needs"]) == {"zero-smoke", "acceptance"}
    assert any("smoke_pinned.py" in s.get("run", "") for s in wf["jobs"]["zero-smoke"]["steps"])


def test_the_only_deploy_target_is_the_required_space_with_zero():
    """Every ``tools/deploy.py`` call of the release workflow is the demo's; there is no Docker job and no other Space."""
    wf = _workflow()
    calls = [(job, c) for job, spec in wf["jobs"].items() for c in _deploy_commands(spec)]
    assert [j for j, _ in calls] == ["demo"], calls
    (cmd,) = [c for _, c in calls]
    assert re.search(r"--zero\b", cmd) and re.search(rf"--space {re.escape(_required_space()[0])}(\s|$)", cmd), cmd
    assert "docker" not in wf["jobs"]
    assert RETIRED_DOCKER_SPACE not in re.findall(r"rfick/[\w-]+", json.dumps(wf))
    assert not os.path.exists(os.path.join(ROOT, "Dockerfile.space")) and not os.path.exists(os.path.join(ROOT, "tools", "image.yml"))


def test_the_staging_space_is_deployed_by_the_acceptance_workflow_only_and_never_with_zero():
    with open(os.path.join(ROOT, ".github", "workflows", "acceptance.yml")) as f:
        acc = yaml.safe_load(f)
    (cmd,) = _deploy_commands(acc["jobs"]["l4"])
    assert "--zero" not in cmd and '--space "$STAGING"' in cmd, cmd


def test_every_deploy_call_in_the_workflows_names_its_space():
    for name in sorted(os.listdir(os.path.join(ROOT, ".github", "workflows"))):
        with open(os.path.join(ROOT, ".github", "workflows", name)) as f:
            for line in f:
                if "tools/deploy.py" in line and not line.lstrip().startswith("#"):
                    assert "--space" in line, (name, line)
