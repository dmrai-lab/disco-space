"""The L4 Job installs the Space's staged requirements, checks the installed wheels against the lock,
and runs the torch backend through ``space.app.run_pipeline``."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHA = "0" * 40


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"{name}_stack", os.path.join(ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _installs(script):
    """The ``pip install`` lines after pip itself is pinned."""
    return [l.strip() for l in script.splitlines() if l.strip().startswith("pip install")]


def test_the_job_installs_staged_pins_verbatim_and_the_startup_check_holds_the_hashes(tmp_path):
    gate, deploy = _tool("gate_job"), _tool("deploy")
    body = gate.script("o/r", SHA)
    (install,) = [line for line in _installs(body) if " -r " in line]
    assert re.findall(r" -r (\S+)", install) == ["requirements.txt"]
    assert "--no-deps" in install.split()
    assert "--require-hashes" not in install.split()
    assert '--report "$DISCO_ZERO_INSTALL_REPORT"' in install

    before_install, after_install = body.split(f"\n{install}\n")
    _, stage = before_install.split("\ncd /app\n")
    startup = 'python -c "import app"'
    _, _, through_startup = after_install.partition(f"\n{startup}\n")
    assert through_startup and "pytest tests/test_acceptance.py" in through_startup

    # Give the real entry installed metadata and a wheel digest outside the lock.
    name, version, _ = deploy.read_lock(Path(ROOT, deploy.ZERO_LOCK))[0]
    normalized = name.replace("-", "_")
    dist = tmp_path / f"{normalized}-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
    digest = "0" * 64
    report = {"version": "1", "install": [{
        "metadata": {"name": name, "version": version},
        "download_info": {
            "url": f"https://example.org/{normalized}-{version}-py3-none-any.whl",
            "archive_info": {"hashes": {"sha256": digest}},
        },
    }]}
    (tmp_path / "zero-install.json").write_text(json.dumps(report), encoding="utf-8")
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", PYTHONPATH=ROOT)
    env.pop("SPACE_ID", None)
    env.pop("DISCO_ZERO_INSTALL_REPORT", None)
    result = subprocess.run(["bash", "-e", "-c", stage + "\n" + startup], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    staged = (tmp_path / "requirements.txt").read_bytes()
    for config in (deploy.DEFAULT_CONFIG, "brain.toml"):
        assert staged == deploy.zero_requirements(ROOT, config).encode("utf-8")
    assert result.returncode == 1
    assert f"zero_lock_mismatch: {name} installed {version} / {digest}, locked {version}" in result.stderr


def test_the_job_installs_nothing_beside_the_staged_pins_but_pinned_test_tooling_without_dependencies():
    others = [l for l in _installs(_tool("gate_job").script("o/r", SHA)) if " -r " not in l]
    assert len(others) == 1 and "--no-deps" in others[0]
    pkgs = re.findall(r"\b([A-Za-z][\w.-]*)==", others[0])
    assert sorted(pkgs) == ["iniconfig", "pluggy", "pytest"]


def test_the_job_runs_the_torch_backend_and_the_acceptance_tests_on_the_python_of_the_lock():
    gate = _tool("gate_job")
    body = gate.script("o/r", SHA)
    assert re.search(r"(^|\s)DISCO_BACKEND=torch(\s|$)", body) and "tests/test_acceptance.py" in body
    assert "jax" not in body.lower().replace("jax-", "")
    assert gate.IMAGE == "python:3.10-slim"
    assert "requirements-zero.txt) echo 3.10" in open(os.path.join(ROOT, "tools", "lock.sh")).read()


def test_the_acceptance_query_goes_through_the_pages_entry_on_the_torch_backend():
    text = open(os.path.join(ROOT, "tests", "test_acceptance.py")).read()
    assert "A.run_pipeline(A.compute" in text and 'P.backend(CFG) == "torch"' in text


def _workflow(name):
    return yaml.load(Path(ROOT, ".github", "workflows", name).read_text(), Loader=yaml.BaseLoader)


def test_the_other_workflows_install_the_same_lock():
    for name in ("tests.yml", "lock.yml", "deploy.yml"):
        text = Path(ROOT, ".github", "workflows", name).read_text()
        assert "requirements-zero.lock" in text, name
        assert not re.search(r"requirements\.(txt|lock)", text), name


@pytest.mark.parametrize("workflow,job,locks", [
    ("tests.yml", "cpu", ["requirements-zero.lock", "requirements-tools.lock"]),
    ("lock.yml", "zero", ["requirements-zero.lock"]),
    ("deploy.yml", "zero-smoke", ["requirements-zero.lock"]),
])
def test_workflows_install_the_expected_locks_with_hashes(workflow, job, locks):
    steps = _workflow(workflow)["jobs"][job]["steps"]
    installs = [line for step in steps for line in _installs(step.get("run", "")) if " -r " in line]
    (install,) = installs
    assert "--require-hashes" in install.split()
    assert re.findall(r" -r (\S+)", install) == locks


@pytest.mark.parametrize("timeout,expected", [("75m", "75m"), (None, "45m"), ("1h", None)])
def test_acceptance_workflow_passes_a_valid_timeout_and_refuses_a_bad_one(tmp_path, timeout, expected):
    workflow = _workflow("acceptance.yml")
    triggers = workflow["on"]
    definition = triggers["workflow_dispatch"]["inputs"]["timeout"]
    assert definition["type"] == "string" and definition["default"] == "45m"
    assert triggers["workflow_call"] == {}
    (step,) = [step for step in workflow["jobs"]["l4"]["steps"] if "tools/gate_job.py" in step.get("run", "")]
    assert step["env"]["GATE_TIMEOUT"] == "${{ inputs.timeout || '45m' }}"
    (tmp_path / "huggingface_hub.py").write_text('''
from types import SimpleNamespace

def get_token():
    raise AssertionError("the workflow supplies a token")

class HfApi:
    def __init__(self, *, token):
        pass

    def run_job(self, *, timeout, **kwargs):
        print(f"submitted timeout={timeout}")
        return SimpleNamespace(id="stub")

    def wait_for_job(self, *args, **kwargs):
        return SimpleNamespace(status=SimpleNamespace(stage="COMPLETED"))

    def fetch_job_logs(self, **kwargs):
        return ["=== GATE PASSED"]
''')
    env = dict(os.environ, HF_TOKEN="stub", GATE_TIMEOUT=timeout or definition["default"],
               PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", PYTHONPATH=str(tmp_path))
    command = step["run"].replace("${{ github.repository }}", "o/r").replace("${{ github.sha }}", SHA)
    result = subprocess.run(["bash", "-e", "-c", command], cwd=ROOT, env=env, capture_output=True, text=True)
    if expected is None:
        assert result.returncode == 2 and "--timeout: expected a timeout in minutes" in result.stderr
        assert "submitted timeout=" not in result.stdout
    else:
        assert result.returncode == 0, result.stderr
        assert f"submitted timeout={expected}\n" in result.stdout


def test_no_docker_variant_and_no_staging_space_is_named_anywhere():
    tracked = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    assert not [f for f in tracked if re.search(r"dockerfile|entrypoint\.sh|^requirements(\.txt|\.lock)$", f, re.I)], tracked
    this = os.path.join("tests", "test_acceptance_stack.py")
    # the names are built, so this file does not name what it forbids
    banned = [re.compile(p, re.I) for p in ("disco-" + "staging", "docker" + "file", "ACCEPTANCE" + "_SPACES")]
    named = []
    for f in tracked:
        if f == this or not f.endswith((".py", ".yml", ".md", ".toml", ".sh", ".txt")) or f.startswith("data/"):
            continue
        with open(os.path.join(ROOT, f), errors="replace") as fh:
            for n, line in enumerate(fh, 1):
                if any(b.search(line) for b in banned):
                    named.append((f, n, line.strip()[:80]))
    assert named == [], named
