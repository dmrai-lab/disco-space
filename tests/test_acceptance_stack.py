"""The acceptance gate tests WHAT SHIPS: the L4 Job installs the very file the deploy stages as the Space's
``requirements.txt`` (the zero lock, hashes required), runs the torch backend through ``space.app.run_pipeline``, and no
Docker variant or staging Space is named anywhere in the repository."""
import importlib.util
import os
import re
import subprocess

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHA = "0" * 40


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"{name}_stack", os.path.join(ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _installs(script):
    """The ``pip install`` lines of the job script (the pip self-pin aside): the lock's, the test tooling's."""
    return [l.strip() for l in script.splitlines() if l.strip().startswith("pip install")]


def _lock_install(script):
    (line,) = [l for l in _installs(script) if " -r " in l]
    return line


def test_the_job_installs_the_deploys_staged_requirements_verbatim_with_hashes_required():
    gate, deploy = _tool("gate_job"), _tool("deploy")
    line = _lock_install(gate.script("o/r", SHA))
    assert "--require-hashes" in line and "--no-deps" in line
    named = re.search(r" -r (\S+)", line).group(1)
    assert named == gate.LOCK == deploy.ZERO_LOCK == "requirements-zero.lock"
    with open(os.path.join(ROOT, named)) as f:
        installed = f.read()
    # what the deploy stages as the Space's requirements.txt, for the demo and the brain Space alike
    assert installed == deploy.zero_requirements(ROOT, deploy.DEFAULT_CONFIG) == deploy.zero_requirements(ROOT, "brain.toml")


def test_the_job_installs_nothing_beside_the_lock_but_pinned_test_tooling_without_dependencies():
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


def test_the_other_workflows_install_the_same_lock():
    for name in ("tests.yml", "lock.yml", "deploy.yml"):
        text = open(os.path.join(ROOT, ".github", "workflows", name)).read()
        assert "requirements-zero.lock" in text, name
        assert not re.search(r"requirements\.(txt|lock)", text), name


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
