"""What the ZeroGPU deploy ships as the Space's ``requirements.txt`` is the hash lock (``requirements-zero.lock``), not the floating
input (``requirements-zero.txt``): the live Space installs the versions the smoke ran on, each with its sha256."""
import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+?)(?: \\)?$")


def _deploy():
    spec = importlib.util.spec_from_file_location("deploy_tool", os.path.join(ROOT, "tools", "deploy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pins(text):
    """{name: (version, [sha256, ...])} of a pip requirements text."""
    out, name = {}, None
    for line in text.splitlines():
        m = PIN.match(line)
        if m:
            name = m.group(1).lower(); out[name] = (m.group(2), [])
        elif line.strip().startswith("--hash=sha256:"):
            out[name][1].append(line.strip().split(":")[1].rstrip(" \\"))
    return out


def test_the_uploaded_requirements_equal_the_locks_pins_with_their_hashes():
    d = _deploy()
    lock = open(os.path.join(ROOT, "requirements-zero.lock")).read()
    shipped = d.zero_requirements(ROOT, d.DEFAULT_CONFIG)
    assert shipped == lock
    pins = _pins(shipped)
    assert pins["spaces"][0] == "0.53.0" and pins["gradio"][0] == "6.28.0"
    assert all(h for _, h in pins.values()), "every shipped pin carries its sha256"


def test_the_floating_input_is_not_what_ships():
    d = _deploy()
    floating = open(os.path.join(ROOT, "requirements-zero.txt")).read()
    assert d.zero_requirements(ROOT, d.DEFAULT_CONFIG) != floating
    assert not re.search(r"^[^#\n]*(>=|<)", d.zero_requirements(ROOT, d.DEFAULT_CONFIG), re.M), "no floating specifier ships"


def test_the_brain_space_takes_the_same_lock():
    d = _deploy()
    assert not os.path.exists(os.path.join(ROOT, d.requirements_for("brain.toml")))
    assert d.zero_requirements(ROOT, "brain.toml") == d.zero_requirements(ROOT, d.DEFAULT_CONFIG)


def test_a_configuration_with_pins_outside_the_lock_is_refused(tmp_path):
    d = _deploy()
    (tmp_path / "requirements-zero.lock").write_text("numpy==2.0.0 --hash=sha256:" + "0" * 64 + "\n")
    assert d.zero_requirements(str(tmp_path), "x.toml").startswith("numpy==2.0.0")
    (tmp_path / "requirements-x-zero.txt").write_text("numpy==2.1.0\n")
    with pytest.raises(SystemExit, match="no hash"):
        d.zero_requirements(str(tmp_path), "x.toml")


def test_main_stages_the_lock_as_requirements_txt(tmp_path, monkeypatch):
    """``main --zero`` through a stub Hub client: the folder it uploads has the lock's text as requirements.txt."""
    import huggingface_hub
    seen = {}

    class Api:
        def __init__(self, *a, **k): pass
        def upload_folder(self, folder_path, **kw):
            seen["requirements"] = open(os.path.join(folder_path, "requirements.txt")).read()
            seen["root_files"] = os.listdir(folder_path)
            seen["files"] = {name for _, _, files in os.walk(folder_path) for name in files}
            seen["delete"] = kw["delete_patterns"]
            class Info: commit_url = "stub"
            return Info()
        def delete_space_variable(self, *a, **k): pass
        def delete_space_volumes(self, *a, **k): pass
        def get_space_runtime(self, *a, **k):
            class R: stage = "stub"
            return R()
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    _deploy().main(["--zero", "--space", "rfick/disco-replay", "--sha", "0" * 40])
    assert seen["requirements"] == open(os.path.join(ROOT, "requirements-zero.lock")).read()
    assert "requirements.txt" in seen["root_files"]
    assert {"requirements-zero.lock", "requirements-tools.lock", "requirements-tools.txt"}.isdisjoint(seen["files"])
    assert "dipy" not in _pins(seen["requirements"])
