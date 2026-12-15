"""Exercise ZeroGPU staging and the combined pip command without a network."""
import importlib.util
import os
import re
import subprocess
from pathlib import Path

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


def test_staged_requirements_equal_the_ordered_lock_pins_without_hashes_or_builder_owned_names():
    d = _deploy()
    lock = open(os.path.join(ROOT, "requirements-zero.lock")).read()
    shipped = d.zero_requirements(ROOT, d.DEFAULT_CONFIG)
    pins = _pins(lock)
    assert shipped == "".join(f"{name}=={version}\n" for name, (version, _) in pins.items()
                              if name not in d.BUILDER_OWNED_NAMES)
    assert "--hash" not in shipped
    assert pins["gradio"][0] == "6.28.0"


def test_staged_requirements_contain_no_builder_owned_name():
    d = _deploy()
    shipped = d.zero_requirements(ROOT, d.DEFAULT_CONFIG)
    assert {"spaces", "gradio"} <= set(d.BUILDER_OWNED_NAMES)
    assert d.builder_owned_in(shipped) == []
    assert "torch==" in shipped and not re.search(r"^(spaces|gradio)==", shipped, re.M)


def test_the_lock_gradio_equals_the_readme_sdk_version():
    lock = _pins(open(os.path.join(ROOT, "requirements-zero.lock")).read())
    for readme in ("README-zero.md", "README-brain-zero.md"):
        sdk = re.search(r"^sdk_version:\s*(\S+)", open(os.path.join(ROOT, readme)).read(), re.M)[1]
        assert lock["gradio"][0] == sdk, readme


def test_the_preflight_command_is_the_builders_and_every_exact_pin_in_it_is_builder_owned():
    d = _deploy()
    assert d.ZERO_BUILDER_EXTRAS == ("uvicorn>=0.14.0", "websockets>=10.4", "spaces==0.52.1", "requests")
    exact = {re.match(r"[A-Za-z0-9_.-]+", spec)[0] for spec in (*d.ZERO_BUILDER_EXTRAS, "gradio[oauth,mcp]==x") if "==" in spec}
    assert exact <= set(d.BUILDER_OWNED_NAMES)


def test_the_preflight_refuses_staged_requirements_naming_a_builder_owned_package(monkeypatch, tmp_path):
    d = _deploy()
    monkeypatch.setattr(d.subprocess, "run", lambda *a, **k: pytest.fail("the refusal comes before any pip run"))
    staged = tmp_path / "upload"
    staged.mkdir()
    (staged / "README.md").write_text("---\nsdk_version: 6.28.0\n---\n")
    (staged / "requirements.txt").write_text("numpy==2.0.0\nSpaces==0.53.0\n")
    with pytest.raises(SystemExit, match=r"builder-owned packages: spaces"):
        d.zero_preflight(staged, tmp_path)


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


@pytest.fixture
def offline_pip(monkeypatch, tmp_path):
    d = _deploy()
    invocations = []

    def run(command, *, capture_output, text):
        invocations.append(command)
        if command[2] == "venv":
            return subprocess.CompletedProcess(command, 0, "", "")
        requirements = Path(command[command.index("-r") + 1])
        assert command == [
            str(requirements.parent.parent / "preflight" / "bin" / "python"), "-m", "pip",
            "install", "--no-cache-dir", "-r", str(requirements), "torch<=2.13.0",
            "gradio[oauth,mcp]==6.28.0", "uvicorn>=0.14.0", "websockets>=10.4", "spaces==0.52.1", "requests",
            "--dry-run", "--report", str(requirements.parent.parent / "preflight.json"),
        ]
        if "--hash=" in requirements.read_text(encoding="utf-8"):
            return subprocess.CompletedProcess(command, 1, "",
                                               "ERROR: Hashes are required in --require-hashes mode for torch")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(d.shutil, "which", lambda name: name)
    monkeypatch.setattr(d.subprocess, "run", run)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    return d, invocations


def test_main_stages_pins_and_lock_and_preflights_before_upload(monkeypatch, offline_pip, capsys):
    d, invocations = offline_pip
    import huggingface_hub
    seen = {}

    class Api:
        def __init__(self, *a, **k): pass
        def upload_folder(self, folder_path, **kw):
            assert [call[2] for call in invocations] == ["venv", "pip"]
            seen["requirements"] = open(os.path.join(folder_path, "requirements.txt")).read()
            seen["lock"] = Path(folder_path, "requirements-zero.lock").read_bytes()
            seen["root_files"] = os.listdir(folder_path)
            seen["files"] = {name for _, _, files in os.walk(folder_path) for name in files}
            seen["delete"] = kw["delete_patterns"]
            class Info: commit_url = "stub"
            return Info()
        def delete_space_variable(self, *a, **k): pass
        def delete_space_volumes(self, *a, **k): pass
        def get_space_runtime(self, *a, **k):
            class R: stage = "RUNNING"
            return R()
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    d.main(["--zero", "--space", d.ZERO_SPACES[0], "--sha", "0" * 40])
    assert "zero_preflight: pip resolved requirements.txt and the ZeroGPU builder extras" in capsys.readouterr().out
    assert seen["requirements"] == d.zero_requirements(ROOT, d.DEFAULT_CONFIG)
    assert seen["lock"] == Path(ROOT, "requirements-zero.lock").read_bytes()
    assert "requirements.txt" in seen["root_files"]
    assert {"requirements-tools.lock", "requirements-tools.txt", "preflight.json"}.isdisjoint(seen["files"])
    assert "requirements-*zero.lock" not in seen["delete"]
    assert "dipy" not in _pins(seen["requirements"])


def test_hashed_staging_is_refused_before_upload(monkeypatch, offline_pip):
    d, invocations = offline_pip
    import huggingface_hub

    def refuse_hub(*args, **kwargs):
        pytest.fail("hashed staging reached the Hub client")

    lock = "torch==2.13.0 \\\n    --hash=sha256:" + "0" * 64 + "\n"
    monkeypatch.setattr(d, "zero_requirements", lambda root, config: lock)
    monkeypatch.setattr(huggingface_hub, "HfApi", refuse_hub)
    with pytest.raises(SystemExit, match=r"(?s)zero_preflight: pip failed.*Hashes are required .* for torch"):
        d.main(["--zero", "--space", d.ZERO_SPACES[0], "--sha", "0" * 40])
    assert [call[2] for call in invocations] == ["venv", "pip"]
