"""The deploy waits for the Space's build and, on a failure stage, captures the build log and the run log BEFORE any
rollback: the Hub's build-log endpoint streams only the CURRENT build, so a rollback first would lose the failed
build's log. No network here: ``HfApi``, the log streams and ``snapshot_download`` are stubs."""
import importlib.util
import io
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRET_TOKEN = "hf_secret_token_do_not_leak"

BUILD_SSE = b'data: {"level": "info", "msg": "Collecting gradio"}\n\ndata: {"level": "error", "msg": "pip failed"}\n\n'
RUN_SSE = b'data: {"level": "info", "msg": "Running on local URL"}\n\n'


def _deploy():
    spec = importlib.util.spec_from_file_location("deploy_tool", os.path.join(ROOT, "tools", "deploy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeApi:
    """Stands in for ``HfApi``: serves the given stages in order (repeating the last), records uploads."""

    def __init__(self, stages, events):
        self._stages = list(stages)
        self.events = events

    def __call__(self, *a, **k):
        return self

    def upload_folder(self, folder_path, **kw):
        self.events.append(("upload", folder_path, kw.get("delete_patterns"), kw.get("commit_message")))

        class Info:
            commit_url = "stub-commit-url"
        return Info()

    def delete_space_variable(self, *a, **k):
        pass

    def delete_space_volumes(self, *a, **k):
        pass

    def add_space_variable(self, *a, **k):
        pass

    def get_space_runtime(self, *a, **k):
        stage = self._stages.pop(0) if len(self._stages) > 1 else self._stages[0]
        self.events.append(("stage", stage))

        class Runtime:
            pass
        runtime = Runtime()
        runtime.stage = stage
        return runtime


@pytest.fixture
def staged(monkeypatch, tmp_path):
    """The deploy's staging and preflight run offline; the Hub client, the log streams and snapshot_download are stubs."""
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
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(d.shutil, "which", lambda name: name)
    monkeypatch.setattr(d.subprocess, "run", run)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    import huggingface_hub
    events = []
    log_calls = []

    def open_stream(url, token):
        endpoint = url.rsplit("/", 1)[1]
        events.append(("log", endpoint))
        log_calls.append((url, token))
        payload = {"build": BUILD_SSE, "run": RUN_SSE}[endpoint]
        return io.BytesIO(payload)

    monkeypatch.setattr(d, "open_log_stream", open_stream)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: SECRET_TOKEN)

    def snapshot_download(repo_id, repo_type, revision):
        events.append(("snapshot", repo_id, repo_type, revision))
        local = tmp_path / "snapshot"
        local.mkdir(exist_ok=True)
        (local / "app.py").write_text("the reverted tree\n", encoding="utf-8")
        return str(local)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(d.time, "sleep", lambda seconds: None)
    return d, events, log_calls, invocations


def _install_api(monkeypatch, stages, events):
    import huggingface_hub
    api = FakeApi(stages, events)
    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    return api


def _argv(d, tmp_path, *extra):
    return ["--zero", "--space", d.ZERO_SPACES[0], "--sha", "0" * 40,
            "--log-dir", str(tmp_path / "logs"), *extra]


@pytest.mark.parametrize("stage", ["BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"])
def test_a_failure_stage_saves_both_logs_and_exits_naming_the_stage_and_the_paths(staged, monkeypatch, tmp_path, capsys, stage):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, [stage], events)
    with pytest.raises(SystemExit) as e:
        d.main(_argv(d, tmp_path))
    message = str(e.value.code)
    assert message.startswith(f"deploy_build_failed: {stage}; logs: "), message
    log_dir = tmp_path / "logs"
    build_log, run_log = log_dir / "build.log", log_dir / "run.log"
    for path in (build_log, run_log):
        assert str(path) in message
        assert path.exists()
    assert build_log.read_bytes() == BUILD_SSE
    assert run_log.read_bytes() == RUN_SSE
    out = capsys.readouterr().out
    assert f"stage {stage}" in out
    assert str(build_log) in out and str(run_log) in out
    assert [url.rsplit("/", 1)[1] for url, _ in log_calls] == ["build", "run"]
    assert all(url.startswith(f"https://huggingface.co/api/spaces/{d.ZERO_SPACES[0]}/logs/") for url, _ in log_calls)


def test_a_wait_that_times_out_is_a_failure_and_captures_the_logs(staged, monkeypatch, tmp_path):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILDING"], events)   # never leaves the build stages
    with pytest.raises(SystemExit) as e:
        d.main(_argv(d, tmp_path, "--wait-minutes", "0"))
    message = str(e.value.code)
    assert message.startswith("deploy_build_failed: TIMEOUT; logs: "), message
    assert (tmp_path / "logs" / "build.log").read_bytes() == BUILD_SSE
    assert (tmp_path / "logs" / "run.log").read_bytes() == RUN_SSE


def test_the_wait_polls_until_the_stage_leaves_the_build_stages(staged, monkeypatch, tmp_path, capsys):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILDING", "BUILDING", "RUNNING"], events)
    assert d.main(_argv(d, tmp_path, "--wait-minutes", "30")) is None
    assert [e[1] for e in events if e[0] == "stage"] == ["BUILDING", "BUILDING", "RUNNING"]
    assert log_calls == []
    assert "stage RUNNING" in capsys.readouterr().out


@pytest.mark.parametrize("waiting", ["RUNNING_BUILDING", "APP_STARTING", "RUNNING_APP_STARTING"])
def test_the_wait_keeps_waiting_through_the_stages_that_are_still_building(staged, monkeypatch, tmp_path, waiting):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILDING", waiting, waiting, "RUNNING"], events)
    assert d.main(_argv(d, tmp_path)) is None
    assert [e[1] for e in events if e[0] == "stage"] == ["BUILDING", waiting, waiting, "RUNNING"]
    assert log_calls == []


@pytest.mark.parametrize("waiting", ["RUNNING_BUILDING", "APP_STARTING", "RUNNING_APP_STARTING"])
def test_a_build_error_after_a_still_building_stage_saves_the_logs(staged, monkeypatch, tmp_path, waiting):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, [waiting, "BUILD_ERROR"], events)
    with pytest.raises(SystemExit, match="deploy_build_failed: BUILD_ERROR; logs: "):
        d.main(_argv(d, tmp_path))
    assert (tmp_path / "logs" / "build.log").read_bytes() == BUILD_SSE
    assert [url.rsplit("/", 1)[1] for url, _ in log_calls] == ["build", "run"]


def test_a_paused_space_is_not_a_success_and_saves_the_logs(staged, monkeypatch, tmp_path):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["PAUSED"], events)
    with pytest.raises(SystemExit, match="deploy_build_failed: PAUSED; logs: "):
        d.main(_argv(d, tmp_path))
    assert len(log_calls) == 2


def test_a_success_stage_captures_no_logs_and_exits_zero(staged, monkeypatch, tmp_path, capsys):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["RUNNING"], events)
    assert d.main(_argv(d, tmp_path)) is None
    assert log_calls == []
    assert not (tmp_path / "logs").exists()
    assert "stage RUNNING" in capsys.readouterr().out


def test_the_rollback_runs_only_after_the_logs_are_saved(staged, monkeypatch, tmp_path, capsys):
    """The order, asserted through the recorded events: both log streams captured strictly before the rollback."""
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILD_ERROR", "RUNNING"], events)
    with pytest.raises(SystemExit, match=r"deploy_build_failed: BUILD_ERROR; logs: "):
        d.main(_argv(d, tmp_path, "--rollback-to", "abc123def456"))
    assert len(log_calls) == 2                                   # both logs were fetched
    assert (tmp_path / "logs" / "build.log").read_bytes() == BUILD_SSE
    assert (tmp_path / "logs" / "run.log").read_bytes() == RUN_SSE
    kinds = [e[0] for e in events]
    # the capture (both log streams) comes strictly before the rollback's snapshot and upload
    assert kinds == ["upload", "stage", "log", "log", "snapshot", "upload", "stage"], kinds
    uploads = [e for e in events if e[0] == "upload"]
    assert len(uploads) == 2                                     # the deploy upload, then the rollback upload
    _, folder, delete_patterns, message = uploads[1]
    assert folder == str(tmp_path / "snapshot")
    assert delete_patterns == ["*"]                               # covers every path: the result equals the revision
    assert "abc123def456"[:12] in message
    assert ("snapshot", d.ZERO_SPACES[0], "space", "abc123def456") in events
    assert "stage after rollback RUNNING" in capsys.readouterr().out


def test_without_the_flag_there_is_no_rollback(staged, monkeypatch, tmp_path):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["RUNTIME_ERROR"], events)
    with pytest.raises(SystemExit, match="deploy_build_failed: RUNTIME_ERROR; logs: "):
        d.main(_argv(d, tmp_path))
    assert [e[0] for e in events] == ["upload", "stage", "log", "log"]
    assert len(log_calls) == 2


def test_the_token_is_never_in_a_written_file_or_a_printed_line(staged, monkeypatch, tmp_path, capsys):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILD_ERROR", "RUNNING"], events)
    with pytest.raises(SystemExit):
        d.main(_argv(d, tmp_path, "--rollback-to", "abc123def456"))
    assert [token for _, token in log_calls] == [SECRET_TOKEN, SECRET_TOKEN]   # the logs ARE fetched with it
    captured = capsys.readouterr()
    assert SECRET_TOKEN not in captured.out and SECRET_TOKEN not in captured.err
    for path in (tmp_path / "logs").rglob("*"):
        if path.is_file():
            assert SECRET_TOKEN not in path.read_bytes().decode("utf-8", "replace")
            assert SECRET_TOKEN not in path.name
    assert SECRET_TOKEN not in str(events)


def test_the_default_log_dir_is_a_new_timestamped_directory(staged, monkeypatch, tmp_path):
    d, events, log_calls, _ = staged
    _install_api(monkeypatch, ["BUILD_ERROR"], events)
    monkeypatch.chdir(tmp_path)
    argv = ["--zero", "--space", d.ZERO_SPACES[0], "--sha", "0" * 40]
    with pytest.raises(SystemExit, match="deploy_build_failed: BUILD_ERROR; logs: "):
        d.main(argv)
    created = [p for p in tmp_path.iterdir() if p.is_dir() and re.fullmatch(r"deploy-logs-\d{8}-\d{6}", p.name)]
    assert len(created) == 1
    assert (created[0] / "build.log").read_bytes() == BUILD_SSE
    assert (created[0] / "run.log").read_bytes() == RUN_SSE
