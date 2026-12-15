"""Deploy this checkout to a Space: the files it needs (workflows left out), one commit on the Space repo naming the
source commit.

    HF_TOKEN=... python tools/deploy.py --space <owner/name> [--sha <git sha>] [--zero] [--config brain.toml]

``--space`` is required: there is no default target (a default would one day push the demo's files to the wrong Space). The demo, ``rfick/disco-replay``, is a ZeroGPU Space (``--zero``, the Gradio SDK; Hugging Face
installs the exact pins staged from ``requirements-zero.lock``: :func:`zero_requirements`).
Every Space is a ZeroGPU Space: there is no other deployment (the acceptance test runs on the release's own stack,
acceptance.yml, and deploys nothing). A deploy without ``--zero`` is refused.

``--config`` names the configuration the Space serves (a file in ``space/``; ``config.toml``, the DiSCo Space, by
default): the deploy sets the Space variable ``DISCO_CONFIG`` to it (and removes it for the default), and a ZeroGPU
deployment takes ``README-zero.md`` for the default and ``README-<stem>-zero.md`` for another (``brain.toml`` ->
``README-brain-zero.md``). ``rfick/brain-zero`` is this repository deployed with ``--zero --config brain.toml``.

The Spaces read their data from the Hub at the config's revision when their container starts (disco-space#4: the
bucket is retired), so the deploy also removes a ``DISCO_MOMENTS`` variable and any mounted volume it finds.

After the upload the deploy WAITS for the Space's build: it polls ``HfApi.get_space_runtime(space).stage`` until the
stage leaves the build stages or ``--wait-minutes`` (default 30) runs out, and reports the final stage. On a failure
stage (``BUILD_ERROR``, ``RUNTIME_ERROR``, ``CONFIG_ERROR``, or the wait timing out) it captures the logs BEFORE
anything else -- the build log (``/api/spaces/<space>/logs/build``) and the run log (``/logs/run``), both SSE streams
of ``data: {...}`` lines, read to the end or a byte cap and saved under ``--log-dir`` (default: a new timestamped
directory) -- and then exits non-zero naming the stage and the log paths
(``deploy_build_failed: <stage>; logs: <paths>``). Only after the logs are saved does an optional ``--rollback-to
<revision>`` restore the Space to that revision's exact file tree (``snapshot_download`` of the revision,
``upload_folder`` with ``delete_patterns`` covering every path), then wait for RUNNING and report. The logs are
fetched with the same token ``HfApi`` uses (``huggingface_hub.get_token()``); the token is never printed and never
part of a file name.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from space.zero_lock import BUILDER_OWNED as BUILDER_OWNED_NAMES, ZERO_LOCK, canonical_name, is_builder_owned, read_lock

# The deploy targets: the demo and the brain Space, both ZeroGPU Spaces (deployed with --zero).
ZERO_SPACES = ("rfick/disco-replay", "rfick/brain-zero")


def check_target(space, zero):
    """Refuses a deploy that is not the ZeroGPU deployment (``--zero``) onto a ZeroGPU Space."""
    if not zero:
        raise SystemExit(f"{space}: only the ZeroGPU deployment exists, deploy with --zero")
    if space not in ZERO_SPACES:
        raise SystemExit(f"{space} is not a ZeroGPU Space of this repository ({', '.join(ZERO_SPACES)})")


IGNORE = [".git/*", "__pycache__/*", "*.pyc", ".github/*", ".pytest_cache/*", ".gitignore", "gate.json"]   # tests and tools go too (the Space ships what the acceptance job ran)


def retire_bucket(api, space):
    """No ``DISCO_MOMENTS`` variable and no volume on ``space``: the app then downloads the layout from the Hub."""
    try:
        api.delete_space_variable(space, "DISCO_MOMENTS")
        print("removed the DISCO_MOMENTS variable")
    except Exception as e:                                  # absent already, or the API says so
        print("DISCO_MOMENTS variable:", repr(e)[:120])
    try:
        api.delete_space_volumes(space)
        print("volumes removed")
    except Exception as e:                                  # "has no attached volumes" is the state we want
        print("no volumes mounted" if "no attached" in str(e) else f"volumes: {e!r}"[:160])


DEFAULT_CONFIG = "config.toml"


def readme_for(config):
    """The ZeroGPU README of a configuration: ``README-zero.md`` for the default, ``README-<stem>-zero.md`` else."""
    return "README-zero.md" if config == DEFAULT_CONFIG else f"README-{os.path.splitext(config)[0]}-zero.md"


def requirements_for(config):
    """The file of the pins a configuration would replace: ``requirements-<stem>-zero.txt``. A configuration has none
    (:func:`zero_requirements` refuses one: a replaced pin has no hashes)."""
    return f"requirements-{os.path.splitext(config)[0]}-zero.txt"


# The Space builder's own pip command, read from a Space build log (the "RUN ... pip install" line of a BUILD_ERROR log):
#   pip install --no-cache-dir -r /tmp/requirements.txt "torch<=2.13.0" gradio[oauth,mcp]==<sdk_version> "uvicorn>=0.14.0"
#       "websockets>=10.4" spaces==0.52.1 requests
# torch comes first and gradio carries the staged README's sdk_version; these are the rest, in the builder's order. The
# builder's versions are not ours to choose and can change: a build log showing a different command is the signal to
# update this tuple (and space.zero_lock.BUILDER_OWNED when it names another exactly pinned package).
ZERO_BUILDER_TORCH = "torch<=2.13.0"
ZERO_BUILDER_EXTRAS = ("uvicorn>=0.14.0", "websockets>=10.4", "spaces==0.52.1", "requests")


def zero_requirements(root, config):
    """Stage exact lock pins for the builder's shared pip command, leaving out the packages the builder owns."""
    own = requirements_for(config)
    if os.path.exists(os.path.join(root, own)):
        raise SystemExit(f"{own} replaces pins of the lock: re-lock instead (tools/lock.sh), a pin outside the lock has no hash")
    return "".join(f"{name}=={version}\n" for name, version, _ in read_lock(Path(root) / ZERO_LOCK)
                   if not is_builder_owned(name))


def builder_owned_in(requirements):
    """The builder-owned package names a requirements text pins."""
    names = (re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", line.strip()) for line in requirements.splitlines())
    return sorted({canonical_name(m[0]) for m in names if m and is_builder_owned(m[0])})


def zero_preflight(staged, scratch):
    """Resolve the staged pins and the builder's extras together in a fresh venv."""
    readme = (staged / "README.md").read_text(encoding="utf-8").split("---", 2)
    sdk = re.search(r"^sdk_version:[ \t]*([0-9][a-zA-Z0-9.+-]*)[ \t]*$", readme[1], re.M) if len(readme) == 3 else None
    if not sdk:
        raise SystemExit("zero_preflight: README.md is missing sdk_version")
    python = sys.executable if sys.version_info[:2] == (3, 10) else shutil.which("python3.10")
    if python is None:
        raise SystemExit("zero_preflight: python3.10 is required for the ZeroGPU build")
    owned = builder_owned_in((staged / "requirements.txt").read_text(encoding="utf-8"))
    if owned:
        raise SystemExit(f"zero_preflight: requirements.txt names builder-owned packages: {', '.join(owned)}")
    env = scratch / "preflight"
    commands = [
        [python, "-m", "venv", str(env)],
        [str(env / "bin" / "python"), "-m", "pip", "install", "--no-cache-dir",
         "-r", str(staged / "requirements.txt"), ZERO_BUILDER_TORCH, f"gradio[oauth,mcp]=={sdk[1]}", *ZERO_BUILDER_EXTRAS,
         "--dry-run", "--report", str(scratch / "preflight.json")],
    ]
    for command in commands:
        try:
            result = subprocess.run(command, capture_output=True, text=True)
        except OSError as exc:
            raise SystemExit(f"zero_preflight: {command[2]}: {exc}") from exc
        if result.returncode:
            raise SystemExit(f"zero_preflight: {command[2]} failed\n{result.stdout}{result.stderr}")
    print("zero_preflight: pip resolved requirements.txt and the ZeroGPU builder extras")


def set_config(api, space, config):
    """``DISCO_CONFIG`` on the Space: the configuration's name, absent for the default."""
    if config == DEFAULT_CONFIG:
        try:
            api.delete_space_variable(space, "DISCO_CONFIG")
            print("removed the DISCO_CONFIG variable (the default configuration)")
        except Exception as e:                              # absent already
            print("DISCO_CONFIG variable:", repr(e)[:120])
    else:
        api.add_space_variable(space, "DISCO_CONFIG", config)
        print(f"DISCO_CONFIG = {config}")


# The build wait: the stages the runtime is still building in, the stages that mean the build failed, and the label
# reported when the wait runs out. The Hub's build-log endpoint streams only the CURRENT build, so a failed build's
# log is lost unless it is captured before anything else (a rollback first would overwrite it).
# A build has ended only at one of the ENDED_STAGES; every other stage (BUILDING, APP_STARTING, and the RUNNING_BUILDING /
# RUNNING_APP_STARTING stages in which the OLD app still serves while the new one builds) is still building.
SUCCESS_STAGE = "RUNNING"
FAILURE_STAGES = frozenset({"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"})
IDLE_STAGES = frozenset({"PAUSED", "STOPPED", "SLEEPING", "NO_APP_FILE", "DELETING"})
ENDED_STAGES = frozenset({SUCCESS_STAGE}) | FAILURE_STAGES | IDLE_STAGES
TIMEOUT_STAGE = "TIMEOUT"
POLL_SECONDS = 15

# The log capture caps: an SSE stream is read to the end, or to this many bytes, whichever comes first.
LOG_BYTE_CAP = 10 * 1024 * 1024
LOG_READ_TIMEOUT = 30


def log_url(space, endpoint):
    """A Space log endpoint: ``build`` or ``run``, an SSE stream of ``data: {...}`` lines."""
    return f"https://huggingface.co/api/spaces/{space}/logs/{endpoint}"


def wait_for_stage(api, space, minutes, poll_seconds=POLL_SECONDS):
    """Polls the Space's stage until it reaches an ended stage (RUNNING, a failure, paused or
    stopped) or ``minutes`` runs out; returns the final stage (``TIMEOUT`` when the wait ran out while still building)."""
    deadline = time.monotonic() + minutes * 60
    while True:
        stage = api.get_space_runtime(space).stage
        if stage in ENDED_STAGES:
            return stage
        if time.monotonic() + poll_seconds > deadline:
            return TIMEOUT_STAGE
        time.sleep(poll_seconds)


def open_log_stream(url, token):
    """Opens a log endpoint with the Hub token in the Authorization header (never logged, never a file name)."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    return urllib.request.urlopen(request, timeout=LOG_READ_TIMEOUT)


def read_log(stream, byte_cap=LOG_BYTE_CAP):
    """Reads an SSE log stream to the end or the byte cap, whichever comes first."""
    chunks, total = [], 0
    while total < byte_cap:
        chunk = stream.read(min(65536, byte_cap - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def save_logs(space, log_dir, token, byte_cap=LOG_BYTE_CAP):
    """Saves the build log and the run log of ``space`` under ``log_dir``; returns their paths."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, endpoint in (("build.log", "build"), ("run.log", "run")):
        with open_log_stream(log_url(space, endpoint), token) as stream:
            data = read_log(stream, byte_cap)
        dest = log_dir / name
        dest.write_bytes(data)
        paths.append(str(dest))
        print("saved", dest)
    return paths


def rollback_to(api, space, revision, minutes):
    """Restores ``space`` to ``revision``'s exact file tree: the revision is downloaded and uploaded back with
    ``delete_patterns`` covering every path, so the result equals the revision byte for byte. Then waits for
    RUNNING and reports the stage."""
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id=space, repo_type="space", revision=revision)
    api.upload_folder(folder_path=local, repo_id=space, repo_type="space", delete_patterns=["*"],
                      commit_message=f"disco-space rollback to {revision[:12]}")
    stage = wait_for_stage(api, space, minutes)
    print("stage after rollback", stage)
    return stage


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="the Space to deploy to, owner/name: no default")
    ap.add_argument("--sha", default=None)
    ap.add_argument("--zero", action="store_true", help="the ZeroGPU (Gradio SDK) deployment: README-zero.md, locked pins as requirements.txt, app.py")
    ap.add_argument("--config", default=os.environ.get("DISCO_CONFIG", DEFAULT_CONFIG), help="the configuration in space/ the Space serves (DISCO_CONFIG)")
    ap.add_argument("--wait-minutes", type=float, default=30.0, help="minutes to wait for the Space's build to end (default 30)")
    ap.add_argument("--log-dir", default=None, help="where a failed build's logs are saved (default: a new timestamped directory)")
    ap.add_argument("--rollback-to", default=None, metavar="REVISION", help="after the logs are saved, restore the Space to this revision's exact file tree, then wait for RUNNING")
    a = ap.parse_args(argv)
    check_target(a.space, a.zero)
    root = ROOT
    if not os.path.exists(os.path.join(root, "space", a.config)):
        raise SystemExit(f"no configuration space/{a.config}")
    sha = a.sha or subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="disco-zero-") as directory:
        scratch = Path(directory)
        staged = scratch / "upload"
        staged.mkdir()
        for name in ("space", "data", "tests", "tools"):
            shutil.copytree(root / name, staged / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("app.py", "pyproject.toml", ZERO_LOCK):
            shutil.copy(root / name, staged)
        shutil.copy(root / readme_for(a.config), staged / "README.md")
        (staged / "requirements.txt").write_text(zero_requirements(root, a.config), encoding="utf-8")
        zero_preflight(staged, scratch)
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        info = api.upload_folder(folder_path=str(staged), repo_id=a.space, repo_type="space", ignore_patterns=IGNORE,
                                 delete_patterns=["README-*zero.md", "requirements-*zero.txt"],
                                 commit_message=f"disco-space {sha[:12]}" + (f", {a.config}" if a.config != DEFAULT_CONFIG else ""))
    set_config(api, a.space, a.config)
    retire_bucket(api, a.space)
    print(info.commit_url)
    stage = wait_for_stage(api, a.space, a.wait_minutes)
    print("stage", stage)
    if stage != SUCCESS_STAGE:
        # BEFORE anything else (a rollback would overwrite the current build the log endpoint streams): capture the logs.
        import huggingface_hub
        token = huggingface_hub.get_token()
        log_dir = Path(a.log_dir) if a.log_dir else Path(f"deploy-logs-{time.strftime('%Y%m%d-%H%M%S')}")
        paths = save_logs(a.space, log_dir, token)
        if a.rollback_to:
            rollback_to(api, a.space, a.rollback_to, a.wait_minutes)
        raise SystemExit(f"deploy_build_failed: {stage}; logs: {', '.join(paths)}")


if __name__ == "__main__":
    main()
