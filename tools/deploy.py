"""Deploy this checkout to a Space: the files it needs (workflows left out), one commit on the Space repo naming the
source commit.

    HF_TOKEN=... python tools/deploy.py --space <owner/name> [--sha <git sha>] [--zero] [--config brain.toml]

``--space`` is required: there is no default target (a default would one day push the Docker build into the ZeroGPU
Space or the reverse). The demo, ``rfick/disco-replay``, is a ZeroGPU Space (``--zero``, the Gradio SDK; Hugging Face
installs the staged ``requirements.txt``, which is the hash-locked ``requirements-zero.lock``: :func:`zero_requirements`).
The one Docker Space left is the staging Space the acceptance test runs on (:data:`ACCEPTANCE_SPACES`, deployed without
``--zero`` by acceptance.yml, never a release target). The kinds are told apart by name: a ``--zero`` deploy refuses the
staging Space and a Docker deploy refuses a ZeroGPU one.

``--config`` names the configuration the Space serves (a file in ``space/``; ``config.toml``, the DiSCo Space, by
default): the deploy sets the Space variable ``DISCO_CONFIG`` to it (and removes it for the default), and a ZeroGPU
deployment takes ``README-zero.md`` for the default and ``README-<stem>-zero.md`` for another (``brain.toml`` ->
``README-brain-zero.md``). ``rfick/brain-zero`` is this repository deployed with ``--zero --config brain.toml``.

The Spaces read their data from the Hub at the config's revision when their container starts (disco-space#4: the
bucket is retired), so the deploy also removes a ``DISCO_MOMENTS`` variable and any mounted volume it finds.
"""
import argparse
import os
import re
import shutil
import subprocess
import tempfile

# The deploy targets, by kind. The demo and the brain Space are ZeroGPU Spaces (deployed with --zero); the staging Space the
# acceptance test runs on (an L4 Job needs the Docker image) is a Docker Space (deployed without it) and no release target.
ZERO_SPACES = ("rfick/disco-replay", "rfick/brain-zero")
ACCEPTANCE_SPACES = ("rfick/disco-staging",)


def check_target(space, zero):
    """Refuses a deploy whose kind does not fit the Space: ``--zero`` onto a Docker Space, or the Docker build onto a ZeroGPU one."""
    if zero and space in ACCEPTANCE_SPACES:
        raise SystemExit(f"{space} is a Docker Space: --zero (the ZeroGPU deployment) must not target it")
    if not zero and space in ZERO_SPACES:
        raise SystemExit(f"{space} is a ZeroGPU Space: it is deployed with --zero, the Docker build must not target it")


IGNORE = [".git/*", "__pycache__/*", "*.pyc", ".github/*", ".pytest_cache/*", ".gitignore", "gate.json"]   # tests and tools go too: the gate job runs on the Space's own files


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


ZERO_LOCK = "requirements-zero.lock"


def zero_requirements(root, config):
    """The ZeroGPU Space's ``requirements.txt``: ``requirements-zero.lock`` as it stands, every distribution at its locked
    version with its sha256 (tools/lock.sh). Hugging Face runs ``pip install -r requirements.txt`` on it, and pip enters
    hash-checking mode by itself when a requirement carries a ``--hash``, so the live Space installs the stack the smoke
    ran on, and refuses a file whose hash differs. The limit: the lock is a complete resolution for Python 3.10 on linux
    x86_64 (the ZeroGPU image), so the Space needs no resolution of its own; what the platform installs before this file
    (the SDK's ``gradio`` at the README's ``sdk_version``, which the lock pins to the same version) is outside it.
    A configuration with pins of its own (``requirements-<stem>-zero.txt``) is refused: a replaced pin has no hashes."""
    own = requirements_for(config)
    if os.path.exists(os.path.join(root, own)):
        raise SystemExit(f"{own} replaces pins of the lock: re-lock instead (tools/lock.sh), a pin outside the lock has no hash")
    with open(os.path.join(root, ZERO_LOCK)) as f:
        return f.read()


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="the Space to deploy to, owner/name: no default")
    ap.add_argument("--sha", default=None)
    ap.add_argument("--zero", action="store_true", help="the ZeroGPU (Gradio SDK) deployment: README-zero.md, requirements-zero.lock as requirements.txt, app.py")
    ap.add_argument("--config", default=os.environ.get("DISCO_CONFIG", DEFAULT_CONFIG), help="the configuration in space/ the Space serves (DISCO_CONFIG)")
    a = ap.parse_args(argv)
    check_target(a.space, a.zero)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(root, "space", a.config)):
        raise SystemExit(f"no configuration space/{a.config}")
    sha = a.sha or subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    folder = root; staged = None
    if a.zero:
        staged = tempfile.mkdtemp(prefix="disco-zero-")
        for name in ("space", "data", "tests", "tools"):
            shutil.copytree(os.path.join(root, name), os.path.join(staged, name), ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("app.py", "pyproject.toml"):
            shutil.copy(os.path.join(root, name), staged)
        shutil.copy(os.path.join(root, readme_for(a.config)), os.path.join(staged, "README.md"))
        with open(os.path.join(staged, "requirements.txt"), "w") as f:
            f.write(zero_requirements(root, a.config))
        folder = staged
    info = api.upload_folder(folder_path=folder, repo_id=a.space, repo_type="space", ignore_patterns=IGNORE,
                             delete_patterns=["Dockerfile", "Dockerfile.base", "Dockerfile.space", "entrypoint.sh", "README-*zero.md", "requirements-*zero.txt", "requirements-*zero.lock"] if a.zero
                             else ["Dockerfile.base", "Dockerfile.space"],
                             commit_message=f"disco-space {sha[:12]}" + (f", {a.config}" if a.config != DEFAULT_CONFIG else ""))
    if staged:
        shutil.rmtree(staged)
    set_config(api, a.space, a.config)
    retire_bucket(api, a.space)
    print(info.commit_url)
    print("stage", api.get_space_runtime(a.space).stage)


if __name__ == "__main__":
    main()
