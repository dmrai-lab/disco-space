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
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from space.zero_lock import ZERO_LOCK, read_lock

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


# Requirements appended by the ZeroGPU Gradio builder. The Gradio version
# comes from the staged README's SDK configuration.
ZERO_BUILDER_EXTRAS = ("torch<=2.13.0", "uvicorn>=0.14.0", "websockets>=10.4", "spaces==0.53.0")


def zero_requirements(root, config):
    """Stage exact lock pins for the builder's shared pip command."""
    own = requirements_for(config)
    if os.path.exists(os.path.join(root, own)):
        raise SystemExit(f"{own} replaces pins of the lock: re-lock instead (tools/lock.sh), a pin outside the lock has no hash")
    return "".join(f"{name}=={version}\n" for name, version, _ in read_lock(Path(root) / ZERO_LOCK))


def zero_preflight(staged, scratch):
    """Resolve the staged pins and the builder's extras together in a fresh venv."""
    readme = (staged / "README.md").read_text(encoding="utf-8").split("---", 2)
    sdk = re.search(r"^sdk_version:[ \t]*([0-9][a-zA-Z0-9.+-]*)[ \t]*$", readme[1], re.M) if len(readme) == 3 else None
    if not sdk:
        raise SystemExit("zero_preflight: README.md is missing sdk_version")
    python = sys.executable if sys.version_info[:2] == (3, 10) else shutil.which("python3.10")
    if python is None:
        raise SystemExit("zero_preflight: python3.10 is required for the ZeroGPU build")
    env = scratch / "preflight"
    torch, *extras = ZERO_BUILDER_EXTRAS
    commands = [
        [python, "-m", "venv", str(env)],
        [str(env / "bin" / "python"), "-m", "pip", "install", "--no-cache-dir",
         "-r", str(staged / "requirements.txt"), torch, f"gradio[oauth,mcp]=={sdk[1]}", *extras,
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="the Space to deploy to, owner/name: no default")
    ap.add_argument("--sha", default=None)
    ap.add_argument("--zero", action="store_true", help="the ZeroGPU (Gradio SDK) deployment: README-zero.md, locked pins as requirements.txt, app.py")
    ap.add_argument("--config", default=os.environ.get("DISCO_CONFIG", DEFAULT_CONFIG), help="the configuration in space/ the Space serves (DISCO_CONFIG)")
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
    print("stage", api.get_space_runtime(a.space).stage)


if __name__ == "__main__":
    main()
