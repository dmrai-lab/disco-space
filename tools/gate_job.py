"""The acceptance gate as a Hugging Face Job on an L4, on the stack the release ships: the job takes the commit's
files from the repository archive and installs the exact pins :mod:`tools.deploy` stages as ``requirements.txt``.
The ZeroGPU entry checks the installed versions and the pip report's wheel hashes against the lock before the job
runs ``tests/test_acceptance.py`` on the torch backend (``DISCO_BACKEND=torch``), including the acceptance query through
``space.app.run_pipeline`` (the ZeroGPU
path's own entry, without the ZeroGPU wrapper). No Space is deployed and no image is built: the job runs the public
``python`` image. The job prints ``gate.json``; this script starts it, waits, prints its log
and exits with the job's outcome. The layout is read from the Hub with the caller's token, passed as the job secret
``HF_TOKEN``.

    python tools/gate_job.py --repo <owner/name> --sha <commit> [--flavor l4x1] [--timeout 45m]

``--repo`` and ``--sha`` are required: no default repository or commit (a default would one day gate the wrong code).
"""
import argparse
import os
import re
import sys
import time

IMAGE = "python:3.10-slim"            # the Python of the ZeroGPU image, which the lock is resolved for (tools/lock.sh)
PIP = "pip==26.3.1"
TOOLING = "pytest==9.2.0 pluggy==1.7.0 iniconfig==2.3.1"   # test tooling, pinned, installed without dependencies (the lock holds the rest)

SCRIPT = r'''
set -e
python -m pip install -q --retries 10 __PIP__
python - <<'PY'
import io, os, tarfile, urllib.request
url = "https://github.com/__REPO__/archive/__SHA__.tar.gz"
with urllib.request.urlopen(url, timeout=120) as r:
    tarfile.open(fileobj=io.BytesIO(r.read())).extractall("/work")
os.rename("/work/" + os.listdir("/work")[0], "/app")
PY
cd /app
python - <<'PY'
from pathlib import Path

from tools.deploy import DEFAULT_CONFIG, ROOT, zero_requirements

Path("requirements.txt").write_text(zero_requirements(ROOT, DEFAULT_CONFIG), encoding="utf-8")
PY
export DISCO_ZERO_INSTALL_REPORT="$PWD/zero-install.json"
# Reinstall any already-satisfied pins so pip reports every wheel in the staged requirements.
pip install -q --retries 10 --no-deps --force-reinstall --report "$DISCO_ZERO_INSTALL_REPORT" -r requirements.txt
pip install -q --retries 10 --no-deps __TOOLING__
python -c "import app"
python -c "import torch; assert torch.cuda.is_available(), 'no GPU in the job'; print('devices', torch.cuda.get_device_name(0))"
DISCO_GATE=1 DISCO_BACKEND=torch HF_HOME=/tmp/hf DMIPY_REPLAY_CACHE=/tmp/replay \
  GATE_OUT=/tmp/gate.json PYTHONPATH=/app pytest tests/test_acceptance.py -s -q -p no:cacheprovider
echo "=== gate.json"; cat /tmp/gate.json; echo; echo "=== GATE PASSED"
'''.replace("__PIP__", PIP).replace("__TOOLING__", TOOLING)


def script(repo, sha):
    """The job's shell script for ``repo`` at ``sha`` (a full commit hash: the archive of a moving name would test other code)."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        sys.exit("--sha must be a full 40-hex commit hash")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        sys.exit("--repo must be owner/name")
    return SCRIPT.replace("__REPO__", repo).replace("__SHA__", sha)


def minutes_timeout(value):
    if not re.fullmatch(r"[0-9]+m", value):
        raise argparse.ArgumentTypeError("expected a timeout in minutes such as 45m")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="the GitHub repository whose commit is tested, owner/name: no default")
    ap.add_argument("--sha", required=True, help="the full commit hash to test: no default")
    ap.add_argument("--flavor", default="l4x1")
    ap.add_argument("--timeout", default="45m", type=minutes_timeout)
    a = ap.parse_args(argv)
    body = script(a.repo, a.sha)
    from huggingface_hub import HfApi, get_token
    token = os.environ.get("HF_TOKEN") or get_token()
    api = HfApi(token=token)
    job = api.run_job(image=IMAGE, command=["bash", "-c", body], secrets={"HF_TOKEN": token}, flavor=a.flavor,
                      timeout=a.timeout, name=f"disco-space-gate-{a.sha[:8]}")
    print(f"job {job.id} on {a.flavor}: {a.repo} at {a.sha}, installing the staged pins", flush=True)
    t0 = time.time()
    done = api.wait_for_job(job.id, poll_interval=15)
    stage = done.status.stage
    print(f"job {job.id} {stage} after {time.time() - t0:.0f} s", flush=True)
    log = "\n".join(api.fetch_job_logs(job_id=job.id))
    print(log[-20000:])
    ok = stage == "COMPLETED" and "=== GATE PASSED" in log
    print("GATE", "PASSED" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
