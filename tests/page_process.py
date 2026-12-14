"""Run one of tools/page_scenarios.py's scenarios in a fresh process whose first import is the Space's entry.

Every test that forks the page's compute worker goes through here, so that none forks from the shared pytest process: by
the time it runs, earlier tests have imported numpy / torch ahead of the entry's thread settings and run torch ops, and a
torch intra-op pool in the parent is what the forked worker's first torch op hangs on."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "page_scenarios.py")
# The longest scenario (four forked calls under the 120 s per-worker bound) measured 30 s; 400 s is ~13x that and under the CI step's limit.
SCENARIO_TIMEOUT_S = 400


def environment():
    env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    env.update(DISCO_BACKEND="torch", DISCO_RESIDENT="0", JAX_PLATFORMS="cpu")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(k, None)
    return env


def run_scenario(name, preamble=None):
    """The scenario's JSON (its last stdout line). ``preamble`` (source text) runs first in the same process, for the plant
    that shows the isolation matters; the scenario then runs as the tool's ``__main__``."""
    if preamble is None:
        cmd = [sys.executable, "-I", TOOL, name]
    else:
        code = preamble + f"\nimport runpy, sys; sys.argv = [{TOOL!r}, {name!r}]; runpy.run_path({TOOL!r}, run_name='__main__')"
        cmd = [sys.executable, "-I", "-c", code]
    out = subprocess.run(cmd, cwd=ROOT, env=environment(), capture_output=True, text=True, timeout=SCENARIO_TIMEOUT_S)
    assert out.returncode == 0, f"scenario {name} failed:\n{out.stdout[-1500:]}\n{out.stderr[-4000:]}"
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got["scenario"] == name and got["ok"] and got["torch_threads"] == 1 and got["page_torch_ops"] == 0, got
    return got
