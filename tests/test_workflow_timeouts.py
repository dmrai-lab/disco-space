"""Every job in every workflow states ``timeout-minutes``: a job without one holds a runner for six hours when a test or a
network call hangs (the CPU job once ran 2 h 20 min before it was cancelled). The one exception GitHub itself makes: a job
that only calls a reusable workflow (``uses:``) cannot carry the key; the called workflow's jobs must, and are checked here
when they are in this repository. The CPU job also prints every thread's stack on a hang."""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = os.path.join(ROOT, ".github", "workflows")


def load(name):
    with open(os.path.join(WORKFLOWS, name)) as f:
        return yaml.safe_load(f)


def check(workflows):
    """The ``workflow: job`` names of jobs that run steps without a positive integer ``timeout-minutes``."""
    bad = []
    for name, wf in workflows.items():
        for job, spec in wf["jobs"].items():
            if "uses" in spec:                                   # a call of a reusable workflow: no such key is allowed here
                continue
            t = spec.get("timeout-minutes")
            if not (isinstance(t, int) and not isinstance(t, bool) and t > 0):
                bad.append(f"{name}: {job}")
    return bad


def all_workflows():
    return {n: load(n) for n in sorted(os.listdir(WORKFLOWS)) if n.endswith((".yml", ".yaml"))}


def test_every_workflow_job_states_timeout_minutes():
    wfs = all_workflows()
    assert len(wfs) >= 5
    assert check(wfs) == []


def test_the_check_catches_a_job_without_a_limit():
    """The plant: one job's limit dropped must be named."""
    wfs = all_workflows()
    del wfs["tests.yml"]["jobs"]["cpu"]["timeout-minutes"]
    assert check(wfs) == ["tests.yml: cpu"]


def test_the_cpu_jobs_pytest_prints_stacks_on_a_hang_and_the_slowest_tests():
    steps = load("tests.yml")["jobs"]["cpu"]["steps"]
    (run,) = [s for s in steps if "pytest tests" in s.get("run", "")]
    assert "-o faulthandler_timeout=" in run["run"] and "--durations=25" in run["run"]
    assert isinstance(run.get("timeout-minutes"), int)
