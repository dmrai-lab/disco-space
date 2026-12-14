"""The page's process runs no torch op: ZeroGPU forks the GPU worker from it for every call, and a torch intra-op pool (or
any torch state) born in the parent is what the forked worker's first torch op hung on. The guarantee the hosted path
keeps is not "no threads" (Gradio and ``spaces`` own theirs) but "no intra-op pool and no torch op in the parent".

The page's whole non-GPU path -- the source loaded, the page built, ``prepare_runs``, the figures and files the page draws
and writes after a call, the redraws of a finished run, the ground-truth tab -- runs through the four-call sequence (four
identical requests in one process, each through a forked worker) with every tensor-creating op of ``torch`` replaced, in
the page's process, by one that raises ``page_ran_torch_op: torch.<name>``. It runs in a FRESH process whose first import
is the Space's entry, as the Space's page process is (tools/page_scenarios.py, tests/page_process.py): never forked from
the shared pytest process, whose earlier tests have imported torch and run torch ops. The forked worker puts the real ops
back first: the device part is where torch runs. Numpy's BLAS is not wrapped; the environment's one-thread setting
(tests/test_entry_threads.py) is what bounds it."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tests")]
import page_process  # noqa: E402
import page_scenarios as PS  # noqa: E402


@pytest.fixture
def poisoned_torch():
    """The poison in this (shared) process, for the unit test of the poison only: nothing forks from here."""
    poison = PS.Poison()
    try:
        yield poison
    finally:
        poison.restore()


def test_the_poison_raises_by_name_and_counts_in_the_page_process(poisoned_torch):
    import torch
    with pytest.raises(RuntimeError, match="page_ran_torch_op: torch.zeros"):
        torch.zeros(1)
    assert poisoned_torch.calls == ["zeros"]
    with pytest.raises(AssertionError, match="ran torch ops before the fork: \\['zeros'\\]"):
        PS.check_page_process(poisoned_torch)
    poisoned_torch.restore()
    assert float(torch.zeros(1)[0]) == 0.0


def test_the_pages_whole_non_gpu_path_and_four_calls_run_no_torch_op():
    got = page_process.run_scenario("whole_non_gpu_path_runs_no_torch_op")
    assert len(got["answers"]) == 4 and len(set(got["answers"])) == 1, got


def test_the_scenario_refuses_in_a_process_that_already_used_torch():
    """The plant for the isolation: the same scenario in a process that imported numpy and torch and ran a torch op before
    the Space's entry (what a shared pytest process is) is refused by name, not run into the forked worker's hang."""
    with pytest.raises(AssertionError, match="imported .* before the Space's entry"):
        page_process.run_scenario("whole_non_gpu_path_runs_no_torch_op", preamble="import numpy, torch\ntorch.zeros(1)")
