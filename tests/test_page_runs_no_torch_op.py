"""The page's process runs no torch op: ZeroGPU forks the GPU worker from it for every call, and a torch intra-op pool (or
any torch state) born in the parent is what the forked worker's first torch op hung on. The guarantee the hosted path
keeps is not "no threads" (Gradio and ``spaces`` own theirs) but "no intra-op pool and no torch op in the parent".

This runs the page's whole non-GPU path -- the source loaded, the page built, ``prepare_runs``, the figures and files the
page draws and writes after a call, the redraws of a finished run, the ground-truth tab -- through the four-call
sequence (four identical requests in one process, each through a forked worker) with every tensor-creating op of ``torch``
replaced, in the page's process, by one that raises ``page_ran_torch_op: torch.<name>``. The forked worker puts the real
ops back first: the device part is where torch runs. Numpy's BLAS is not wrapped; the environment's one-thread setting
(tests/test_entry_threads.py) is what bounds it."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import smoke_pinned as S  # noqa: E402
from test_repeat_request import CALLS, _request, configure_page, forked_gpu  # noqa: E402,F401  (configure_page: the autouse fixture that disables progress bars and analytics before the page stack loads)

# The tensor-creating ops of torch's namespace: from data, from a shape, from a range, from a random draw, like another tensor.
TENSOR_OPS = ("tensor", "as_tensor", "asarray", "from_numpy", "scalar_tensor", "zeros", "ones", "empty", "full", "eye",
              "empty_strided", "arange", "linspace", "logspace", "rand", "randn", "randint", "randperm", "normal", "bernoulli",
              "multinomial", "complex", "polar", "tril_indices", "triu_indices", "zeros_like", "ones_like", "empty_like",
              "full_like", "rand_like", "randn_like", "randint_like")


def _raiser(name):
    def op(*args, **kw):
        raise RuntimeError(f"page_ran_torch_op: torch.{name}")
    return op


@pytest.fixture
def poisoned_torch():
    """Yields ``restore``, which puts the real ops back (what the forked worker calls first); the fixture restores them after."""
    import torch
    real = {name: getattr(torch, name) for name in TENSOR_OPS if hasattr(torch, name)}
    assert len(real) >= 25, sorted(set(TENSOR_OPS) - set(real))
    for name in real:
        setattr(torch, name, _raiser(name))

    def restore():
        for name, fn in real.items():
            setattr(torch, name, fn)
    try:
        yield restore
    finally:
        restore()


def _unpoisoned(restore, fn):
    """``fn`` (a generator function) for the forked worker: its first act is the real torch."""
    def run(*args):
        restore()
        yield from fn(*args)
    return run


def _strands_from_the_hub_stub(monkeypatch, tmp_path):
    """The ground-truth tab's strand file served from a tiny local .tck (no network), as tests/test_ground_truth_view.py does."""
    import huggingface_hub
    from space import lean
    from space.sources import disco as D
    pts = np.array([[1, 1, 1], [2, 1, 1], [3, 1, 1], [5, 5, 5], [5, 6, 5], [9, 9, 9], [9, 9, 10]], dtype=float) * D.VOXEL_M
    path = tmp_path / "strands.tck"
    lean.strands().write_tck(str(path), pts, np.array([0, 3, 5, 7]), coordinate_unit_m=D.VOXEL_M)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, filename, **kw: str(path))
    D._fetch_strands.cache_clear()
    return D


def test_the_poison_raises_by_name_in_the_page_process(poisoned_torch):
    import torch
    with pytest.raises(RuntimeError, match="page_ran_torch_op: torch.zeros"):
        torch.zeros(1)
    poisoned_torch()
    assert float(torch.zeros(1)[0]) == 0.0


def test_the_pages_whole_non_gpu_path_and_four_calls_run_no_torch_op(monkeypatch, tmp_path, poisoned_torch):
    monkeypatch.setenv("DISCO_BACKEND", "torch"); monkeypatch.setenv("DISCO_RESIDENT", "0")
    D = _strands_from_the_hub_stub(monkeypatch, tmp_path)
    try:
        with S.served_on_fixture(S.LAYOUT, S.fixture_hashes()) as (A, _):
            monkeypatch.setattr(A, "_state", {"source": None, "error": None})
            monkeypatch.setattr(A, "_CROSSINGS", {})
            st = A._load()                                                     # the layout loaded
            assert not st["error"], st["error"]
            A.build(runner=lambda fn: _unpoisoned(poisoned_torch, fn))          # the page built
            args = _request(A, st["cfg"], st["source"], key=0)
            A.prepare_runs(*args)                                              # the cache lookup that precedes every call
            runner = forked_gpu(_unpoisoned(poisoned_torch, A.compute))
            answers = []
            for _ in range(CALLS):                                             # the four-call sequence: run_pipeline draws and writes in the page
                last = None
                for item in A.run_pipeline(runner, *args):
                    last = item
                answers.append(_digest_of(A, last))
            assert len(set(answers)) == 1, answers
            rs = dict(zip(A.OUTPUTS, last))["result"]
            A.redraw_slice(rs, 0, 0, False, "A")                               # the redraws of a finished run
            views = A.ground_truth_views()                                     # the ground-truth tab
            assert views is not None and any(v is not None for v in views)
            assert A._crossings().shape == st["source"].mask.shape
    finally:
        D._fetch_strands.cache_clear()


def _digest_of(A, last):
    import hashlib
    rs = dict(zip(A.OUTPUTS, last))["result"]["A"]
    h = hashlib.sha256()
    for a in (rs["dwi"], rs["peak_amp"], rs["matrix"]):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest(), int(rs["n_streamlines"])
