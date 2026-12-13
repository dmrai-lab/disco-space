"""The scenarios that fork the page's compute worker, each run in a FRESH process whose first import is the Space's entry.

ZeroGPU forks the GPU worker from the page's process, and the entry (``app.py``) runs first in that process: its thread
variables, ``torch.set_num_threads(1)``, and no torch op before the fork. A pytest process shared with other tests is not
that process (earlier tests import numpy / torch before the entry's settings and run torch ops, so an intra-op pool exists
when the fork happens; the forked worker's first torch op then hangs). So no test forks from the pytest process: each runs
one scenario here, in a subprocess (tests/page_process.py).

    python tools/page_scenarios.py <scenario>      # prints one JSON object on its last line; exit 1 on any failure

Guards, checked before every fork and at the start:
  * nothing of numpy / torch / jax is imported before ``import app`` (the first import is the entry);
  * ``torch.get_num_threads() == 1`` in the page's process;
  * no tensor-creating op of torch ran in the page's process: those ops are replaced, in it, by ones that raise
    ``page_ran_torch_op: torch.<name>`` and count the call. The forked worker puts the real ops back first: the device
    part is where torch runs. Numpy's BLAS is not wrapped; the one-thread environment bounds it."""
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
import traceback
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The tensor-creating ops of torch's namespace: from data, from a shape, from a range, from a random draw, like another tensor.
TENSOR_OPS = ("tensor", "as_tensor", "asarray", "from_numpy", "scalar_tensor", "zeros", "ones", "empty", "full", "eye",
              "empty_strided", "arange", "linspace", "logspace", "rand", "randn", "randint", "randperm", "normal", "bernoulli",
              "multinomial", "complex", "polar", "tril_indices", "triu_indices", "zeros_like", "ones_like", "empty_like",
              "full_like", "rand_like", "randn_like", "randint_like")

SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


class Poison:
    """The page process's torch with its tensor-creating ops raising by name; ``restore`` puts the real ones back (the
    forked worker's first act), ``calls`` lists the ops the page process attempted."""

    def __init__(self):
        import torch
        self.torch = torch
        self.real = {name: getattr(torch, name) for name in TENSOR_OPS if hasattr(torch, name)}
        assert len(self.real) >= 25, sorted(set(TENSOR_OPS) - set(self.real))
        self.calls = []
        for name in self.real:
            setattr(torch, name, self._raiser(name))

    def _raiser(self, name):
        def op(*args, **kw):
            self.calls.append(name)
            raise RuntimeError(f"page_ran_torch_op: torch.{name}")
        return op

    def restore(self):
        for name, fn in self.real.items():
            setattr(self.torch, name, fn)

    def unpoisoned(self, fn):
        """``fn`` (a generator function) for the forked worker: its first act is the real torch."""
        def run(*args):
            self.restore()
            yield from fn(*args)
        return run

    def guarded(self, runner):
        """``runner`` (a forking generator function) that first checks the page's process: one torch thread, no torch op."""
        def run(*args):
            check_page_process(self)
            yield from runner(*args)
        return run


def check_page_process(poison):
    import torch
    assert not poison.calls, f"the page's process ran torch ops before the fork: {poison.calls}"
    assert torch.get_num_threads() == 1, f"the page's process has {torch.get_num_threads()} torch threads before the fork"


def _digest(A, last):
    rs = dict(zip(A.OUTPUTS, last))["result"]["A"]
    h = hashlib.sha256()
    import numpy as np
    for a in (rs["dwi"], rs["peak_amp"], rs["matrix"]):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return f"{h.hexdigest()} {int(rs['n_streamlines'])}"


def _strands_from_the_hub_stub(tmp):
    """The ground-truth tab's strand file served from a tiny local .tck (no network), as tests/test_ground_truth_view.py does."""
    import numpy as np
    import huggingface_hub
    from space import lean
    from space.sources import disco as D
    pts = np.array([[1, 1, 1], [2, 1, 1], [3, 1, 1], [5, 5, 5], [5, 6, 5], [9, 9, 9], [9, 9, 10]], dtype=float) * D.VOXEL_M
    path = os.path.join(tmp, "strands.tck")
    lean.strands().write_tck(path, pts, np.array([0, 3, 5, 7]), coordinate_unit_m=D.VOXEL_M)
    return mock.patch.object(huggingface_hub, "hf_hub_download", lambda repo, filename, **kw: path), D


@contextlib.contextmanager
def _page(S, A):
    """The page module with a fresh state on the fixture layout (the served config reduced in memory to the fixture's class)."""
    with S.served_on_fixture(S.LAYOUT, S.fixture_hashes()) as (_, _P), \
            mock.patch.object(A, "_state", {"source": None, "error": None}), mock.patch.object(A, "_CROSSINGS", {}):
        st = A._load()
        assert not st["error"], st["error"]
        yield st


@scenario
def four_identical_calls(ctx):
    """The same request four times in one process, each call's compute in a worker forked from the page's process, all
    answering identically."""
    A, S, T, poison = ctx["A"], ctx["S"], ctx["T"], ctx["poison"]
    with _page(S, A) as st:
        args = T._request(A, st["cfg"], st["source"], key=0)
        runner = poison.guarded(T.forked_gpu(poison.unpoisoned(A.compute)))
        answers = []
        for _ in range(T.CALLS):
            last = None
            for item in A.run_pipeline(runner, *args):
                last = item
            answers.append(_digest(A, last))
        assert len(answers) == T.CALLS and len(set(answers)) == 1, answers
    return {"answers": answers}


@scenario
def refuses_a_live_thread(ctx):
    """A page-owned fork is refused, naming the thread, while another Python thread of the page is alive."""
    import pytest
    A, S, T, poison = ctx["A"], ctx["S"], ctx["T"], ctx["poison"]
    from space.forking import require_single_thread_for_fork
    from huggingface_hub.utils import are_progress_bars_disabled
    from tqdm import tqdm
    assert are_progress_bars_disabled()
    with tqdm(total=1, disable=True):
        require_single_thread_for_fork()
    with _page(S, A) as st:
        args = T._request(A, st["cfg"], st["source"], key=0)
        stop = threading.Event()
        thread = threading.Thread(target=stop.wait, name="planted-page-thread")
        thread.start()
        try:
            with pytest.raises(RuntimeError, match="cannot fork the compute worker.*planted-page-thread"):
                list(A.run_pipeline(poison.guarded(T.forked_gpu(poison.unpoisoned(A.compute))), *args))
        finally:
            stop.set()
            thread.join()
    return {}


def _hangs():
    import time
    time.sleep(60)
    yield None


@scenario
def hung_worker_is_killed(ctx):
    """The bound: a worker that never answers fails the call after the timeout (here 2 s), it does not block."""
    import pytest
    T = ctx["T"]
    with mock.patch.object(T, "WORKER_TIMEOUT_S", 2):
        with pytest.raises(AssertionError, match="sent nothing for 2 s and was killed"):
            list(T.forked_gpu(_hangs)())
    return {}


@scenario
def whole_non_gpu_path_runs_no_torch_op(ctx):
    """The page's whole non-GPU path -- the source loaded, the page built, ``prepare_runs``, the figures and files the page
    draws and writes after a call, the redraws of a finished run, the ground-truth tab -- through the four-call sequence
    (four identical requests in one process, each through a forked worker), with torch's tensor-creating ops raising in the
    page's process (the guard checks none was attempted before each fork)."""
    import numpy as np
    A, S, T, poison = ctx["A"], ctx["S"], ctx["T"], ctx["poison"]
    with tempfile.TemporaryDirectory() as tmp:
        stub, D = _strands_from_the_hub_stub(tmp)
        D._fetch_strands.cache_clear()
        try:
            with stub, _page(S, A) as st:                                          # the layout loaded
                A.build(runner=lambda fn: poison.unpoisoned(fn))                    # the page built
                args = T._request(A, st["cfg"], st["source"], key=0)
                A.prepare_runs(*args)                                              # the cache lookup that precedes every call
                runner = poison.guarded(T.forked_gpu(poison.unpoisoned(A.compute)))
                answers, last = [], None
                for _ in range(T.CALLS):                                           # the four-call sequence: run_pipeline draws and writes in the page
                    last = None
                    for item in A.run_pipeline(runner, *args):
                        last = item
                    answers.append(_digest(A, last))
                assert len(set(answers)) == 1, answers
                rs = dict(zip(A.OUTPUTS, last))["result"]
                A.redraw_slice(rs, 0, 0, False, "A")                               # the redraws of a finished run
                views = A.ground_truth_views()                                     # the ground-truth tab
                assert views is not None and any(v is not None for v in views)
                assert A._crossings().shape == st["source"].mask.shape
                check_page_process(poison)                                         # and none ran after the last call either
        finally:
            D._fetch_strands.cache_clear()
    return {"answers": answers}


def main(name):
    # The first import is the Space's entry: nothing of numpy / torch / jax may be in the process before it.
    pre = sorted(m for m in ("numpy", "torch", "jax", "spaces", "gradio") if m in sys.modules)
    assert not pre, f"the process imported {pre} before the Space's entry: not the Space's page process"
    sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tests")]
    os.environ.setdefault("DISCO_BACKEND", "torch")
    import app as Z                                      # noqa: E402  the Space's entry, as the Space imports it
    import torch                                         # noqa: E402
    assert torch.get_num_threads() == 1, f"importing the entry left {torch.get_num_threads()} torch threads"
    import smoke_pinned as S                             # noqa: E402
    import test_repeat_request as T                      # noqa: E402  (the forked worker, as the ZeroGPU wrapper forks it)
    ctx = {"A": Z.A, "S": S, "T": T, "poison": Poison()}
    out = SCENARIOS[name](ctx)
    out.update(scenario=name, ok=True, torch_threads=torch.get_num_threads(), page_torch_ops=len(ctx["poison"].calls))
    ctx["poison"].restore()
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SCENARIOS:
        sys.exit(f"usage: page_scenarios.py {'|'.join(SCENARIOS)}")
    try:
        main(sys.argv[1])
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
