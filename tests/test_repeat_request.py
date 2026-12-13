"""One identical request repeated in one process gives one answer each time, as the ZeroGPU Space serves it: the page's
process stays up and every call's device part runs in a worker forked from it, its arguments and stage updates pickled
across a pipe, deterministic algorithms on inside it (app.py's ``gpu_runner``, emulated here on the CPU).

The request is the demo's probe (a custom protocol of one shell, 6 directions at b 1000 and one b = 0, SNR on, the
smallest seed density, the tracker's key 0, bare diffusion) on the committed fixture layout, the Space's pinned stack."""
import hashlib
import multiprocessing
import os
import pickle
import sys
import traceback
import faulthandler
import signal
import threading
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
import smoke_pinned as S  # noqa: E402
from space.forking import configure_fork_parent, require_single_thread_for_fork  # noqa: E402

CALLS = 4
# One forked call measured 3.5 s (13.8 s for four); 120 s is ~35x that. A worker silent for longer is hung (a fork out of a
# multithreaded process can deadlock): it dumps its own stack, is killed, and the test fails naming it, not waits for ever.
WORKER_TIMEOUT_S = 120


@pytest.fixture(scope="module", autouse=True)
def configure_page():
    configure_fork_parent()


def _worker(conn, fn, args):
    import torch
    # The worker's stacks on SIGUSR1, which the parent sends before it kills a silent worker. Not dump_traceback_later: the
    # fork inherits pytest's armed faulthandler_timeout watchdog, and cancelling it from the child deadlocks.
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    try:
        torch.use_deterministic_algorithms(True)
        for item in fn(*args):
            conn.send_bytes(pickle.dumps(("item", item)))
        conn.send_bytes(pickle.dumps(("done", None)))
    except BaseException as e:
        conn.send_bytes(pickle.dumps(("error", f"{type(e).__name__}\n{traceback.format_exc()}")))
    conn.close()


def forked_gpu(fn):
    """``fn`` (a generator function) run in a forked worker per call, as the ZeroGPU wrapper does."""
    def run(*args):
        ctx = multiprocessing.get_context("fork"); recv, send = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_worker, args=(send, fn, pickle.loads(pickle.dumps(args))))
        with send:
            require_single_thread_for_fork()
            proc.start()
        while True:
            if not recv.poll(WORKER_TIMEOUT_S):
                os.kill(proc.pid, signal.SIGUSR1); time.sleep(1)           # the worker's stacks, then the kill
                proc.kill(); proc.join()
                raise AssertionError(f"the forked worker sent nothing for {WORKER_TIMEOUT_S} s and was killed (stacks above)")
            kind, value = pickle.loads(recv.recv_bytes())
            if kind == "item":
                yield value
            elif kind == "done":
                break
            else:
                proc.join(); raise AssertionError(f"worker error: {value}")
        proc.join(WORKER_TIMEOUT_S)
        assert proc.exitcode is not None, "the forked worker did not exit after its last item"
    return run


def _request(A, cfg, src, key):
    S_ = type(src); panel = S_.panel(cfg)
    vals = {c.name: c.value for row in panel.rows for c in row}
    vals["on"] = False                                       # the fixture stores bare diffusion only
    physics = [vals[f] for f in panel.fields]
    tc = S_.tracking_controls(cfg)
    off = [False, S.CLASS, 1000, 30, 12.0, 24.0, 53.5]
    shells = [True, S.CLASS, 1000, 6, 10.2, 16.7, 53.5] + off * (A.MAX_SHELLS - 1)
    return (A.CUSTOM, 1, True, cfg["noise"]["snr"], tc["density"][0], tc["max_angle"][2], tc["step"][2], key, None,
            A.NO_KNOB, A.IDEAL, 1, False, *physics, *shells)


def _digest(A, args):
    """The call's answer: a hash over the signal, the peaks' amplitudes, the connectome and the streamline count."""
    last = None
    for item in A.run_pipeline(forked_gpu(A.compute), *args):
        last = item
    rs = dict(zip(A.OUTPUTS, last))["result"]["A"]
    h = hashlib.sha256()
    for a in (rs["dwi"], rs["peak_amp"], rs["matrix"]):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest(), int(rs["n_streamlines"])


def test_four_identical_calls_in_one_process_give_four_identical_answers(monkeypatch):
    monkeypatch.setenv("DISCO_BACKEND", "torch"); monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("DISCO_RESIDENT", "0"); monkeypatch.setenv("DISCO_LAYOUT", S.LAYOUT)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    sha = S.fixture_hashes()
    monkeypatch.syspath_prepend(ROOT)
    from space import app as A
    from space import pipeline as P
    served = P.config

    def one_class(path=None):
        cfg = served(path)
        cfg["shapes"] = {S.CLASS: cfg["shapes"][S.CLASS]}
        cfg["presets"] = {n: v for n, v in cfg.get("presets", {}).items() if v["shape"] == S.CLASS}
        cfg["disco"]["shells"] = [s for s in cfg["disco"]["shells"] if s["shape"] == S.CLASS]
        cfg["data"]["manifest_sha256"] = sha
        return cfg
    monkeypatch.setattr(P, "config", one_class)
    st = A._load()
    assert not st["error"], st["error"]
    args = _request(A, st["cfg"], st["source"], key=0)
    answers = [_digest(A, args) for _ in range(CALLS)]
    assert len(answers) == CALLS and len(set(answers)) == 1, answers


def test_page_refuses_to_fork_with_a_live_thread(monkeypatch):
    from huggingface_hub.utils import are_progress_bars_disabled
    from tqdm import tqdm

    assert are_progress_bars_disabled()
    with tqdm(total=1, disable=True):
        require_single_thread_for_fork()

    monkeypatch.setenv("DISCO_BACKEND", "torch")
    monkeypatch.setenv("DISCO_RESIDENT", "0")
    monkeypatch.setenv("DISCO_LAYOUT", S.LAYOUT)
    with S.served_on_fixture(S.LAYOUT, S.fixture_hashes()) as (A, _):
        monkeypatch.setattr(A, "_state", {"source": None, "error": None})
        st = A._load()
        assert not st["error"], st["error"]
        args = _request(A, st["cfg"], st["source"], key=0)
        stop = threading.Event()
        thread = threading.Thread(target=stop.wait, name="planted-page-thread")
        thread.start()
        try:
            with pytest.raises(RuntimeError, match="cannot fork the compute worker.*planted-page-thread"):
                list(A.run_pipeline(forked_gpu(A.compute), *args))
        finally:
            stop.set()
            thread.join()


def _hangs():
    time.sleep(60)
    yield None


def test_a_hung_forked_worker_is_killed_and_named_not_waited_for(monkeypatch):
    """The plant for the bound: a worker that never answers fails the call after the timeout (here 2 s), it does not block."""
    monkeypatch.setattr(sys.modules[__name__], "WORKER_TIMEOUT_S", 2)
    with pytest.raises(AssertionError, match="sent nothing for 2 s and was killed"):
        list(forked_gpu(_hangs)())
