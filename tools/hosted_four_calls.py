"""Four identical calls in one session through the Space's request path, all answering identically: the hosted acceptance's
check of the failure the Space showed (the repeated query hung in the forked worker's first torch op).

The page's process is the Space's: the ZeroGPU entry ``app.py`` imported first (its environment, its one math thread, spaces
before torch), the source loaded once, and every call through ``space.app.run_pipeline``, the compute of each in a worker forked
from the page's process, as ZeroGPU forks it (the fork emulated by tests/test_repeat_request.py's ``forked_gpu``, the
Space's wrapper being a pass-through off the pool). The page's process makes no CUDA call; the worker uses the card. The
query is the acceptance query (DiSCo's own protocol, noiseless, the config's tracking). Prints one JSON object; exit status 1
if the four answers differ, the first one is outside the reference's band, or a matrix is all zero (acceptance_matrix_all_zero).

    DISCO_BACKEND=torch python tools/hosted_four_calls.py
"""
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tests")]

import app as Z                                          # noqa: E402  the Space's entry, as the Space imports it
import numpy as np                                       # noqa: E402
import torch                                             # noqa: E402

import acceptance_checks as checks                    # noqa: E402
import smoke_pinned as smoke                             # noqa: E402
import test_repeat_request as T                          # noqa: E402
from space import pipeline as P                          # noqa: E402
from space.sources import disco as D                     # noqa: E402

CALLS = 4
CALL_TIMEOUT_S = 900                                     # a forked worker silent this long is hung: killed, its stacks printed, the check fails


def main():
    assert torch.get_num_threads() == 1, f"the page's process has {torch.get_num_threads()} torch threads"
    assert not torch.cuda.is_initialized(), "the page's process initialised CUDA before the fork"
    T.WORKER_TIMEOUT_S = CALL_TIMEOUT_S
    A, cfg = Z.A, P.config()
    st = A._load()
    assert not st["error"], st["error"]
    args = list(smoke.query_args(A, st["cfg"], st["source"]))
    args[0], args[2] = D.DISCO_364, False                # the acceptance query: preset, SNR off, the config's tracking
    args[4], args[5], args[6] = cfg["tracking"]["density"], cfg["tracking"]["max_angle"], cfg["tracking"]["step_mm"]
    runner = T.forked_gpu(A.compute)
    answers, seconds, first_score, connections = [], [], None, []
    for _ in range(CALLS):
        t0 = time.perf_counter(); last = None
        for item in A.run_pipeline(runner, *args):
            last = item
        seconds.append(round(time.perf_counter() - t0, 1))
        rs = dict(zip(A.OUTPUTS, last))["result"]["A"]
        first_score = first_score or rs["score"]
        connections.append(checks.require_matrix_not_all_zero(rs["matrix"], rs["n_streamlines"]))   # the real layout's connectome is not trivial
        h = hashlib.sha256()
        for a in (rs["dwi"], rs["peak_amp"], rs["matrix"]):
            h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
        answers.append(f"{h.hexdigest()} {int(rs['n_streamlines'])}")
    band = (first_score["pearson_count"] >= cfg["gate"]["pearson_count_min"]
            and first_score["missed_pairs"] <= cfg["gate"]["missed_pairs_max"])
    out = dict(calls=CALLS, identical=len(set(answers)) == 1, in_band=bool(band), seconds=seconds, connections=connections, answers=answers, score=first_score)
    print(json.dumps(out, default=float), flush=True)
    sys.exit(0 if out["identical"] and band else 1)


if __name__ == "__main__":
    main()
