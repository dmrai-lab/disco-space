"""The page's process never imports JAX, through a whole request: the check the ZeroGPU Space needs.

ZeroGPU forks the GPU worker from the page's process for every call. JAX registers a fork warning when it is imported
("os.fork() ... JAX is multithreaded ... deadlock"), and the Space's repeated queries failed in the worker's GPU handoff
(``spaces/zero/client.py``, ``allow``); the page's process therefore must not hold JAX. Only the worker, which the
``spaces.GPU`` wrapper forks per call, may import it.

This runs the page's side of the Space on the committed fixture layout (tests/fixtures/disco_layout/) with ``jax`` blocked
in the page's process (``sys.modules["jax"] = None``: any import of it raises, naming the importer), the compute in a
forked worker per call where the block is lifted (the worker is the one place JAX may load), as the Space does:

  1. the page module imported (with ``--zero``: the ZeroGPU entry ``app.py`` itself, which imports ``spaces`` and torch),
     the layout loaded, the page built (the physics panel's catalogue numbers, every control);
  2. one query through the run button (``space.app.run_pipeline``): the protocol's directions, the files written
     (a .tck of the full tractogram and of its sample), the figures drawn;
  3. an uploaded Camino scheme read; the ground truth's strand file read by the ground-truth tab's reader;
  4. afterwards ``jax`` and ``jaxlib`` are still not imported in the page's process.

    JAX_PLATFORMS=cpu DISCO_BACKEND=torch python tools/check_page_no_jax.py [--zero]
"""
import argparse
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)


def page_process_run(zero=False):
    """Run the page's side with JAX blocked; returns a list of what was exercised. Raises on any JAX import."""
    from space.forking import configure_fork_parent, require_single_thread_for_fork

    if not zero:
        configure_fork_parent()
    os.environ.setdefault("DISCO_BACKEND", "torch")
    os.environ.setdefault("DISCO_RESIDENT", "0")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import faulthandler
    import multiprocessing
    import pickle
    import signal
    import time
    import traceback
    import smoke_pinned as S
    sha = S.fixture_hashes()
    sys.modules["jax"] = None                                # the page's process: any import of jax raises ImportError
    done = []

    worker_timeout_s = 120       # one call measured ~3.5 s; a worker silent for 120 s is hung (fork out of a multithreaded process)

    def worker(conn, fn, args):
        sys.modules.pop("jax", None)                         # the forked worker is where JAX may load
        faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)   # its stacks when the parent signals it
        try:
            for item in fn(*args):
                conn.send_bytes(pickle.dumps(("item", item)))
            conn.send_bytes(pickle.dumps(("done", None)))
        except BaseException as e:
            conn.send_bytes(pickle.dumps(("error", f"{type(e).__name__}\n{traceback.format_exc()}")))
        conn.close()

    def forked_gpu(fn):
        def run(*args):
            ctx = multiprocessing.get_context("fork"); recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=worker, args=(send, fn, pickle.loads(pickle.dumps(args))))
            with send:
                require_single_thread_for_fork()
                proc.start()
            while True:
                if not recv.poll(worker_timeout_s):
                    os.kill(proc.pid, signal.SIGUSR1); time.sleep(1)              # the worker's stacks, then the kill
                    proc.kill(); proc.join()
                    raise AssertionError(f"the forked worker sent nothing for {worker_timeout_s} s and was killed (stacks above)")
                kind, value = pickle.loads(recv.recv_bytes())
                if kind == "item":
                    yield value
                elif kind == "done":
                    break
                else:
                    proc.join(); raise AssertionError(f"worker error: {value}")
            proc.join(worker_timeout_s)
            assert proc.exitcode is not None, "the forked worker did not exit after its last item"
        return run

    if zero:
        import app as Z                                      # the ZeroGPU entry: spaces before torch, the page module
        A, gpu = Z.A, None
        done.append("the ZeroGPU entry app.py imported")
    with S.served_on_fixture(S.LAYOUT, sha) as (A_, P):
        if not zero:
            A = A_
        st = A._load()
        assert not st["error"], st["error"]
        done.append("the layout loaded")
        A.build(runner=forked_gpu)
        done.append("the page built (the physics panel, every control)")
        args = S.query_args(A, st["cfg"], st["source"])
        last = None
        for item in A.run_pipeline(forked_gpu(A.compute), *args):
            last = item
        assert dict(zip(A.OUTPUTS, last))["result"]["A"]["n_streamlines"] > 0
        done.append("one query through run_pipeline, its files written and its figures drawn")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.scheme")
            rows = ["VERSION: STEJSKALTANNER", "0 0 0 0 0.0300 0.0100 0.0800"]       # gx gy gz |G| Delta delta TE (SI)
            rows += ["%d %d %d 0.0400 0.0300 0.0100 0.0800" % u for u in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
            with open(path, "w") as f:
                f.write("\n".join(rows) + "\n")
            assert P.protocol_from_scheme(path).n_b0 == 1
        done.append("an uploaded Camino scheme read")
        from space import lean
        from space.sources import disco as D
        assert len(lean.strands().read_tck(D.strands_path(), coordinate_unit_m=D.VOXEL_M)) > 0
        done.append("the ground truth's strand file read (the ground-truth tab's reader)")
    assert sys.modules.get("jax") is None and "jaxlib" not in sys.modules, "jax was imported in the page's process"
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zero", action="store_true", help="also import the ZeroGPU entry app.py (needs the zero stack: spaces, torch)")
    for line in page_process_run(ap.parse_args().zero):
        print("ok:", line, flush=True)
    print("jax is not in the page's process")
