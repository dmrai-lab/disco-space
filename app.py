"""The ZeroGPU entry (disco-space#2): the same page as ``space/app.py`` on Hugging Face's shared GPU pool, which runs
PyTorch only and gives a GPU to a call decorated with ``spaces.GPU`` for its duration: here the compute alone (with
the source's share a run needs that the page has not cached, a brain's pack responses, so the call is entered as soon
as the request arrives); the cache lookup before it and the page's drawing and files after it stay in this process
(disco-space#7). The configuration is ``DISCO_CONFIG`` (``space/config.toml``, the DiSCo Space, unless the
Space sets another: ``brain.toml`` for the brain Space). The compute backend is torch (``DISCO_BACKEND=torch``), the
layout's packed words are streamed to the device a chunk at a time inside every call (``resident = false``: nothing
survives between calls),
deterministic algorithms are on and TF32 off inside the call. The source's data come from the Hub at the config's
revision, downloaded once when the container starts (the parent process loads it before the page serves; the forked
GPU worker inherits it). ``spaces`` must be imported before torch. The page's process has one math thread (OMP / MKL / OpenBLAS = 1 in the
environment before numpy or torch load, ``torch.set_num_threads(1)`` after) and runs no torch op before the fork."""
import os

# The page's process runs no torch or BLAS compute (the GPU worker, forked per call, does): no intra-op pool may exist in it,
# because a pool's threads in the parent are what a forked child's first torch op can deadlock on. These are the entry's
# first statements, before anything imports numpy or torch (tests/test_entry_threads.py pins their place).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

_install_report = os.environ.get("DISCO_ZERO_INSTALL_REPORT")
if __name__ == "__main__" or "SPACE_ID" in os.environ or _install_report is not None:
    from pathlib import Path
    from space.zero_lock import ZERO_LOCK, check_zero_lock

    _builder = check_zero_lock(Path(__file__).with_name(ZERO_LOCK),
                               install_report=Path(_install_report) if _install_report is not None else None)
    print("builder-owned packages:", ", ".join(f"{n} {v}" for n, v in sorted(_builder.items())), flush=True)

from space.forking import configure_fork_parent

configure_fork_parent()
os.environ.setdefault("DISCO_BACKEND", "torch")
os.environ.setdefault("DISCO_RESIDENT", "0")             # the pool drops the device between calls: words streamed per call
os.environ.setdefault("JAX_PLATFORMS", "cpu")            # jax is a library dependency here; it never sees the GPU, and this process never imports it (docs/zerogpu-handoff.md)

from space.limits import cap_threads, cap_affinity      # noqa: E402  (no numpy behind it)
cap_threads()                                           # BLAS / OpenMP threads = the cgroup's CPU quota, not the 192 CPUs the pool shows
cap_affinity()                                          # and the CPUs the process may run on, which sizes XLA's and torch's pools

import spaces                                           # noqa: E402  (before torch, as ZeroGPU requires)
import torch                                            # noqa: E402

torch.set_num_threads(1)                                # no intra-op pool in the page's process (the worker's work is on the card)

from space import app as A                              # noqa: E402

def gpu_runner(fn):
    """``fn`` (:func:`space.app.compute`) under the GPU for the seconds :func:`space.app.estimated_seconds` reads off
    the inputs (``DISCO_GPU_SECONDS`` overrides with a fixed number), deterministic, full precision. Its first
    argument is the source's share of the run the page has cached (:func:`space.app.prepare_runs`, a lookup), the
    page's inputs follow. A generator: its stage texts and its payload cross from the worker to the page's process,
    where the page draws and writes files after the device is released."""
    fixed = os.environ.get("DISCO_GPU_SECONDS")
    duration = (lambda *args, **kw: int(fixed)) if fixed else (lambda prepared, *args, **kw: A.estimated_seconds(*args))

    @spaces.GPU(duration=duration)
    def run(*args):
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield from fn(*args)
    return run


@spaces.GPU(duration=60)
def probe():
    """What the GPU worker sees: the device, the memory, the layout's files and how fast they read (an API endpoint
    for the deployment check, `/probe`)."""
    import glob, json, time
    import numpy as np
    st = A._load(); src = st["source"]; where = getattr(getattr(src, "layout", None), "path", "")
    out = dict(torch=torch.__version__, cuda=torch.cuda.is_available(), device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               gpu_memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None,
               layout=where, data=sorted(os.path.basename(p) for p in glob.glob(os.path.join(where, "*")))[:12], backend=os.environ.get("DISCO_BACKEND"),
               resident=os.environ.get("DISCO_RESIDENT"), load_seconds=round(st.get("load_seconds", float("nan")), 1), error=st.get("error"),
               cpus=len(os.sched_getaffinity(0)), cpu_count=os.cpu_count())
    try:
        with open("/proc/meminfo") as f:
            mem = dict(l.split(":") for l in f.read().splitlines() if ":" in l)
        out["host_ram_total_gb"] = round(int(mem["MemTotal"].split()[0]) / 1e6, 1); out["host_ram_available_gb"] = round(int(mem["MemAvailable"].split()[0]) / 1e6, 1)
    except Exception as e:
        out["meminfo"] = repr(e)[:100]
    files = sorted(glob.glob(os.path.join(where, "p_*.npy")))
    if files:
        t0 = time.perf_counter(); m = np.load(files[0], mmap_mode="r"); chunk = np.array(m[:100000]); dt = time.perf_counter() - t0
        out["read_mb"] = round(chunk.nbytes / 1e6, 1); out["read_mb_per_s"] = round(chunk.nbytes / 1e6 / dt, 1)
        t0 = time.perf_counter(); torch.as_tensor(chunk.view(np.int32), device="cuda"); torch.cuda.synchronize(); out["upload_mb_per_s"] = round(chunk.nbytes / 1e6 / (time.perf_counter() - t0), 1)
    # the time-segment image inside this worker, streamed and (when it fits) resident: first and second call
    try:
        name = "d10.2-D16.7"
        seq = src.sequence(name, np.full(184, 1000.0), np.tile([0.6, 0.0, 0.8], (184, 1)))
        for resident in (False, True):
            for k in ("first", "second"):
                t0 = time.perf_counter(); src.layout.image(seq, partition=name, backend="torch", resident=resident); torch.cuda.synchronize()
                out[f"image_{'resident' if resident else 'streamed'}_{k}_s"] = round(time.perf_counter() - t0, 2)
        out["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        src.layout.release()
    except Exception as e:
        out["image_probe_error"] = repr(e)[:300]
    return json.dumps(out)


if __name__ == "__main__":
    import gradio as gr
    from space import startlog
    from space.limits import cpu_quota
    from space.sources.disco import hub_blobs
    data = A.P.config().get("data")
    logger = startlog.start(cache=hub_blobs(data) if data is not None else None, cpus=cpu_quota())
    try:
        st = A._load()                                   # the layout from the Hub, once per container, on the CPU side
    finally:
        startlog.stop()
        logger.join()
    print(f"start: the source did not load: {st['error']}" if st["error"] else
          f"start: the source loaded in {st['load_seconds']:.0f} s", flush=True)
    demo = A.build(runner=gpu_runner)
    with demo:
        probe_out = gr.Textbox(visible=False)
        gr.Button("probe", visible=False).click(probe, outputs=probe_out, api_name="probe")
    demo.queue(max_size=16).launch()
