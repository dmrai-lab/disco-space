# The ZeroGPU handoff: the refused GPU, and why the page's process holds no JAX

## What failed

On the ZeroGPU Space, a repeated query sometimes ended in a bare `AssertionError`. The Space's run log put every failure
at `spaces/zero/client.py:271`, `assert api_client().allow(allow_token=..., pid=...) is httpx.codes.OK`: ZeroGPU's own
handoff of a GPU to the worker it had just forked was refused, before any of this app's code ran in the worker and before
a GPU was in use. An otherwise identical request two seconds later ran. Each fork also logged `os.fork() ... JAX is
multithreaded ... deadlock`, because the page's process had imported JAX before ZeroGPU forked.

## What the app does about it

1. **One retry.** `space.app.run_pipeline` calls the GPU function through `space.app._retrying`. A refusal that arrives
   before the worker delivered anything (`space.app.worker_refused`: spaces' `ZeroGPUTaskException` wrapping an
   `AssertionError` whose worker traceback is the `allow` / `worker_init` frame of `spaces/zero/client.py`) is asked for
   once more, the headline saying so. No GPU time was used by the refused call, so no quota is spent. A second refusal is
   shown to the visitor as **GPU pool busy, try again**. Any other error, and a refusal after an item arrived, is not
   retried. Tests: `tests/test_gpu_handoff_retry.py`; `tools/check_zero_handoff.py` builds the real refusal from the
   installed `spaces` (it runs in the zero CI job).
2. **No JAX in the page's process.** The page's process imports no `dmipy_sim` or `dmipy_tract` (their `__init__` imports JAX).
   The numpy-only helpers it needs (the white-matter catalogue, the direction set, the `.tck` writer, the strand and scheme
   readers, the tractogram container) are loaded from the installed packages' own files by `space/lean.py`, and the
   tractogram crosses from the worker as plain arrays. Only the forked worker imports JAX. `tools/check_page_no_jax.py`
   runs the page's side of a whole request (page built, a query through the run button with the compute in a forked worker,
   files written, a scheme and the strand file read) with `sys.modules["jax"] = None`, so any import raises and names its
   importer; `tests/test_no_jax_in_page.py` runs it and pins each loaded helper to the package's own function.
   One path stays outside it: the brain page's `declared_segments` for a pack on local disk reads its header through
   `dmipy_sim.replay.publish` (the Space's packs are Hub URIs, which do not).

## The `spaces` version

- The Space builder installs `spaces` and `gradio` itself, in the same pip command as the staged `requirements.txt`, at
  versions it chooses (`spaces` is not ours to pin; `gradio` is the README's `sdk_version`). The lock still holds them
  (the CI stack installs it verbatim), but the deploy does not stage them (`space.zero_lock.BUILDER_OWNED`), the
  preflight refuses staged requirements that name one, and the startup check requires them importable without comparing
  their versions, printing what the builder gave. The preflight resolves the staged pins together with the builder's own
  command (`tools/deploy.py::ZERO_BUILDER_EXTRAS`, read from a build log): a build log showing a different command is
  the signal to update it. See the [deployment notes](../README.md#run-it) for the startup provenance requirements.
- It cannot be read without calling the Space; the log's evidence is mixed. `client.py:271` is, in 0.53.0, the assert in
  `allow()` (called from the worker's `initialize`, `_worker.py:221`); the name `worker_init` for that frame does not occur
  anywhere in 0.53.0, so a log that says `worker_init` came from a different release. `worker_refused` accepts both names.
- On PyPI, 0.53.0 (2026-11-20) is the newest release (checked 2026-12-13): no newer release exists to change `allow()`.
  In 0.53.0 the refusal is unchanged in kind: `allow()` asserts the pool's answer is 200 and the worker returns the
  `AssertionError`, so the retry above is the app's remedy at any release.

## No intra-op pool and no torch op in the page's process

Gradio and `spaces` run threads of their own, so the page's process cannot be held to "no threads". What it keeps is:
no intra-op pool and no torch or BLAS compute in the parent. A forked worker's first torch op (`torch.zeros` in the replay)
hung on the pool the parent had started, in the repeated query on the pool.

- `app.py`'s first statements set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1, before numpy or torch is
  imported, and `torch.set_num_threads(1)` follows the torch import. The worker's work is on the card and loses nothing.
  `tests/test_entry_threads.py` pins the order and that importing the entry leaves `torch.get_num_threads() == 1`.
- `tests/test_page_runs_no_torch_op.py` runs the page's whole non-GPU path (load, build, `prepare_runs`, the drawing and files
  after a call, the redraws, the ground-truth tab) through four identical calls with the tensor-creating ops of `torch`
  raising `page_ran_torch_op` in the page's process; the forked worker restores them first.
- The hosted acceptance (`tests/test_acceptance.py`, on the L4 Job) makes four identical calls through the entry in one
  session (`tools/hosted_four_calls.py`) and requires four identical answers.
