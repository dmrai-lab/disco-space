# The DiSCo Space

The application behind the Hugging Face Space **rfick/disco-replay** (to move to SubstrateCommons once the organisation has
compute credits; dmrai-lab/dmipy-sim#505): the
pinned dependency stack, the Gradio page, the acceptance gate, and the deploy workflow. The libraries
(dmipy-replay, dmipy-sim, dmipy-fit, dmipy-tract) stay free of all of it; this repository is the one place the world is pinned,
to the released dmipy 3.0 line on PyPI.

**What it does.** The DiSCo phantom's walkers were simulated once and published as a replay pack
([SubstrateCommons/disco-replay](https://huggingface.co/datasets/SubstrateCommons/disco-replay)). A user picks an
acquisition, an SNR and the tracker's settings; the Space replays the whole 40³ grid from the stored walk, adds
Rician noise, fits CSD (order 8, the single-fibre response from the volume), tracks probabilistically from the
sixteen regions and scores the 16 × 16 connectome against the dataset's strand-count and area matrices. Every
stage's time is on screen.

**The physics as knobs.** The walk carries more than positions: each walker's pool, its wall contacts and the
susceptibility field it saw are stored as tiers, so the same run can be evaluated bare or in tissue at a scanner.
The *tissue and scanner* panel sets the field (presets 0.064, 1.5, 3, 7, 11.7 T or any value), its direction in the
phantom's frame (along z, transverse, or free angles), T2 and T1 per pool, the surface relaxivity and myelin's
susceptibility, each tier switchable on its own; the defaults are dmipy-sim's cited white-matter catalogue at the
nearest field. A stimulated-echo pulse timing (δ 7.6 / TM 38.3 ms) is the twin of DiSCo's b = 3091 class: the same
diffusion time with the magnetisation stored along z, so the field acts only during the two δ.

**The scanner.** Besides the ideal scanner the menu holds three catalogued machines of dmipy-replay (the Hyperfine Swoop
64 mT, the Siemens Prisma 3 T and Terra 7 T). A machine sets the field and its direction, refuses a shell beyond its
gradient limit and plays every term its catalogue entry carries at the phantom's place in the bore: on DiSCo, a
distance from isocentre the page offers, every voxel's delivered gradient exactly on the shape-moment layout (with
the layout's background moments for a magnet's own gradient); on the brain, the head centre at isocentre and the
voxels binned into encoding classes, each class's delivered waveform expanded by the packs. `docs/scanner.md` is the
design note: each term, how it enters each page, its exactness and cost, and what is refused (the Swoop on the brain).

**The Replay DWI Explorer** (the third tab) shows what the replay made before the noise and the tractography: the
ingredient of each tier per voxel (the intra-axonal weight fraction; the walkers' wall contact, a boundary local
time of 0–58 µm on DiSCo with a contact survival of 0.89–1 at ρ₂ = 1.16 µm/s; the spread of the sheath field's
dephasing phase at the echo, 0.10 rad in strand voxels at 3 T and 0.24 rad at 7 T), then the same walk replayed
noise-free with the tiers switched on one at a time, A and B, and any layer's signal, its difference to the
previous layer or B minus A, in the DWI or in the tensor's MD and FA, divided by the replay floor when asked.

**Two modes, one app.** The hosted Spaces run in *demo* mode: the acquisition's pulse timing is one of a few
stored waveforms (the time-segment layout, `SubstrateCommons/disco-time-segments`), so a run takes seconds and the b-values, directions, SNR, tissue and scanner stay free. The same app beside the
columnar pack runs in *full* mode: every run reads the pack, so δ, Δ, TE and a Camino `.scheme` upload are free,
and a run takes minutes (the plan on screen says how many). The mode is the process's configuration:

```bash
python -m space.app                                                                          # demo: the stored classes
DISCO_MODE=full DISCO_COLUMNS=hf://SubstrateCommons/disco-replay/disco python -m space.app   # full: the pack from the Hub
DISCO_MODE=full DISCO_COLUMNS=/path/to/disco python -m space.app                             # full: the pack on disk
```

**The data path.** `SubstrateCommons/disco-time-segments` is the *time-segment layout* (dmipy-sim writes it, dmipy-replay reads it) of the v2 DiSCo walk
(321 M walkers): per walker and term of each stored timing class, the term vector of its path, packed into 11-12-bit
fields of 32-bit words, beside each sequence group's tier words (pool, gated contact, the field basis's channels) and
background words. A class is ONE waveform (`space/classes.py` builds it from `[shapes]` with dmipy-replay's sequence builders
and checks it against the layout's partition at load): square-lobe PGSE classes, a stimulated echo, and the cosine
OGSE at 50 Hz (a shaped term, its 200 T/m/s edges as built at b = 1000). A shell plays its class's waveform at its
b-values and directions; the app streams the packed words to the device a chunk at a time and decodes them in the
kernel (`[compute] resident = false`), so one class of the whole grid needs about 3.4 GB of anonymous memory on a CPU
host. The presets are the paper's DiSCo flagship acquisitions, their gradient tables in `data/protocols/` (the files
the paper replays). The gate (`tests/test_acceptance.py`) replays the pack the layout was contracted from
(`SubstrateCommons/disco-replay`) walker by walker at 32 voxels and holds the page's S/S0 to 1e-3 of it, for DiSCo's
protocol bare / 3 T / 7 T and every preset.

## Layout

```
requirements-zero.txt      the pins (the released dmipy 3.0 line from PyPI), the human-readable input
requirements-zero.lock      the hash-locked Python 3.10 Space stack used by deploy, acceptance and CPU tests
requirements-tools.txt      additional dependencies for the brain asset and parcellation builders
requirements-tools.lock     hash-locked builder dependencies installed alongside the Space stack for CPU tests
tests/fixtures/             the CI smoke's 28 KB fixture layout, its sha256 and stored answer (tools/build_fixture_layout.py makes all three; never published)
space/config.toml           the DiSCo Space: dataset + layout revision, the timing classes, DiSCo's shells, presets, tracking, the gate
space/brain.toml            the brain Space (DISCO_CONFIG=brain.toml): the asset, the pack menu, the timing classes, presets, the GPU budget
space/pipeline.py           replay -> noise -> reconstruction -> track -> score, plain functions with timings; the Source interface
space/sources/disco.py      the DiSCo source: its layout (demo) and columnar pack (full), texts, panel, regions, ground truth, budget
space/sources/brain.py      the brain source: an asset (FOD, fractions, parcellation) composed with WM / GM packs on the device
space/app.py                Gradio Blocks over the configured source: four tabs (acquisition, tissue and scanner; the truth; the
                            Replay DWI Explorer; results: DWI slice viewer with FOD peaks, 3-D tractogram, connectome, timings,
                            downloads); the progress bar names the stage
space/viewers.py            the figures (matplotlib slices and matrices, Plotly 3-D views); nothing derived here
data/                       DiSCo mask, regions, gradient table, ground-truth matrices and strands (CC BY 4.0, see SOURCE.md)
tests/test_pipeline.py      CPU: protocol construction, DiSCo's table, the score on the ground truth itself
tests/test_acceptance.py    GPU + data: the gate (Pearson, missed pairs, the reference volume, timings)
tests/test_brain.py         the brain source on its local fixture: the replay against dmipy-replay's Phantom, the page's chain
tools/build_brain_fixture.py  the BATMAN subject in the brain asset's layout (local development fixture, never published)
tools/measure_brain.py      the brain's costs per stage (the [budget] of brain.toml is refit from it)
.github/workflows/tests.yml  the CPU tests on every pull request and push to main
.github/workflows/acceptance.yml  the acceptance test as a Hugging Face Job on an L4 (GitHub runners have no GPU), on the zero lock, torch backend, through `space.app.run_pipeline`
.github/workflows/deploy.yml  on a tag: the zero smoke and the acceptance test, then the demo (`--zero`, the lock as its requirements)
```

## Run it

Deploy: the demo, `rfick/disco-replay`, is the only release target (`python tools/deploy.py --zero --space rfick/disco-replay`,
run by `.github/workflows/deploy.yml` on a tag after the zero smoke and the acceptance test). The deploy stages exact
pins from `requirements-zero.lock` as `requirements.txt`, and runs the ZeroGPU builder's combined pip resolution in a
fresh Python 3.10 environment before upload. The lock also ships for the entry's installed version and wheel archive
SHA-256 checks. The current lock pins `torch==2.13.0`, within the builder's `torch<=2.13.0` constraint.
Startup requires wheel archive provenance. Pip records it in `direct_url.json` for direct wheel installs with a recorded
SHA-256. The builder's index installs by name with `--no-cache-dir` do not supply that evidence.
The acceptance Job installs the staged `requirements.txt` into a plain Python 3.10 image with `--no-deps`.
It supplies pip's install report to the ZeroGPU entry, which checks the installed versions and wheel archive
hashes against the lock before the acceptance query runs through `space.app.run_pipeline` on the torch backend.
The acceptance workflow uses a 45-minute Job timeout. A manual run can set `timeout` to a number of minutes such as `60m`.

**Failed builds.** After the upload the deploy waits for the Space's build (`--wait-minutes`, default 30, polling
`get_space_runtime(...).stage`) and reports the final stage. On a failure stage (`BUILD_ERROR`, `RUNTIME_ERROR`,
`CONFIG_ERROR`, or the wait timing out) it saves the build log and the run log (the SSE endpoints
`/api/spaces/<space>/logs/build` and `/logs/run`) under `--log-dir` (default: a new timestamped directory) BEFORE
anything else -- the build-log endpoint streams only the current build -- prints their paths, and exits non-zero with
`deploy_build_failed: <stage>; logs: <paths>`. Only then does an optional `--rollback-to <revision>` restore the
Space to that revision's exact file tree (`snapshot_download` + `upload_folder` with `delete_patterns` covering every
path) and wait for RUNNING. The logs are fetched with the same token `HfApi` uses; the token is never printed or part
of a file name.

**Storage.** Both Spaces download the layout from the dataset at the config's pinned revision when their container
starts, with the Hub library's `snapshot_download` (a large file in parallel pieces; dmipy-replay's own client fetches one
connection a file, which took 13 minutes for the 54.7 GB layout on the ZeroGPU Space), restricted to the files
dmipy-replay's `TimeSegmentLayout.files` names for the config's classes, and then open the layout from that local
directory. The files land in the Hub cache, `$HF_HOME/hub` (else `~/.cache/huggingface/hub`): the ZeroGPU parent process uses the default before the page serves; the start's
progress lines name the directory they measure. A wake costs one download per container start, not per visitor; nothing is mounted. The Storage
Bucket of the first deployment (`rfick/disco-space-data`) is retired by `tools/deploy.py`, which removes the
`DISCO_MOMENTS` variable and any volume it finds. Measured 2026-09-29 (A10G, with the bucket): a wake without a
build served in 16 s and the first DiSCo 364 request after it answered in 86 s wall; the Hub-download figures are
measured on the next deploy.

```bash
pip install --require-hashes --no-deps -r requirements-zero.lock   # Linux x86_64, Python 3.10
python -m space.app                              # http://localhost:7860; the layout downloads into dmipy-replay's cache
pytest tests/test_pipeline.py                    # CPU
DISCO_GATE=1 DISCO_BACKEND=torch pytest tests/test_acceptance.py -s   # the gate, on a GPU
```

For asset building, install both locks with `pip install --require-hashes --no-deps -r requirements-zero.lock -r requirements-tools.lock`.
Run `tools/lock.sh` after changing either input, and `tools/lock.sh --check` to verify both locks.

**Determinism.** The JAX backend run with `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (the earlier Docker image set it): without it
the GPU scatter-add of the replay differs between runs by up to 5e-7 on the normalised signal, which the CSD
amplifies to 1e-2 on the SH coefficients and the tracker into a few different streamlines (Pearson moved by 1e-5).
With it two runs are bit-identical at a 7 % cost on the replay (2.48 s against 2.31 s on an L40S).

## ZeroGPU

`rfick/disco-replay` (formerly `rfick/disco-zero`) is the same application on Hugging Face's shared GPU pool (Gradio SDK, `zero-a10g`; the pool
handed an RTX PRO 6000 Blackwell MIG slice with 51 GB): `DISCO_BACKEND=torch` switches the layout image, the CSD
solver and the tracker to their PyTorch kernels (dmipy-sim#510, dmipy-fit#37, dmipy-tract#4), `spaces.GPU` wraps the
run, the layout is downloaded from the Hub into the parent process once per container and the forked GPU worker inherits
it (the host-to-device transfer runs at 8 GB/s), and nothing in the worker touches JAX (the noise
draw comes from numpy there; a JAX call in the forked worker aborts the task). Measured 2026-09-30 through the API
on the tiered layout (3 T, every tier on, SNR 30): the container built and started in 364 s (the 31.6 GB layout
downloaded from the Hub and preloaded in 55 s of that); DiSCo 364 in 84 s wall, 30 s in the pipeline (replay 22.8 s
with the per-call transfer of the moment and tier columns, noise 0.5, CSD 3.3, tracking 3.3), Pearson 0.924; a
custom two-shell protocol (77 measurements) in 54 s wall, 9.6 s in the pipeline; DiSCo 364 with B (the transverse
field), the tier ladder and the ingredient maps in 240 s wall. No idle cost, no sleep; per-visitor quotas instead of
a queue on one card.

**The SNR is defined at M0**, the bare signal of the fullest water voxel, and each voxel's noise follows its own
b = 0 signal: on DiSCo 364 at 3 T with every tier the b = 0 signal is 0.32–0.38 of M0 (T2 near TE, the walls'
contact in the densest strand voxels), so SNR 30 at M0 is SNR 11 at b = 0 and the connectome's Pearson vs strand
count goes from 0.924 (bare, or SNR 80 at M0) to 0.912; noiseless it is 0.927 (measured on an L40S, 2026-09-30). Deploy with `tools/deploy.py --zero --space rfick/disco-replay`
(`README-zero.md`, `requirements-zero.txt`, the root `app.py`).

**The brain Space** (`rfick/brain-zero`, disco-space#8) is this repository deployed with
`tools/deploy.py --zero --space rfick/brain-zero --config brain.toml`: the deploy sets `DISCO_CONFIG=brain.toml` on the
Space and takes `README-brain-zero.md` as its README (its measured table). The page, the pipeline and the quota
machinery are the same; the source (`space/sources/brain.py`) is a real brain composed from an asset and two packs.

## Measured

**The gate at the pins of 2026-10-04** (dmipy-sim 1b79d2e, dmipy-fit c3dcc54, dmipy-tract 7da22c3, the layout at dataset
revision afe5589; not re-measured on the dmipy 3.0 line): DiSCo 364, noiseless, 659,840 seeds, deterministic XLA ops, JAX on a GH200 (XLA memory
fraction 0.3), 2026-10-04; `tests/test_acceptance.py`, 7 of 7 passed in each of two runs.

Two runs: the first with an empty Hub cache, the second right after it.

| stage | run 1 first call (s) | run 1 steady (s) | run 2 first call (s) | run 2 steady (s) |
|---|---|---|---|---|
| layout on the device (once per process; run 1 includes the Hub download into an empty cache) | 281.8 | | 20.9 | |
| replay, 364 measurements on 3 timing classes | 1.46 | 1.47 | 1.55 | 1.77 |
| CSD (response + `csd_tournier07_jax`, order 8) | 2.78 | 0.37 | 2.00 | 0.57 |
| tracking (probabilistic, density 4) | 14.8 | 1.17 | 9.85 | 1.99 |
| whole pipeline | 19.2 | 3.18 | 13.6 | 4.51 |

Score in both runs: Pearson 0.9270634171621878 vs strand count, 0.929 vs cross-sectional area; 120 of 120 pairs
connected (25 in the ground truth: 95 false, 0 missed), the same Pearson to the last digit as the runs on an L40S and an L4
below. The replay of the DiSCo 364 protocol from the layout is within 2.01e-7 of the published bare reference volume
on every one of the 31,802 voxels with signal (1.89e-7 at 3 T and 1.91e-7 at 7 T with every tier on), in both runs.

Each machine of the scanner menu at 7.9 cm from isocentre along R-L on DiSCo 364 (`gate_scanners.json`; the replay
alone, against the ideal scanner at the machine's field and direction; none of the three can play DiSCo 364 on the
page, the gate times it at the gate's protocol):

| scanner | machine replay first / steady (s), runs 1; 2 | ideal at its field, first / steady (s), runs 1; 2 | max abs(dS) vs ideal |
|---|---|---|---|
| Hyperfine Swoop 64 mT (with the layout's background moments) | 7.67 / 5.24; 8.69 / 6.82 | 6.77 / 1.93; 8.30 / 2.84 | 0.058 |
| Siemens Prisma 3 T | 5.37 / 3.30; 5.54 / 4.87 | 1.94 / 1.91; 2.59 / 3.17 | 0.0099 |
| Siemens Terra 7 T | 3.31 / 3.33; 5.52 / 3.61 | 1.97 / 1.93; 3.42 / 3.11 | 0.0098 |

In run 1, on a quiet device, a machine's steady replay adds 1.4 s (the Prisma, the Terra) to 3.3 s (the Swoop, its
background columns) to the ideal scanner's 1.9 s: the delivered vectors on the host and the per-tile gather. Run 2's
steady replays are 0.3-1.6 s higher, the ideal scanner's included: the box is shared.

**Earlier pins, not re-measured on the dmipy 3.0 line** (dmipy-sim 22fc873 / a184a8f, 2026-09-29), the gate on the same
protocol:

| stage | L40S first call (s) | L40S steady (s) | L4 first call (s) | L4 steady (s) |
|---|---|---|---|---|
| layout on the device (once per process; L40S from a local copy, L4 from the Hub, 13 GB) | 8.1 | | 84.0 | |
| replay, 364 measurements on 3 timing classes | 2.5 | 2.4 | 4.6 | 5.0 |
| CSD (response + `csd_tournier07_jax`, order 8) | 4.6 | 2.9 | 5.4 | 3.6 |
| tracking (probabilistic, density 4) | 18.7 | 2.5 | 24.7 | 7.1 |
| whole pipeline | 26.0 | 7.9 | 34.9 | 15.9 |

Score on both: Pearson 0.927 vs strand count, 0.929 vs cross-sectional area; 120 of 120 pairs connected, 0 missed;
the replay within 2.0e-7 of the published bare reference (K = 64 bands, band error 1.4e-4 against the pack's floor
4.8e-3). That L4 run was the gate job in the former Docker Space's image on the JAX backend (2026-09-29); the gate job now runs on the zero lock, torch backend (`tools/gate_job.py`).

**Live Space** (not re-measured on the dmipy 3.0 line; the former Docker Space `rfick/disco`, A10G small after two "not enough hardware capacity" failures on the L4 on 2026-09-29,
through its API with `tools/live.py`): first request after a cold start 150 s wall (layout on the device 104 s
once per process, then 49.6 s for DiSCo 364 at SNR 30 including every compile: replay 9.4, noise 1.1, CSD 6.5,
tracking 32.4, score 0.3; Pearson 0.924 / 0.926). A custom two-shell protocol (77 measurements) right after: 34 s
wall, 11.8 s in the pipeline (replay 1.4, CSD 4.3, tracking 5.2), Pearson 0.904. The `.tck` (290 MB), the DWI with
its table and the FOD field download from the page.
