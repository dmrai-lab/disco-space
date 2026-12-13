"""The Space on its own pinned stack, CPU, on a TINY committed layout: the check CI runs after installing a lock.

1. every distribution of the lock is installed at exactly the locked version;
2. the page module (space/app.py, the module app.py serves) imports and loads the fixture layout
   (tests/fixtures/disco_layout/: the Space's own layout format, one timing class, six voxels, a few tens of KB; made by
   tools/build_fixture_layout.py), its files' sha256 and its manifest hash checked against tests/fixtures/disco_layout.sha256.
   The served config is read as it is and reduced in memory to that one class (the layout's manifest hash the fixture's);
   every physics setting is the served one. The real layout is 55 GB and is not read here;
3. ONE query goes through the page's own run button (``space.app.run_pipeline`` on ``space.app.compute``), on the torch backend the ZeroGPU Space runs (``DISCO_BACKEND=torch``): one b = 1000
   shell of 30 directions on the stored class, bare diffusion (the fixture has no tiers), the tracker at its smallest
   density;
4. the answer (:func:`answer`: the replayed, noised signal and the CSD peak amplitude in every populated voxel, the
   streamline count and the 16 x 16 connectome matrix, floats to 6 significant digits, no timings) equals the stored
   tests/fixtures/expected_answer.txt (:func:`compare`): the structural and integer fields exactly, the floating fields
   within a tolerance derived from float32 rounding and the reduction length of the step that makes each
   (:func:`derived_tolerances`), because the stored answer is made on one host and float32 sums differ across BLAS and
   CPUs. The stored file is regenerated only by tools/build_fixture_layout.py.

The one network read is the ground truth's strand file (``[data] strands``, CC BY 4.0), at the revision the config pins.

    JAX_PLATFORMS=cpu DISCO_BACKEND=torch python tools/smoke_pinned.py [--lock requirements-zero.lock] [--expected FILE]
    python tools/smoke_pinned.py --lock requirements.lock --versions-only
"""
import argparse
import contextlib
import hashlib
import importlib.metadata as md
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
LAYOUT = os.path.join(FIXTURES, "disco_layout")
SHA256S = os.path.join(FIXTURES, "disco_layout.sha256")
EXPECTED = os.path.join(FIXTURES, "expected_answer.txt")
CLASS = "d10.2-D16.7"
FORMAT = "disco-space smoke answer 1"


def locked(path):
    """{normalised name: version} of the ``name==version`` lines of a pip-compile lock."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)", line)
            if m:
                out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


def check_versions(lock):
    pins = locked(lock)
    assert pins, f"no pins read from {lock}"
    wrong = {n: (v, md.version(n)) for n, v in pins.items() if md.version(n) != v}
    assert not wrong, f"installed differs from the lock (locked, installed): {wrong}"
    print(f"{len(pins)} distributions at their locked versions", flush=True)


def fixture_hashes():
    """The manifest sha256 the fixture's recorded hashes state, after checking every layout file against them."""
    want = {}
    with open(SHA256S) as f:
        for line in f:
            if line.strip():
                h, name = line.split(None, 1)
                want[os.path.basename(name.strip())] = h
    have = {n: hashlib.sha256(open(os.path.join(LAYOUT, n), "rb").read()).hexdigest() for n in sorted(os.listdir(LAYOUT))}
    assert have == want, f"the fixture layout differs from its recorded sha256: {sorted(set(have.items()) ^ set(want.items()))}"
    return want["manifest.json"]


def fixed(x):
    return "%.6e" % x


@contextlib.contextmanager
def served_on_fixture(layout, manifest_sha256):
    """The page module on the fixture layout: the served config read as it is and reduced in memory to the fixture's one
    class (the layout's manifest hash the fixture's); every physics setting is the served one. Yields ``(A, P)``, the
    page module and the pipeline module, with the config patched for the duration."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)                              # anonymous: the strand file is public
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["DISCO_LAYOUT"] = layout
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from space import app as A
    from space import pipeline as P

    served = P.config

    def one_class(path=None):
        cfg = served(path)
        cfg["shapes"] = {CLASS: cfg["shapes"][CLASS]}
        cfg["presets"] = {n: v for n, v in cfg.get("presets", {}).items() if v["shape"] == CLASS}
        cfg["disco"]["shells"] = [s for s in cfg["disco"]["shells"] if s["shape"] == CLASS]
        cfg["data"]["manifest_sha256"] = manifest_sha256
        return cfg
    P.config = one_class
    try:
        yield A, P
    finally:
        P.config = served


def query_args(A, cfg, src, *, n_dirs=30, key=0):
    """The smoke's one query as the run button's positional inputs: a custom protocol of one b = 1000 shell of ``n_dirs``
    directions on the stored class, bare diffusion (the fixture has no tiers), the SNR on at the config's value, the
    tracker at the control's smallest density, tracker key ``key``, no ladder."""
    S = type(src)
    panel = S.panel(cfg)
    vals = {c.name: c.value for row in panel.rows for c in row}
    vals["on"] = False                                       # the fixture stores bare diffusion only
    physics = [vals[f] for f in panel.fields]
    tc = S.tracking_controls(cfg)
    off = [False, CLASS, 1000, 30, 12.0, 24.0, 53.5]         # a shell row that is switched off
    shells = [True, CLASS, 1000, n_dirs, 12.0, 24.0, 53.5] + off * (A.MAX_SHELLS - 1)
    return (A.CUSTOM, 1, True, cfg["noise"]["snr"], tc["density"][0], tc["max_angle"][2], tc["step"][2], key, None,
            A.NO_KNOB, A.IDEAL, 1, False, *physics, *shells)


def answer(layout, manifest_sha256):
    """One query on the fixture layout through the page's own entry point, as canonical text (no timings)."""
    import numpy as np
    with served_on_fixture(layout, manifest_sha256) as (A, P):
        st = A._load()
        assert not st["error"], f"the source did not load: {st['error']}"
        cfg, src = st["cfg"], st["source"]
        args = query_args(A, cfg, src)
        t = time.perf_counter(); last = None
        for item in A.run_pipeline(A.compute, *args):
            last = item
        print(f"query through run_pipeline: {time.perf_counter() - t:.1f} s", flush=True)
        out = dict(zip(A.OUTPUTS, last))
        assert isinstance(out["headline"], str) and out["headline"].strip(), "no headline"
        rs = out["result"]["A"]
        dwi = np.asarray(rs["dwi"], dtype=float)
        amp = np.asarray(rs["peak_amp"], dtype=float)
        populated = np.argwhere(np.asarray(src.M0) > 0)
        lines = [FORMAT, f"class {CLASS}", f"backend {P.backend(cfg)}", f"measurements {dwi.shape[-1]}", f"populated voxels {len(populated)}",
                 f"streamlines {int(rs['n_streamlines'])}", "matrix"]
        lines += [" ".join(str(int(v)) for v in row) for row in np.asarray(rs["matrix"])]
        for ijk in populated:
            i, j, k = (int(v) for v in ijk)
            lines.append(f"voxel {i} {j} {k}")
            lines.append("dwi " + " ".join(fixed(v) for v in dwi[i, j, k]))
            lines.append("peak_amp " + fixed(amp[i, j, k]))
        sig = dwi[tuple(populated.T)]
        assert np.isfinite(sig).all() and sig.min() >= 0 and sig.max() > 0, "the replayed signal is empty, negative or not finite"
        return "\n".join(lines) + "\n"


def derived_tolerances(n_meas):
    """The float tolerances of :func:`compare`, derived from the code that produces each field (nothing guessed):

    float32 arithmetic rounds each operation by at most half of ``eps32``, and a sum of ``L`` float32 terms carries at
    most ``L * eps32`` relative error (the bound a chain of ``L`` adds can reach, which the platform's BLAS or the
    kernel's summation order moves anywhere inside). Hosts differ only inside that bound. ``L`` per field:

    * ``dwi`` (the replayed signal, then the noise added in float64 on top, which cannot raise the error: the Rician
      magnitude has slope at most 1 in the signal). The layout's image kernel (dmipy_replay ``TimeSegmentLayout.image``,
      float32) forms each walker's phase as ``sum_s q_s . m_s`` over the partition's ``n_seg`` segments' 3-vectors
      (``3 * n_seg`` terms: the length of the manifest's ``partitions[...]["segments"]``), then sums over the voxel's ``n_walkers``
      (the manifest's ``source.walk.n_walkers``). Both bounds multiply here (a phase error of one walker is a signal error
      of the same relative size, and the walker sum adds its own): ``L_dwi = 3 * n_seg * n_walkers``, an upper bound of their
      sum for any phase up to a few radians. The error is absolute, against the voxel's b = 0 signal (the signal is
      normalised by it, so its scale is 1): ``|got - stored| <= eps32 * L_dwi * max |stored dwi of the voxel|``.
    * ``peak_amp`` (the FOD's largest value over the tracker's hemisphere): the dwi error above enters the CSD solve
      (dmipy_fit's batched Tournier solver, float32 by default), whose design products contract the ``n_meas``
      measurements and whose peak is the dot of the ``n_coef`` SH coefficients with a basis row (``P.SH_ORDER``):
      ``L_peak = L_dwi + n_meas + n_coef``, relative to the stored amplitude: ``|got - stored| <= eps32 * L_peak * |stored|``.

    Returns ``(abs_dwi_per_unit_scale, rel_peak)``: the two multipliers of eps32 * L."""
    import json
    import numpy as np
    sys.path.insert(0, ROOT)
    from space import pipeline as P
    with open(os.path.join(LAYOUT, "manifest.json")) as f:
        m = json.load(f)
    n_seg = len(m["partitions"][CLASS]["segments"])
    n_walkers = m["source"]["walk"]["n_walkers"]
    n_coef = (P.SH_ORDER + 1) * (P.SH_ORDER + 2) // 2
    eps32 = float(np.finfo(np.float32).eps)
    L_dwi = 3 * n_seg * n_walkers
    return eps32 * L_dwi, eps32 * (L_dwi + n_meas + n_coef)


def compare(text, expected_path):
    """Compare ``text`` with the stored file. Structural and integer fields (the header, the class, the counts, the
    voxel indices, the connectome matrix) must be EXACT; the floating fields (``dwi`` and ``peak_amp`` lines) agree within
    :func:`derived_tolerances` (float32 across hosts: BLAS and summation order). Any difference is an AssertionError
    naming the first line."""
    import numpy as np
    with open(expected_path, "rb") as f:
        stored_text = f.read().decode()
    stored, got = stored_text.splitlines(), text.splitlines()
    assert len(got) == len(stored) and text.endswith("\n") == stored_text.endswith("\n"), \
        f"the answer differs from {expected_path}: {len(got)} lines, stored {len(stored)}"
    n_meas = next(int(l.split()[1]) for l in stored if l.startswith("measurements "))
    dwi_abs, peak_rel = derived_tolerances(n_meas)
    for n, (g, s) in enumerate(zip(got, stored), 1):
        if g == s:
            continue
        key = s.split(" ", 1)[0]
        if key not in ("dwi", "peak_amp"):
            raise AssertionError(f"the answer differs from {expected_path} at line {n} (exact field): got {g[:100]!r}, stored {s[:100]!r}")
        gv, sv = np.array(g.split()[1:], float), np.array(s.split()[1:], float)
        assert gv.shape == sv.shape, f"line {n}: {gv.shape[0]} values, stored {sv.shape[0]}"
        tol = dwi_abs * np.abs(sv).max() if key == "dwi" else peak_rel * np.abs(sv)
        bad = np.abs(gv - sv) > tol
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise AssertionError(f"the answer differs from {expected_path} at line {n} ({key} value {i}): got {gv[i]:.6e}, stored {sv[i]:.6e}, "
                                 f"|difference| {abs(gv[i] - sv[i]):.2e} > the derived tolerance {float(np.broadcast_to(tol, sv.shape)[i]):.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default=os.path.join(ROOT, "requirements-zero.lock"))
    ap.add_argument("--expected", default=EXPECTED)
    ap.add_argument("--versions-only", action="store_true", help="check the installed versions against the lock and import the page module, no query")
    a = ap.parse_args()
    t_start = time.perf_counter()
    check_versions(a.lock)
    sha = fixture_hashes()
    print(f"fixture layout files at their recorded sha256 (manifest {sha[:12]})", flush=True)
    if a.versions_only:
        sys.path.insert(0, ROOT)
        from space import app  # noqa: F401
        print("the page module imports")
    else:
        compare(answer(LAYOUT, sha), a.expected)
        print(f"the answer equals {os.path.relpath(a.expected, ROOT)} (exact structure, floats within the derived tolerance)")
    print(f"smoke total {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
