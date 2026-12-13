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
   tests/fixtures/expected_answer.txt BYTE FOR BYTE. The stored file is regenerated only by tools/build_fixture_layout.py.

The one network read is the ground truth's strand file (``[data] strands``, CC BY 4.0), at the revision the config pins.

    JAX_PLATFORMS=cpu DISCO_BACKEND=torch python tools/smoke_pinned.py [--lock requirements-zero.lock] [--expected FILE]
    python tools/smoke_pinned.py --lock requirements.lock --versions-only
"""
import argparse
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


def answer(layout, manifest_sha256):
    """One query on the fixture layout through the page's own entry point, as canonical text (no timings)."""
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)                              # anonymous: the strand file is public
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["DISCO_LAYOUT"] = layout
    sys.path.insert(0, ROOT)
    import numpy as np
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
        st = A._load()
        assert not st["error"], f"the source did not load: {st['error']}"
        cfg, src = st["cfg"], st["source"]
        S = type(src)
        panel = S.panel(cfg)
        vals = {c.name: c.value for row in panel.rows for c in row}
        vals["on"] = False                                   # the fixture stores bare diffusion only
        physics = [vals[f] for f in panel.fields]
        tc = S.tracking_controls(cfg)
        off = [False, CLASS, 1000, 30, 12.0, 24.0, 53.5]     # a shell row that is switched off
        shells = [True, CLASS, 1000, 30, 12.0, 24.0, 53.5] + off * (A.MAX_SHELLS - 1)
        # a custom protocol; the SNR on at the config's value; the tracker at the control's smallest density; one key; no ladder
        args = (A.CUSTOM, 1, True, cfg["noise"]["snr"], tc["density"][0], tc["max_angle"][2], tc["step"][2], 0, None,
                A.NO_KNOB, A.IDEAL, 1, False, *physics, *shells)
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
    finally:
        P.config = served


def compare(text, expected_path):
    """Byte-compare ``text`` with the stored file; a difference is an AssertionError naming the first differing line."""
    with open(expected_path, "rb") as f:
        stored = f.read()
    got = text.encode()
    if got != stored:
        a, b = got.decode().splitlines(), stored.decode().splitlines()
        first = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        raise AssertionError(f"the answer differs from {expected_path} (first at line {first + 1}: got {a[first:first + 1]}, stored {b[first:first + 1]})")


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
        print(f"the answer equals {os.path.relpath(a.expected, ROOT)} byte for byte")
    print(f"smoke total {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
