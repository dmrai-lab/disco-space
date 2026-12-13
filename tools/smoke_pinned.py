"""The Space on its own pinned stack, CPU, anonymous: the check CI runs after installing requirements.lock.

1. every distribution of requirements.lock is installed at exactly the locked version;
2. the page module (space/app.py, the module app.py serves) imports and loads the layout at the revision config.toml
   pins, from the Hub without a token, the layout's manifest sha256 checked at load. The whole layout is 55 GB, more than
   a hosted runner holds, so the page serves ONE of its timing classes here (the first shape of config.toml, 18 GB with
   the walker tables): the config is read as it is and reduced in memory to that shape; revision, manifest hash, pack
   and every physics setting are the served ones;
3. one small replay goes through the page's own run button (``space.app.run_pipeline`` on ``space.app.compute``): one
   b = 1000 shell of 30 directions on a stored timing class, the tier ladder and the key spread off, the tracker at
   its smallest density;
4. the result is sane: the headline is text, the DWI slice is an image, the finite signal is positive and at most
   the b = 0 signal, and the run's timings are reported.

    JAX_PLATFORMS=cpu python tools/smoke_pinned.py [--lock requirements.lock]
"""
import argparse
import importlib.metadata as md
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def locked(path):
    """{normalised name: version} of the ``name==version`` lines of a pip-compile lock."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)", line)
            if m:
                out[re.sub(r"[-_.]+", "-", m.group(1)).lower()] = m.group(2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default=os.path.join(ROOT, "requirements.lock"))
    a = ap.parse_args()
    t_start = time.perf_counter()
    pins = locked(a.lock)
    assert pins, f"no pins read from {a.lock}"
    wrong = {n: (v, md.version(n)) for n, v in pins.items() if md.version(n) != v}
    assert not wrong, f"installed differs from the lock (locked, installed): {wrong}"
    print(f"{len(pins)} distributions at their locked versions", flush=True)

    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(k, None)                              # anonymous: the layout is public
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, ROOT)
    from space import app as A
    from space import pipeline as P
    import numpy as np

    served = P.config

    def one_class(path=None):
        cfg = served(path)
        keep = next(iter(cfg["shapes"]))
        cfg["shapes"] = {keep: cfg["shapes"][keep]}
        cfg["presets"] = {n: v for n, v in cfg.get("presets", {}).items() if v["shape"] == keep}
        cfg["disco"]["shells"] = [s for s in cfg["disco"]["shells"] if s["shape"] == keep]
        return cfg
    P.config = one_class

    t = time.perf_counter()
    st = A._load()
    assert not st["error"], f"the source did not load: {st['error']}"
    cfg, src = st["cfg"], st["source"]
    print(f"layout at revision {cfg['data']['revision'][:12]} loaded in {time.perf_counter() - t:.1f} s", flush=True)

    S = type(src)
    panel = S.panel(cfg)
    vals = {c.name: c.value for row in panel.rows for c in row}
    physics = [vals[f] for f in panel.fields]
    tc = S.tracking_controls(cfg)
    shape = list(S.shapes_of(cfg))[0]
    off = [False, shape, 1000, 30, 12.0, 24.0, 53.5]          # a shell row that is switched off
    shells = [True, shape, 1000, 30, 12.0, 24.0, 53.5] + off * (A.MAX_SHELLS - 1)
    # a custom protocol; the SNR on at the config's value; the tracker at the control's smallest density; one key; no ladder
    args = (A.CUSTOM, 1, True, cfg["noise"]["snr"], tc["density"][0], tc["max_angle"][2], tc["step"][2], 0, None,
            A.NO_KNOB, A.IDEAL, 1, False, *physics, *shells)
    t = time.perf_counter(); last = None
    for item in A.run_pipeline(A.compute, *args):
        last = item
    run_s = time.perf_counter() - t
    out = dict(zip(A.OUTPUTS, last))
    rs = out["result"]
    assert isinstance(out["headline"], str) and out["headline"].strip(), "no headline"
    assert out["dwi_view"] is not None and hasattr(out["dwi_view"], "size"), "no DWI slice image"
    dwi = np.asarray(rs["A"]["dwi"], dtype=float)
    sig = dwi[np.isfinite(dwi)]
    assert sig.size and sig.min() >= 0 and sig.max() > 0, "the replayed signal is empty or negative"
    print(f"replay through run_pipeline: {run_s:.1f} s; DWI {dwi.shape}, finite signal in [{sig.min():.3g}, {sig.max():.3g}]", flush=True)
    print(out["headline"][:300].replace("\n", " "))
    print(f"smoke total {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
