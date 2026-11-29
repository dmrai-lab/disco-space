"""The DiSCo phantom's "viewer frames": 40x40x40 volumes of S/S0 for a rotating gradient, replayed from the stored
time-segment layout (demo mode) class by class.

    python tools/viewer_frames.py --out DIR [--layout PATH_OR_NONE] [--only CLASS]...
    python tools/viewer_frames.py --dry-plan

Output, in exactly the stand-in's format (schema ``disco-viewer-frames/1``): ``frames.npz`` (float32 arrays, index
order [z, y, x], NaN exactly where the walker ``mask`` is False, plus the bool arrays ``mask`` -- the voxels that hold
walkers, ``M0 > 0`` -- and ``roi_mask`` -- the published DiSCo mask -- and the float32 walker-count array
``fixed/walkers_per_voxel``, 0 where a voxel holds none) and ``manifest.json``.

The rotation is about the phantom grid's z axis: frame a is the replay of the unrotated phantom with the gradient
``g(a) = (cos a, -sin a, 0)``, ``a = 0, 10, ..., 350`` degrees. Every acquisition's manifest entry carries the b the
as-built waveform actually has (the ScannerSequence's own ``.b()``), never the nominal: the amplitude is set so the
computed b is the asked value where the class leaves the amplitude free, and a class the config's DiSCo table pins
to one shell (``d7.6-D45.9``, shell b = 3091) is played as it is and labelled with its own b. The array KEYS keep
the nominal shell names. An OGSE acquisition whose peak gradient or slew exceeds the card's stated maximum is not
played: it is listed under ``outside_envelope`` with the figure and the limit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from space import classes as C            # noqa: E402
from space import pipeline as P           # noqa: E402
from space import tensor as T             # noqa: E402
from space.sources.disco import Layout, VOXEL_M   # noqa: E402

SCHEMA = "disco-viewer-frames/1"
ANGLES_DEG = [float(a) for a in np.arange(36) * 10.0]
NOMINAL_BS = (1000.0, 1925.0, 3094.0)
PGSE_CLASS = "d10.2-D16.7"          # DiSCo's delta 10.2 / Delta 16.7 ms: shells b = 1000, 1925
PGSE_CLASS_B3094 = "d7.6-D45.9"     # DiSCo's delta 7.6 / Delta 45.9 ms: the class fixes its own shell b = 3091
OGSE_CLASS = "cos-f50-T20"          # cosine OGSE 50 Hz, one 20 ms period each side of the 180
SE_KEY = "fixed/se/pgse/b3094"                                  # absent from the npz and from fixed: not_available
SPLIT_HALF_FLOOR_KEY = "fixed/split_half_floor/pgse/b3094"
WALKERS_KEY = "fixed/walkers_per_voxel"

#: the published DiSCo mask, quoted from this repository's data/SOURCE.md verbatim
DISCO_MASK_FILE = "data/DiSCo_mask.nii.gz"
SOURCE_MD_PROVENANCE = (
    "From the Diffusion-Simulated Connectivity (DiSCo) dataset, Rafael-Patino J., Girard G., Truffet R., Pizzolato M.,\n"
    "Caruyer E., Thiran J.-P., \"The Diffusion-Simulated Connectivity (DiSCo) dataset\", Data in Brief 38 (2021) 107429,\n"
    "https://doi.org/10.1016/j.dib.2021.107429; data on Mendeley Data, https://doi.org/10.17632/fgf86jdfg6.1 "
    "(files checked by sha256 against the published release). Licence CC BY 4.0."
)
SOURCE_MD_MASK_ROW = "| `DiSCo_mask.nii.gz` | the 40³ mask of the phantom's voxels (the tracking domain) |"

STANDIN_UNITS = {"signal": "S/S0, dimensionless", "b": "s/mm^2", "se": "standard error of S/S0", "s0": "arbitrary, max 1"}
STANDIN_CONVENTION = ("frame a is the replay of the unrotated phantom with the gradient R^T(angle) x_lab; "
                      "the page rotates the volume by +angle about the axis to show the lab view")
PLANAR_NOTE = ("a planar frame depends on the in-plane orientation of its two waveforms; the series has period 360 degrees. "
               "in_plane_axes gives, per row, the unit axes of the first and of the second in-plane waveform")
STANDIN_MASK = {"key": "mask", "meaning": "True where the voxel holds walkers; signal keys are NaN elsewhere"}
STANDIN_ROI_MASK = {
    "key": "roi_mask",
    "meaning": "True where the voxel is inside the published DiSCo mask (the phantom's tracking domain)",
    "source": {"file": DISCO_MASK_FILE,
               "data/SOURCE.md": SOURCE_MD_PROVENANCE,
               "data/SOURCE.md, file table": SOURCE_MD_MASK_ROW},
}
STANDIN_ADDS = ["per acquisition: waveform (delta, Delta, G, b-tensor eigenvalues, TE, OGSE frequency)",
                "pack: public name and revision",
                "engine: public name and version",
                "walkers per voxel",
                "envelope: the card's limits as data (G_max, slew, TE max, refocusing pulses, error statements), verbatim wording",
                "made_by: command and date"]


# ---- the plan: pure, no data ------------------------------------------------------------------------------------

def gradient(a_deg):
    """``g(a) = (cos a, -sin a, 0)``: the lab x axis turned back by ``a`` about the phantom's z axis (the third grid
    axis), in the phantom frame; components [x, y, z]."""
    a = np.radians(float(a_deg))
    return np.array([np.cos(a), -np.sin(a), 0.0])


def directions():
    """The 36 rotating directions ``g(a)``, ``a = 0, 10, ..., 350`` degrees."""
    return np.stack([gradient(a) for a in ANGLES_DEG])


def tensor_class(shapes):
    """The config's one b-tensor timing class."""
    names = [n for n, sh in shapes.items() if C.kind(sh) == "tensor"]
    if len(names) != 1:
        raise ValueError(f"the config needs exactly one b-tensor class, got {names}")
    return names[0]


def class_fixed_b(cfg):
    """``{class: its own b}``: a timing class the config's DiSCo table pins to exactly one non-zero shell fixes its
    b (play the class as it is); the others leave the amplitude free."""
    own = {}
    for name in cfg["shapes"]:
        bs = [float(s["b"]) for s in cfg["disco"]["shells"] if s["shape"] == name and float(s["b"]) > 0]
        if len(bs) == 1:
            own[name] = bs[0]
    return own


def build_sequence(shapes, cls, encoding, b_mm2, dirs):
    """The acquisition's rows as a ScannerSequence, built with the public builders: the class's waveform at the
    amplitude ``b_mm2`` (s/mm^2) needs along each row's direction (a b-tensor class: its level matrix of
    ``encoding`` about each row's axis)."""
    sh = shapes[cls]
    dirs = np.asarray(dirs, np.float64).reshape(-1, 3)
    b = np.full(len(dirs), float(b_mm2), np.float64)
    if C.kind(sh) == "tensor":
        return T._sequence(C.tensor_rows(sh, [encoding] * len(dirs), b, dirs))
    return C.play(sh, b * 1e6, dirs)


def _solve_b(shapes, cls, encoding, b_target, dirs):
    """The b argument (s/mm^2) whose as-built b -- the ScannerSequence's own ``.b()`` -- is ``b_target``: the
    amplitude is set so the computed b is the asked value where the class leaves the amplitude free."""
    b_arg = float(b_target)
    best = None
    for _ in range(16):
        seq = build_sequence(shapes, cls, encoding, b_arg, dirs)
        got = float(seq.b()[0]) / 1e6
        rel = abs(got / b_target - 1.0) if b_target else 0.0
        if best is None or rel < best[0]:
            best = (rel, b_arg, seq)
        if rel < 1e-7:
            break
        if got > 0:
            b_arg *= b_target / got
    return best[1], best[2]


def _waveform_facts(shapes, cls, encoding, b_play, dirs, solve):
    """The waveform facts of one acquisition: delta / Delta / TE, the peak gradient and the max slew of the built
    waveform (T/m, T/m/s, from its G and dt), the b the as-built waveform actually has (the ScannerSequence's own
    ``.b()``), its b-tensor eigenvalues, and the OGSE frequency when the class is an OGSE."""
    sh = shapes[cls]
    if solve and b_play > 0:
        _b_arg, seq = _solve_b(shapes, cls, encoding, b_play, dirs)
    else:
        seq = build_sequence(shapes, cls, encoding, float(b_play), dirs)
    G = np.asarray(seq.G, np.float64)
    peak = float(np.abs(G).max()) if G.size else 0.0
    slew = float(np.abs(np.diff(G, axis=1)).max() / seq.dt) if G.shape[1] > 1 else 0.0
    ev = [float(x) for x in np.linalg.eigvalsh(np.asarray(seq.btensor(), np.float64)[0]) / 1e6]
    return dict(
        kind=C.kind(sh), encoding=encoding,
        delta_s=float(sh["delta"]), Delta_s=float(sh["Delta"]), TE_s=float(sh["TE"]),
        peak_gradient_T_m=peak, max_slew_T_m_s=slew,
        b_s_mm2=float(seq.b()[0]) / 1e6, b_tensor_eigenvalues_s_mm2=ev,
        ogse_frequency_hz=(float(sh["frequency"]) if C.kind(sh) == "ogse" else None),
        n_rows=int(len(np.asarray(dirs, np.float64).reshape(-1, 3))),
        b_play_s_mm2=float(b_play),
    )


def _envelope_decision(facts, envelope):
    """The envelope decision for one acquisition. Rule 2: an OGSE acquisition whose peak gradient or slew exceeds
    the card's stated maximum is NOT played (``outside_envelope``); inside, it is played. The card's envelope states
    no slew limit unless it carries ``slew_max``: then ``slew_limit_T_m_s`` is null and only the peak gradient is
    judged. A non-OGSE acquisition that exceeds is still played (the specification restricts only OGSE) and is
    recorded as a warning."""
    g_max = envelope.get("G_max")
    slew_limit = envelope.get("slew_max")
    exceeds = []
    if g_max is not None and facts["peak_gradient_T_m"] > float(g_max) * (1 + 1e-6):
        exceeds.append({"figure": "peak_gradient_T_m", "value": facts["peak_gradient_T_m"], "limit": float(g_max)})
    if slew_limit is not None and facts["max_slew_T_m_s"] > float(slew_limit) * (1 + 1e-6):
        exceeds.append({"figure": "max_slew_T_m_s", "value": facts["max_slew_T_m_s"], "limit": float(slew_limit)})
    ogse = facts["kind"] == "ogse"
    return dict(
        G_max_T_m=(float(g_max) if g_max is not None else None),
        slew_limit_T_m_s=(float(slew_limit) if slew_limit is not None else None),
        exceeds=exceeds,
        decision=("outside_envelope" if exceeds and ogse else "play"),
        warning=bool(exceeds and not ogse),
    )


def plan(shapes, envelope, class_b=None):
    """The plan: the acquisitions of the lead's table, each with its key, class, encoding, asked b, the 36
    directions (or none for fixed entries), and the waveform facts computed with the public builders, plus the
    envelope decision. Pure: no layout, no data."""
    class_b = dict(class_b or {})
    tc = tensor_class(shapes)
    dirs = directions()
    acqs = []

    def add(key, cls, encoding, asked, acquisition, label, rotating, dir_rows, source=None, angle_deg=None):
        sh = shapes[cls]
        fixed = class_b.get(cls)
        fixed_by_class = (fixed is not None and C.kind(sh) != "tensor" and abs(float(fixed) - float(asked)) > 1e-9)
        b_play = float(fixed) if fixed_by_class else float(asked)
        fact_dirs = dir_rows if dir_rows is not None else [[0.0, 0.0, 1.0]]
        facts = _waveform_facts(shapes, cls, encoding, b_play, fact_dirs, solve=not fixed_by_class)
        facts["envelope"] = _envelope_decision(facts, envelope)
        if encoding == "PTE":                              # the two in-plane unit axes of each row, as the builder made them
            frames = [T.frame(d) for d in np.asarray(fact_dirs, np.float64).reshape(-1, 3)]
            facts["in_plane_axes"] = [[[float(x) for x in R[:, 1]], [float(x) for x in R[:, 2]]] for R in frames]
            facts["in_plane_note"] = PLANAR_NOTE
        acqs.append(dict(
            key=key, cls=cls, encoding=encoding, acquisition=acquisition, label=label,
            asked_b_s_mm2=float(asked), b_play_s_mm2=b_play, fixed_by_class=fixed_by_class,
            rotating=rotating, source=source, angle_deg=angle_deg,
            angles_deg=(list(ANGLES_DEG) if rotating else None),
            directions=(np.asarray(dir_rows, np.float64) if dir_rows is not None else None),
            n_rows=(0 if source == "s0" else int(len(np.asarray(fact_dirs, np.float64).reshape(-1, 3)))),
            waveform=facts, b=facts["b_s_mm2"],
        ))

    for b in NOMINAL_BS:                                    # rot/pgse: d10.2-D16.7 at 1000, 1925; d7.6-D45.9 at 3094
        cls = PGSE_CLASS_B3094 if b == 3094.0 else PGSE_CLASS
        add(f"rot/pgse/b{int(b)}", cls, None, b, "pgse", "PGSE, linear", True, dirs)
    for b in NOMINAL_BS:                                    # rot/ogse on the cosine class
        add(f"rot/ogse/b{int(b)}", OGSE_CLASS, None, b, "ogse", "OGSE, linear", True, dirs)
    for b in NOMINAL_BS:                                    # rot/planar: the b-tensor class, plane normal g(a)
        add(f"rot/planar/b{int(b)}", tc, "PTE", b, "planar", "planar b-tensor", True, dirs)
    for b in NOMINAL_BS:                                    # fixed/spherical: the b-tensor class, no direction
        add(f"fixed/spherical/b{int(b)}", tc, "STE", b, "spherical", "spherical b-tensor", False, [gradient(0.0)])
    add("fixed/s0", PGSE_CLASS, None, 0.0, "s0", "b = 0", False, [[0.0, 0.0, 1.0]], source="s0")
    b3094 = next(a for a in acqs if a["key"] == "rot/pgse/b3094")
    shf = dict(b3094)
    shf.update(key=SPLIT_HALF_FLOOR_KEY, acquisition="pgse", label="split-half floor, PGSE b = 3094, 0 degrees",
               source="split_half_floor", angle_deg=0.0, rotating=False, n_rows=0, angles_deg=None, directions=None)
    shf["waveform"] = dict(b3094["waveform"])
    acqs.append(shf)
    return acqs


def class_order(acquisitions, shapes):
    """The replay order: one class at a time in the plan's order, the b-tensor class LAST."""
    names = []
    for a in acquisitions:
        if a["n_rows"] > 0 and a["waveform"]["envelope"]["decision"] == "play" and a["cls"] not in names:
            names.append(a["cls"])
    tensor = [n for n in names if C.kind(shapes[n]) == "tensor"]
    return [n for n in names if n not in tensor] + tensor


# ---- the run -----------------------------------------------------------------------------------------------------

def _measurements(shapes, cls, rows):
    """The Measurements of one class's replay: one b = 0 row first, then the rows ``(b, direction, encoding)``."""
    sh = shapes[cls]
    n = len(rows) + 1
    bvals = np.array([0.0] + [float(r[0]) for r in rows], np.float64)
    dirs = np.array([[0.0, 0.0, 1.0]] + [np.asarray(r[1], np.float64) for r in rows], np.float64)
    shape = np.array([cls] * n)
    delta = np.full(n, float(sh["delta"]))
    Delta = np.full(n, float(sh["Delta"]))
    TE = np.full(n, float(sh["TE"]))
    enc = None
    if C.kind(sh) == "tensor":
        enc = np.array(["b0"] + [r[2] for r in rows])
    return P.Measurements(bvals, dirs, shape, delta, Delta, TE, enc)


def _masked_f32(arr, mask):
    """The array as float32, NaN exactly where the mask is False."""
    return np.where(mask, np.asarray(arr, np.float64), np.nan).astype(np.float32)


def run(layout, acquisitions, out_dir=None, walkers=None):
    """Replay the plan ONE CLASS AT A TIME (the b-tensor class last): build the class's Measurements (one b = 0 row
    first, then the rows), call ``layout.replay(meas)``, and after each class write the partial npz to disk (so a
    memory failure on the last class loses nothing) and call ``layout.release()``. Returns ``(arrays, seconds)``:
    the npz arrays (the bool ``mask`` -- the voxels that hold walkers, ``M0 > 0`` --, the bool ``roi_mask`` -- the
    published DiSCo mask ``layout.mask`` --, ``fixed/walkers_per_voxel`` the float32 per-voxel walker count when the
    layout exposes the columns, plus every played acquisition's S/S0, ``fixed/s0`` the normalised b = 0 volume, and
    ``fixed/split_half_floor/pgse/b3094`` the per-voxel split-half floor of the PGSE b3094 class replay) and the
    per-acquisition seconds."""
    shapes = layout.shapes
    mask = np.asarray(layout.M0) > 0                      # the voxels that hold walkers: the signal's mask
    arrays = {"mask": mask, "roi_mask": np.asarray(layout.mask, bool)}
    if walkers is None:
        walkers = walkers_per_voxel(layout)
    if walkers is not None:
        arrays[WALKERS_KEY] = np.asarray(walkers[1], np.float64).astype(np.float32)   # 0 where a voxel holds none
    seconds = {}
    played = [a for a in acquisitions if a["waveform"]["envelope"]["decision"] == "play"]
    classes = class_order(played, shapes)
    if not classes:
        raise ValueError("no acquisition is inside the envelope: nothing to replay")
    npz = os.path.join(out_dir, "frames.npz") if out_dir else None
    if npz:
        os.makedirs(out_dir, exist_ok=True)
    for cls in classes:
        acqs = [a for a in played if a["cls"] == cls and a["n_rows"] > 0 and a["source"] is None]
        rows = []
        for a in acqs:
            for d in np.asarray(a["directions"], np.float64):
                rows.append((a["b_play_s_mm2"], d, a["encoding"]))
        meas = _measurements(shapes, cls, rows)
        dwi, floor, factor, secs = layout.replay(meas)
        i = 1
        for a in acqs:
            n = a["n_rows"]
            block = np.asarray(dwi)[..., i:i + n]
            arr = np.moveaxis(block, -1, 0) if a["rotating"] else block[..., 0]
            arrays[a["key"]] = _masked_f32(arr, mask)
            seconds[a["key"]] = float(secs)
            i += n
        if any(a["source"] == "split_half_floor" and a["cls"] == cls for a in played):
            arrays[SPLIT_HALF_FLOOR_KEY] = _masked_f32(floor, mask)
            seconds[SPLIT_HALF_FLOOR_KEY] = float(secs)
        if "fixed/s0" not in arrays:
            s0 = np.asarray(factor, np.float64)
            arrays["fixed/s0"] = _masked_f32(s0 / np.nanmax(s0), mask)     # the normalised b = 0 volume, max 1
            seconds["fixed/s0"] = float(secs)
        if npz:
            np.savez_compressed(npz, **arrays)
        layout.release()
    return arrays, seconds


# ---- the manifest ------------------------------------------------------------------------------------------------

def walkers_per_voxel(layout):
    """The per-voxel walker count from the layout's own rows: the rows of positive weight per voxel (the walk's two
    split halves per voxel), read from the layout's ``w`` and ``tiles`` columns. Returns ``(summary, counts)``: the
    summary dict and the per-voxel count array (the grid's shape, 0 where a voxel holds none). None when the layout
    passed in does not expose them (its ``weights`` are per-voxel signal-weight sums, not counts)."""
    inner = getattr(layout, "layout", None)
    if inner is None:
        return None
    try:
        w = inner._column("w")                                # (n_tiles, tile): one weight per row, 0 where a tile is padded
        tiles = np.asarray(inner._column("tiles"))            # (n_tiles,): 2 * voxel + half
        grid = tuple(int(x) for x in np.asarray(layout.mask).shape)
        n_vox = int(np.prod(grid))
        if tiles.ndim != 1 or int(tiles.max()) >= 2 * n_vox:
            return None
        rows = np.zeros(len(tiles), np.int64)
        for i in range(0, len(tiles), 1 << 17):               # a chunk of tiles at a time: the column is several GB
            rows[i:i + (1 << 17)] = (np.asarray(w[i:i + (1 << 17)]) > 0).sum(1)
        cnt = np.bincount(tiles, weights=rows, minlength=2 * n_vox).reshape(n_vox, 2).sum(1)
        counts = cnt.reshape(grid).astype(np.int64)
        seeded = cnt[cnt > 0]
        summary = {"total": int(cnt.sum()), "voxels_with_walkers": int(seeded.size), "per_voxel_min": int(seeded.min()),
                   "per_voxel_median": float(np.median(seeded)), "per_voxel_max": int(seeded.max()),
                   "how": "rows of positive weight per voxel (the walk's two split halves of a voxel together), counted from the "
                          "layout's w and tiles columns; the statistics are over the voxels that hold walkers"}
        return summary, counts
    except (AttributeError, KeyError, OSError, ValueError, IndexError):
        return None


def engine_versions():
    """The engine: the package names and versions (importlib.metadata) the frames are built with."""
    out = {}
    for name in ("numpy", "dmipy-replay", "dmipy-analytic", "jax"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def _outside_entry(a):
    dec = a["waveform"]["envelope"]
    return _jsonable({
        "key": a["key"], "class": a["cls"], "encoding": a["encoding"], "asked_b_s_mm2": a["asked_b_s_mm2"],
        "b_s_mm2": a["b"], "peak_gradient_T_m": a["waveform"]["peak_gradient_T_m"],
        "max_slew_T_m_s": a["waveform"]["max_slew_T_m_s"],
        "G_max_T_m": dec["G_max_T_m"], "slew_limit_T_m_s": dec["slew_limit_T_m_s"],
        "exceeds": dec["exceeds"], "decision": "not played: beyond the card's envelope",
    })


def manifest(cfg, layout, acquisitions, seconds=None, argv=None, utc=None, walkers=None):
    """The manifest: the stand-in's keys (``stand_in`` False, no ``stand_in_note``) plus the real delivery's adds --
    per acquisition ``waveform`` (with the true as-built ``b`` at entry level), ``pack``, ``engine``,
    ``walkers_per_voxel`` (or ``not_available``), ``envelope`` (the card's ``source.envelope`` verbatim),
    ``outside_envelope``, ``envelope_warnings``, ``not_available`` (the se key and, when the layout exposes no
    columns, the walker count), ``split_half_floor_meaning``, ``made_by``, the bool ``mask`` (the voxels that hold
    walkers) and ``roi_mask`` (the published DiSCo mask) entries, and the rotation's ``axis_phantom`` = "z"."""
    shapes = cfg["shapes"]
    mask = np.asarray(layout.mask)
    grid = [int(x) for x in mask.shape]
    card = layout.layout.manifest
    env = card["source"]["envelope"]
    d = cfg["data"]
    slew_limit = env.get("slew_max")
    if slew_limit is None:
        slew_note = ("the card's envelope states no slew limit (no slew_max in source.envelope): slew_limit is null "
                     "and the envelope decisions judge the peak gradient only")
    else:
        slew_note = "the card's envelope states a slew limit: both the peak gradient and the slew are judged"

    rotating, fixed = [], []
    for a in acquisitions:
        if a["waveform"]["envelope"]["decision"] != "play":
            continue
        shape = [a["n_rows"]] + grid if a["rotating"] else grid
        entry = {"key": a["key"], "acquisition": a["acquisition"], "b": float(a["b"])}
        if a["source"] == "split_half_floor":
            entry["angle_deg"] = 0.0
        entry["shape"] = shape
        entry["waveform"] = _jsonable(a["waveform"])
        entry["label"] = a["label"]
        (rotating if a["rotating"] else fixed).append(entry)

    outside = [_outside_entry(a) for a in acquisitions if a["waveform"]["envelope"]["decision"] == "outside_envelope"]
    warnings = [_outside_entry(a) for a in acquisitions if a["waveform"]["envelope"]["warning"]]
    for w in warnings:
        w["decision"] = "played: the specification restricts only OGSE acquisitions"

    not_available = [{"what": SE_KEY, "reason": "the card states no per-voxel standard error"}]
    if walkers is None:
        walkers = walkers_per_voxel(layout)
    if walkers is None:
        not_available.append({"what": "walkers_per_voxel",
                              "reason": "the layout passed in exposes no per-voxel walker count through the columns this "
                                        "script reads (its weights are per-voxel signal-weight sums over the two split "
                                        "halves, not counts); no substitute is invented"})
    else:
        fixed.append({"key": WALKERS_KEY, "acquisition": "walkers", "b": 0, "shape": grid,
                      "label": "walkers per voxel"})

    split_half_floor_meaning = (
        f"{SPLIT_HALF_FLOOR_KEY} is the per-voxel split-half floor the layout's own reader returns with every image: "
        "dmipy-replay's time-segment reader computes, per voxel, floor = 0.5 * max over the measurements of that class's "
        "replay of |S_a - S_b|, where S_a and S_b are the voxel's signal from its two half-walks (the two split halves of "
        "the stored walk; a voxel's rows alternate between its two split halves; the per-voxel weight sums are "
        "(n_vox, 2)) -- half the absolute difference of the voxel's signal from its two half-walks, the maximum over the "
        "measurements of that class's replay. It is not a standard error: it is the disagreement of the two half-walks of "
        "the finite walker set, the per-voxel statement about noise from the finite number of walkers. Card: dataset "
        f"{d['repo']}, layout {d['layout']}, revision {d['revision']}, manifest sha256 {layout.manifest_sha256}."
    )

    m = {
        "schema": SCHEMA,
        "stand_in": False,
        "grid": {"shape": grid, "index_order": "[z, y, x]", "voxel_um": VOXEL_M * 1e6, "frame": "phantom"},
        "rotation": {"axis_phantom": "z", "angles_deg": list(ANGLES_DEG), "gradient_lab": "x",
                     "convention": STANDIN_CONVENTION},
        "units": dict(STANDIN_UNITS),
        "rotating": rotating,
        "fixed": fixed,
        "mask": dict(STANDIN_MASK),
        "roi_mask": dict(STANDIN_ROI_MASK),
        "real_delivery_adds": list(STANDIN_ADDS),
        "pack": {"dataset_repo": d["repo"], "layout": d["layout"], "revision": d["revision"],
                 "manifest_sha256": layout.manifest_sha256},
        "engine": engine_versions(),
        "envelope": _jsonable(env),
        "envelope_notes": {"slew_limit_T_m_s": (float(slew_limit) if slew_limit is not None else None), "note": slew_note},
        "outside_envelope": outside,
        "envelope_warnings": warnings,
        "not_available": not_available,
        "split_half_floor_meaning": split_half_floor_meaning,
        "planar_note": PLANAR_NOTE,
        "made_by": {"command_line": " ".join(sys.argv if argv is None else argv),
                    "utc": utc or datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    if walkers is not None:
        m["walkers_per_voxel"] = walkers[0]
    if seconds:
        m["replay_seconds"] = {k: float(v) for k, v in seconds.items()}
    return m


# ---- the card, the dry plan, main --------------------------------------------------------------------------------

def load_card(cfg, layout_arg=None):
    """The layout's manifest card alone -- ``manifest.json`` and nothing else, never the layout's data columns -- at
    the pinned revision: read from a local directory when one is given (the argument, or ``DISCO_LAYOUT``), else the
    single file fetched from the dataset repo at ``[data] revision``. Its sha256 is checked against
    ``[data] manifest_sha256``."""
    from dmipy_replay.replay.time_segments import MANIFEST
    d = cfg["data"]
    path = layout_arg if layout_arg not in (None, "none", "None") else os.environ.get("DISCO_LAYOUT")
    if path and os.path.isdir(path):
        with open(os.path.join(path, MANIFEST), "rb") as f:
            raw = f.read()
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(d["repo"], f"{d['layout']}/{MANIFEST}", repo_type="dataset", revision=d["revision"])
        with open(p, "rb") as f:
            raw = f.read()
    got = hashlib.sha256(raw).hexdigest()
    want = d.get("manifest_sha256")
    if want and got != want:
        raise ValueError(f"the card read has manifest sha256 {got[:12]}, the config pins {want[:12]}")
    return json.loads(raw.decode("utf-8")), got


def dry_plan(cfg, envelope, acquisitions):
    """The dry plan as JSON-able data: every acquisition with its key, class, as-built b, peak gradient, slew and
    envelope decision, plus the outside/warning lists and the replay order. No layout data is loaded."""
    shapes = cfg["shapes"]
    slew_limit = envelope.get("slew_max")
    out_acqs = []
    for a in acquisitions:
        f = a["waveform"]
        out_acqs.append(_jsonable({
            "key": a["key"], "class": a["cls"], "encoding": a["encoding"], "rotating": a["rotating"],
            "asked_b_s_mm2": a["asked_b_s_mm2"], "b_play_s_mm2": a["b_play_s_mm2"], "b_s_mm2": a["b"],
            "n_rows": a["n_rows"], "angles_deg": a["angles_deg"], "source": a["source"],
            "delta_s": f["delta_s"], "Delta_s": f["Delta_s"], "TE_s": f["TE_s"],
            "peak_gradient_T_m": f["peak_gradient_T_m"], "max_slew_T_m_s": f["max_slew_T_m_s"],
            "b_tensor_eigenvalues_s_mm2": f["b_tensor_eigenvalues_s_mm2"],
            "ogse_frequency_hz": f["ogse_frequency_hz"],
            "envelope": f["envelope"],
        }))
    return {
        "schema": SCHEMA, "dry_plan": True,
        "note": ("the plan and the envelope decisions only; no layout data is loaded (the manifest card alone is read, "
                 "sha256-checked against [data] manifest_sha256)"),
        "envelope": _jsonable(envelope),
        "slew_limit_T_m_s": (float(slew_limit) if slew_limit is not None else None),
        "slew_note": ("the card's envelope states no slew limit: slew_limit is null and the decisions judge the peak "
                      "gradient only" if slew_limit is None else
                      "the card's envelope states a slew limit: both the peak gradient and the slew are judged"),
        "classes_in_replay_order": class_order([a for a in acquisitions if a["n_rows"] > 0], shapes),
        "acquisitions": out_acqs,
        "not_available": [{"what": SE_KEY, "reason": "the card states no per-voxel standard error"}],
        "outside_envelope": [_outside_entry(a) for a in acquisitions
                             if a["waveform"]["envelope"]["decision"] == "outside_envelope"],
        "envelope_warnings": [_outside_entry(a) for a in acquisitions if a["waveform"]["envelope"]["warning"]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="the DiSCo phantom's viewer frames (rotating-gradient S/S0 volumes) "
                                             "from the stored time-segment layout")
    ap.add_argument("--out", default="viewer-frames", help="directory for frames.npz and manifest.json")
    ap.add_argument("--layout", default=None,
                    help="local layout directory, or 'none' for the dataset's pinned revision (default: DISCO_LAYOUT, "
                         "else the pinned revision)")
    ap.add_argument("--only", action="append", default=[], metavar="CLASS",
                    help="run only the acquisitions on this timing class (repeatable)")
    ap.add_argument("--dry-plan", action="store_true",
                    help="print the plan and the envelope decisions as JSON and exit without loading any data")
    args = ap.parse_args(argv)

    cfg = P.config()
    shapes = cfg["shapes"]
    card, _sha = load_card(cfg, args.layout)
    envelope = card["source"]["envelope"]
    acquisitions = plan(shapes, envelope, class_fixed_b(cfg))
    if args.only:
        wanted = set(args.only)
        acquisitions = [a for a in acquisitions if a["source"] == "s0" or a["cls"] in wanted]
    if args.dry_plan:
        json.dump(dry_plan(cfg, envelope, acquisitions), sys.stdout, indent=1)
        sys.stdout.write("\n")
        return 0

    played = [a for a in acquisitions if a["waveform"]["envelope"]["decision"] == "play"]
    run_classes = set(class_order([a for a in played if a["n_rows"] > 0], shapes))
    acquisitions = [a for a in acquisitions
                    if a["source"] == "s0" or a["cls"] in run_classes
                    or a["waveform"]["envelope"]["decision"] == "outside_envelope"]
    local = None if args.layout in (None, "none", "None") else args.layout
    # the layout opens (and downloads) one partition per class of the config: open only the classes this run plays
    cfg = dict(cfg, shapes={name: sh for name, sh in shapes.items() if name in run_classes})
    layout = Layout.load(cfg, local=local)
    walkers = walkers_per_voxel(layout)                       # read once: the w column is several GB
    arrays, seconds = run(layout, acquisitions, out_dir=args.out, walkers=walkers)
    m = manifest(cfg, layout, acquisitions, seconds, argv=sys.argv if argv is None else argv, walkers=walkers)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print(f"wrote {os.path.join(args.out, 'frames.npz')} ({len(arrays)} arrays) and manifest.json", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
