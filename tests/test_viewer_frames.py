"""The viewer-frames tool (``tools/viewer_frames.py``) on a fake layout: no dataset, no GPU, no network. The fake
holds the real config's shapes, a 40^3 mask, a manifest card with a tiny envelope, and a deterministic ``replay``;
the plan, the run and the manifest are exercised end to end against it.

The assertions mirror the stand-in manifest's format: (a) the manifest's top-level keys, (b) every rotating/fixed
entry's keys and its array's shape and dtype, (c) NaN exactly outside the mask, (d) the frame directions g(a),
(e) an OGSE acquisition outside a tiny fake envelope absent from the npz and listed under ``outside_envelope``,
(f) the PGSE b3094 entry's ``b`` equal to the as-built b of the builder (not the nominal), (g) the classes replayed
in order, the b-tensor class last.
"""
import importlib.util
import os

import numpy as np
import pytest

from space import classes as C
from space import pipeline as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tool():
    spec = importlib.util.spec_from_file_location("viewer_frames_tool", os.path.join(ROOT, "tools", "viewer_frames.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vf = _tool()
CFG = P.config()
SHAPES = CFG["shapes"]
TENSOR_CLASS = vf.tensor_class(SHAPES)

#: the stand-in manifest's top-level keys (schema "disco-viewer-frames/1")
STANDIN_TOP = ["schema", "stand_in", "stand_in_note", "grid", "rotation", "units", "rotating", "fixed", "mask",
               "real_delivery_adds"]
STANDIN_ROT_ENTRY = ["key", "acquisition", "b", "shape", "waveform", "label"]
STANDIN_FIXED_ENTRY = ["key", "acquisition", "b", "shape", "label"]

#: a tiny fake envelope: no slew_max (so slew_limit is null and only the gradient is judged), G_max 0.13 T/m --
#: small enough to push every OGSE acquisition out and two PGSE ones into warnings
ENVELOPE = {"G_max": 0.13, "b_max": None, "B0_max_T": 7.0, "B0_chi_max_T": 1.4e-6, "rho2_over_D_max": 5000.0,
            "bound": "scanner_class", "scanner": "fake-class"}


class _Inner:
    """The stand-in for dmipy-replay's TimeSegmentLayout: just the manifest card."""

    def __init__(self):
        self.manifest = {"source": {"envelope": dict(ENVELOPE), "floor_target": 0.01},
                         "certificate": {"err_max": 1e-3, "floor_term": 5e-4}}


class FakeLayout:
    """A stand-in for :class:`space.sources.disco.Layout`: the real config's shapes, a 40^3 boolean mask, a manifest
    sha256, a layout card, and a deterministic ``replay`` returning right-shaped arrays with NaN outside the mask,
    a floor, a factor and 0.0 seconds. Records the order of the replay calls."""

    def __init__(self):
        self.shapes = SHAPES
        z, y, x = np.meshgrid(*(np.linspace(-1.0, 1.0, 40),) * 3, indexing="ij")
        self.mask = (x * x + y * y + z * z) <= 1.0
        self.manifest_sha256 = "f" * 64
        self.layout = _Inner()
        self.calls = []
        self.released = 0

    def replay(self, meas):
        self.calls.append((str(np.unique(meas.shape)[0]), int(len(meas.bvals))))
        n = int(len(meas.bvals))
        inside = self.mask
        vals = np.exp(-np.asarray(meas.bvals, np.float64) * 1e-3)          # deterministic S/S0 in (0, 1]
        dwi = np.where(inside[..., None], vals[None, None, None, :], np.nan)
        floor = np.where(inside, 0.004, np.nan)
        factor = np.where(inside, 0.8, np.nan)
        return dwi, floor, factor, 0.0

    def release(self):
        self.released += 1


def _plan():
    return vf.plan(SHAPES, dict(ENVELOPE), vf.class_fixed_b(CFG))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    acqs = _plan()
    fake = FakeLayout()
    out = tmp_path_factory.mktemp("frames")
    arrays, seconds = vf.run(fake, acqs, str(out))
    m = vf.manifest(CFG, fake, acqs, seconds, argv=["pytest"], utc="2026-01-01T00:00:00+00:00")
    return acqs, fake, arrays, seconds, m, np.load(str(out / "frames.npz"))


def test_a_manifest_has_the_standin_top_level_keys_and_stand_in_false(built):
    _acqs, _fake, _arrays, _seconds, m, _npz = built
    for k in STANDIN_TOP:
        if k == "stand_in_note":
            assert k not in m
        else:
            assert k in m, k
    assert m["stand_in"] is False
    assert m["schema"] == "disco-viewer-frames/1"
    assert m["rotation"]["axis_phantom"] == "z"
    assert m["envelope"] == ENVELOPE                      # the card's source.envelope verbatim
    assert m["envelope_notes"]["slew_limit_T_m_s"] is None


def test_b_every_entry_has_the_standin_entry_keys_and_its_array_shape_and_dtype(built):
    _acqs, _fake, _arrays, _seconds, m, npz = built
    entries = m["rotating"] + m["fixed"]
    assert entries
    for e in entries:
        required = list(STANDIN_ROT_ENTRY) if e["key"].startswith("rot/") else list(STANDIN_FIXED_ENTRY)
        if e["key"] == "fixed/se/pgse/b3094":
            required = required + ["angle_deg"]
        for k in required:
            assert k in e, (e["key"], k)
        arr = npz[e["key"]]
        assert arr.shape == tuple(e["shape"]), e["key"]
        assert arr.dtype == np.float32, e["key"]
        assert "waveform" in e
        assert isinstance(e["b"], float) and e["b"] > 0 or e["key"] == "fixed/s0"


def test_c_arrays_are_nan_exactly_where_the_mask_is_false(built):
    _acqs, fake, _arrays, _seconds, _m, npz = built
    mask = npz["mask"]
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, fake.mask)
    for key in npz.files:
        if key == "mask":
            continue
        assert np.array_equal(np.isnan(npz[key]), np.broadcast_to(~mask, npz[key].shape)), key
    assert np.isnan(npz["fixed/s0"][~mask]).all()
    assert np.nanmax(npz["fixed/s0"]) == 1.0                       # the normalised b = 0 volume, max 1
    assert np.allclose(npz["fixed/se/pgse/b3094"][mask], 0.004)      # the fake's floor


def test_d_frame_directions_are_g_of_36_angles(built):
    acqs, _fake, _arrays, _seconds, _m, _npz = built
    acq = next(a for a in acqs if a["key"] == "rot/pgse/b1000")
    assert acq["angles_deg"] == [float(a) for a in range(0, 360, 10)]
    dirs = np.asarray(acq["directions"])
    assert dirs.shape == (36, 3)
    assert np.allclose(dirs[0], [1.0, 0.0, 0.0])                    # g(0) = (1, 0, 0)
    assert np.allclose(dirs[9], [0.0, -1.0, 0.0], atol=1e-12)        # g(90) = (0, -1, 0)
    for i, a in enumerate(acq["angles_deg"]):
        assert np.allclose(dirs[i], vf.gradient(a))


def test_e_ogse_outside_the_tiny_envelope_is_absent_and_listed(built):
    acqs, _fake, _arrays, _seconds, m, npz = built
    outside = {e["key"] for e in m["outside_envelope"]}
    ogse = {a["key"] for a in acqs if a["cls"] == "cos-f50-T20"}
    assert ogse and ogse <= outside                               # G_max 0.13 pushes every OGSE out
    for key in ogse:
        assert key not in npz.files
        assert key not in {e["key"] for e in m["rotating"]}
        entry = next(e for e in m["outside_envelope"] if e["key"] == key)
        assert entry["exceeds"] and entry["exceeds"][0]["figure"] == "peak_gradient_T_m"
        assert entry["exceeds"][0]["limit"] == ENVELOPE["G_max"]
        assert entry["slew_limit_T_m_s"] is None
    warnings = {e["key"] for e in m["envelope_warnings"]}
    assert "rot/pgse/b1925" in warnings and "rot/pgse/b3094" in warnings   # non-OGSE: played anyway
    assert "rot/pgse/b1925" in npz.files and "rot/pgse/b3094" in npz.files


def test_f_pgse_b3094_entry_b_is_the_asbuilt_b_not_the_nominal(built):
    _acqs, _fake, _arrays, _seconds, m, _npz = built
    entry = next(e for e in m["rotating"] if e["key"] == "rot/pgse/b3094")
    own = [float(s["b"]) for s in CFG["disco"]["shells"] if s["shape"] == "d7.6-D45.9" and float(s["b"]) > 0]
    assert own == [3091.0]                                          # the class fixes its own b
    seq = C.play(SHAPES["d7.6-D45.9"], [3091.0 * 1e6], [[1.0, 0.0, 0.0]])
    b_built = float(seq.b()[0]) / 1e6
    assert abs(entry["b"] - b_built) / b_built < 1e-6               # the manifest states what was played
    assert abs(entry["b"] - 3094.0) / 3094.0 > 1e-4                 # not the nominal


def test_g_classes_replayed_in_order_tensor_last(built):
    _acqs, fake, _arrays, _seconds, _m, _npz = built
    classes = [c for c, _n in fake.calls]
    assert classes == ["d10.2-D16.7", "d7.6-D45.9", TENSOR_CLASS]   # the OGSE class is entirely outside
    assert C.kind(SHAPES[classes[-1]]) == "tensor"
    assert fake.released == len(fake.calls)                         # release() after each class
    rows = {c: n for c, n in fake.calls}
    assert rows["d10.2-D16.7"] == 1 + 36 + 36                       # b = 0 row first, then the two shells
    assert rows["d7.6-D45.9"] == 1 + 36
    assert rows[TENSOR_CLASS] == 1 + 36 * 3 + 3                     # b = 0, three planar shells, three spherical
