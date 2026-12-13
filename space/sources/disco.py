"""The DiSCo source: the DiSCo phantom's 40^3 grid replayed from its stored walk, tracked from the sixteen regions
and scored against the dataset's strand-count and cross-sectional-area matrices (CC BY 4.0, ``data/SOURCE.md``).

Two sources replay the same walk. :class:`Layout` (demo mode) is dmipy-replay's time-segment layout: the DiSCo walk
contracted once per stored waveform ("class"), so a protocol on those classes at any b-values, directions,
tissue and field is an elementwise kernel on device-resident rows, in seconds. :class:`Columns` (full mode) is the
columnar replay pack itself, read once per run for any pulse timing, in minutes. Both are a :class:`Disco`: the
page's texts, the tissue panel of the white-matter catalogue, the regions, the ground truth and the GPU budget.
"""
from __future__ import annotations

import functools
import os
import time

import numpy as np

from .. import pipeline as P
from .. import tensor as T

N_REGIONS = 16
VOXEL_M = 25e-6                                          # DiSCo's voxel; the strands' coordinate unit
B0_MODES = {"along z (the strands' frame)": P.B0_ALONG_Z, "transverse (x): 90° from z, as in a biplanar magnet like the Swoop": P.B0_TRANSVERSE}
#: the scanner axes the phantom can be moved along from isocentre (the strands' frame is the scanner's: R, A, S)
OFFSET_AXES = {"R-L (x)": (1.0, 0.0, 0.0), "A-P (y)": (0.0, 1.0, 0.0), "S-I (z)": (0.0, 0.0, 1.0)}
FREE_B0 = "free (polar and azimuth angles below)"
DISCO_364 = "DiSCo 364"


def disco_protocol(cfg):
    """DiSCo's own 364-measurement protocol (its gradient table, its per-shell timing classes from ``[disco]``) as
    a Protocol with every row's own direction and b-value: the acquisition the reference volumes were replayed with.
    Returns it and the table rows in the protocol's order (the reference volumes follow the table's)."""
    bv = np.loadtxt(os.path.join(P.DATA_DIR, "DiSCo_gradients.bvals")).ravel()
    dirs = np.loadtxt(os.path.join(P.DATA_DIR, "DiSCo_gradients_dipy.bvecs"))
    if dirs.shape[0] == 3:
        dirs = dirs.T
    shells = cfg["disco"]["shells"]                                     # [{b, shape}] in the table's row order
    centres = np.array([s["b"] for s in shells])
    which = np.argmin(np.abs(bv[:, None] - centres[None, :]), axis=1)
    return P.protocol_from_rows(bv, dirs, which, lambda k, rows: P.Shell(shells[k]["shape"], float(np.round(bv[rows].mean())), int(len(rows))),
                                name=DISCO_364)


def pools(cfg):
    """The seeded pools the panel offers T2 and T1 for."""
    return tuple(cfg["physics"]["pools"])


def physics_fields(cfg):
    """The panel's inputs, in the run signature's order."""
    q = pools(cfg)
    return ("on", "field_T", "b0_mode", "theta", "phi", *[f"T2_{p}" for p in q], *[f"T1_{p}" for p in q],
            "rho2", "chi_iso", "chi_aniso", "relaxation", "contact", "field", "offset_cm", "offset_axis")


def tissue_numbers(cfg):
    """The panel's inputs the catalogue fills in: ms, ms, µm/s, ppm on the page."""
    q = pools(cfg)
    return (*[f"T2_{p}" for p in q], *[f"T1_{p}" for p in q], "rho2", "chi_iso", "chi_aniso")


class Disco(P.Source):
    """What a DiSCo replay source has beside its replay data: the DiSCo mask, the sixteen regions, the two
    ground-truth matrices, the config's timing classes and seeded pools, the compute backend; the page's DiSCo texts,
    presets, tissue panel and knobs; the tracker seeded in the regions on the voxel grid (the millimetre frame is
    the voxel frame); the score against the strand count and the cross-sectional area."""
    TIERS = ("relaxation", "contact", "field")

    def __init__(self, cfg):
        import nibabel as nib
        super().__init__(cfg)
        self.pools = pools(cfg)
        self.mask = np.asarray(nib.load(os.path.join(P.DATA_DIR, "DiSCo_mask.nii.gz")).dataobj) > 0
        self.rois = np.asarray(nib.load(os.path.join(P.DATA_DIR, "DiSCo_ROIs.nii.gz")).dataobj).astype(np.int32)
        self.gt_count = np.loadtxt(os.path.join(P.DATA_DIR, "DiSCo_Connectivity_Matrix_Strands_Count.txt"))
        self.gt_area = np.loadtxt(os.path.join(P.DATA_DIR, "DiSCo_Connectivity_Matrix_Cross-Sectional_Area.txt"))
        self.affine = np.eye(4)
        self.regions = P.Regions(self.rois, self.affine, tuple(str(k) for k in range(1, N_REGIONS + 1)))

    def check_grid(self, grid_shape, what):
        if tuple(grid_shape) != self.mask.shape:
            raise ValueError(f"{what}'s grid {tuple(grid_shape)} is not the mask's {self.mask.shape}")

    # ---- the page's side ----
    @classmethod
    def describe(cls, cfg):
        full = P.mode(cfg) == "full"
        shapes = cfg["shapes"]
        return dict(
            title="DiSCo replay to tractogram",
            heading=("# DiSCo: one Monte-Carlo walk, any acquisition, a connectome\n"
                     "The DiSCo phantom's walkers were simulated once (SubstrateCommons/disco-replay). Choose an acquisition; the Space "
                     "replays the whole 40³ grid from the stored walk, adds noise, fits constrained spherical deconvolution, tracks from "
                     "the sixteen regions and scores the connectome against the ground truth. The progress bar names each stage."),
            acquisition=("**Full mode**: the columnar replay pack is read for every run, so a shell's δ / Δ / TE are free "
                         "(one TE and one pulse kind per run, square pulses, the field along z) and a Camino `.scheme` file "
                         "can be uploaded; a run takes minutes, the plan shown first says how many.") if full else
                        ("**Demo mode**: a shell's **pulse timing** (δ, Δ; TE 53.5 ms, square pulses) is one of the stored classes, "
                         "because the layout holds each walker's response to that pulse shape; the b-value, the directions and their "
                         "number, the tissue, the field, the SNR and the tracker are free. Stored: " + "; ".join(f"`{n}` = {shapes[n]['label']}" for n in shapes)
                         + ". The same image beside the columnar pack (`DISCO_MODE=full`) replays any timing, in minutes."),
            tissue=("**The scanner** (the menu beside the run button): a catalogued machine sets the field and its direction and plays "
                    "every term its catalogue entry carries -- the coils' nonlinearity, their Maxwell gradient, the magnet's own gradient, "
                    "the transmit scale -- at the phantom's place in the bore (the distance below; every term vanishes at isocentre), per "
                    "voxel and exactly on the layout (docs/scanner.md). "
                    "The pack's walkers live in the intra- and extra-axonal pools (its spec names a myelin pool nobody was seeded "
                    "in). On this phantom the field's **direction** and the **stimulated echo** move the signal most; 3 T against "
                    "7 T on a PGSE is small (the 180° refocuses the static dephasing), and at 7 T the catalogue's two T2 coincide."),
            explorer=("What the replay made, before the noise and the tractography. **A** is the run you configured in the first tab "
                      "(its replay before the noise); **B** is the same run with the one knob you chose there changed, and exists only "
                      "when a knob is set. **Ingredients**: what each tier multiplies into every walker's term, reduced per voxel. "
                      "**Layers**: A's walk replayed with A's tiers switched on one at a time, ending at A itself, then B; look at a "
                      "layer, its difference to the previous one, or B minus A, in the DWI itself or in the tensor's MD and FA from the "
                      "b ≤ 1500 shells; divide by the replay floor to see where a difference means something. A null result is a "
                      "result: 7 T against 3 T at the catalogue's tissue moves the median voxel by 0.005 (99 % of voxels under 0.02), under "
                      "the replay floor of about 0.01: the catalogue gives both seeded pools the same T2 at 7 T (47 ms), so the "
                      "relaxation tier re-weights nothing between them, the contact tier does not depend on the field, and the sheath "
                      "field's dephasing, though it grows from 0.10 to 0.24 rad of spread, moves the magnitude by 0.004 in the median voxel."),
            results_tab="4 · DiSCo results",
            truth_tab="2 · ground truth",
            truth_labels=("the strands", "the ground-truth matrices"),
            stages={"replay": "replaying the grid from the stored walk", "noise": "adding Rician noise", "csd": "fitting CSD (order 8)",
                    "track": "tracking from the sixteen regions", "score": "scoring the connectome",
                    "maps": "fitting FA, MD and µFA (the b-tensor run's maps)"},
            fixed=["the DiSCo phantom's geometry and its one stored walk", "the sixteen regions and the ground-truth matrices",
                   "the pulse timing classes of the layout (demo mode)"],
            accuracy=("A replay is a measured approximation of the stored walk, not a rendering: the walk's two halves are replayed "
                      "separately and their disagreement per voxel is the **floor** below which a signal difference means nothing; "
                      "the layout keeps K temporal bands of each walker's path and the **band error** is what the dropped bands "
                      "would have added at the built gradient amplitude."),
            ingredients=("relaxation tier: intra-axonal weight fraction", "contact tier: the walkers' wall contact", "field tier: dephasing phase spread at the echo"),
            truth="the dataset's strand-count and cross-sectional-area matrices: Pearson over the 120 region pairs",
            ladder=("Replay DWI Explorer: replay A's tier ladder too (bare, +relaxation, +contact; noise-free; about 30 s more of GPU time at DiSCo 364)"),
            views=dict(truth=False, fractions=False, lobar=False, roundtrip=False, response=False, floor=True),
            files="disco", step_unit="voxels; the grid is the mm frame",
            volumes_label="DWI (.nii.gz) with bvals/bvecs, and the FOD SH field (.nii.gz, tournier07 order 8)",
            run_label="replay → CSD → track → score")

    @classmethod
    def presets(cls, cfg):
        return [DISCO_364] + list(cfg["presets"])

    @classmethod
    def protocol(cls, cfg, name):
        if name == DISCO_364:
            return disco_protocol(cfg)[0]
        return P.preset_protocol(cfg, name)

    @classmethod
    def panel(cls, cfg):
        phys = cfg["physics"]; f0 = float(phys["default_field"]); c0 = cls.catalogue_numbers(cfg, f0); q = pools(cfg); n = len(q)
        C = P.Control
        rows = (
            (C("on", "checkbox", "evaluate the walk in tissue at a field (off: bare diffusion)", bool(phys["default_on"])),),
            (C("field_preset", "field_preset", "field preset", f"{f0:g} T", tuple(f"{float(f):g} T" for f in phys["fields"])),
             C("field_T", "slider", "B0 (T)", f0, minimum=0.05, maximum=12.0, step=0.001)),
            (C("b0_mode", "dropdown", "B0 direction", list(B0_MODES)[0], tuple(B0_MODES) + (FREE_B0,)),
             C("theta", "slider", "polar angle from z (°)", 0, minimum=0, maximum=180, step=1),
             C("phi", "slider", "azimuth from x (°)", 0, minimum=0, maximum=360, step=1)),
            (C("relaxation", "checkbox", "relaxation (T2, T1)", True), C("contact", "checkbox", "contact (surface relaxivity ρ₂)", True),
             C("field", "checkbox", "field (myelin susceptibility)", True)),
            tuple(C(f"T2_{p}", "number", f"T2 {p} (ms)", c0[k]) for k, p in enumerate(q)),
            tuple(C(f"T1_{p}", "number", f"T1 {p} (ms)", c0[n + k]) for k, p in enumerate(q)),
            (C("rho2", "number", "ρ₂, the walls' transverse surface relaxivity (µm/s)", c0[2 * n]), C("chi_iso", "number", "χ_iso of the sheath, the field source (ppm)", c0[2 * n + 1]),
             C("chi_aniso", "number", "Δχ_a of the sheath (ppm)", c0[2 * n + 2])),
            (C("catalogue_note", "catalogue_note", value=c0[-1]), C("reset", "reset", "reset to the catalogue at this field")),
            (C("offset_cm", "slider", "the phantom's distance from isocentre (cm; a scanner's terms vanish at 0)",
               float(cfg["scanners"]["default_offset_cm"]), minimum=0.0, maximum=float(cfg["scanners"]["max_offset_cm"]), step=0.1),
             C("offset_axis", "dropdown", "along the scanner axis", list(OFFSET_AXES)[0], tuple(OFFSET_AXES))),
        )
        return P.Panel(rows, physics_fields(cfg), tissue_numbers(cfg), tuple(float(f) for f in phys["fields"]))

    @classmethod
    def catalogue_numbers(cls, cfg, field_T):
        """The catalogue's white matter at ``field_T`` in the page's units (ms, µm/s, ppm), in :func:`tissue_numbers`
        order, plus the note that says which cited field it came from: what the reset button and the field presets
        fill in."""
        q = pools(cfg)
        c = P.catalogue(float(field_T), q)
        note = (f"catalogue values at {c['catalogue_field']:g} T" if abs(c["catalogue_field"] - float(field_T)) < 1e-9
                else f"the catalogue has no cited relaxation at {float(field_T):g} T: nearest is {c['catalogue_field']:g} T, edit as you see fit")
        return ([c["T2"][p] * 1e3 for p in q] + [c["T1"][p] * 1e3 for p in q]
                + [c["rho2"] * 1e6, c["chi_iso"] * 1e6, c["chi_aniso"] * 1e6, note])

    @classmethod
    def physics_from(cls, cfg, values, scanner=None):
        """The panel (page units: ms, µm/s, ppm, cm) as a :class:`space.pipeline.Physics` in SI, or None when it is off
        and no machine is chosen. ``scanner`` is the machine (a catalogue key; None: the ideal scanner): it sets the
        field and its direction (the strands' frame is the scanner's), the panel's placement puts the phantom's
        centre ``offset_cm`` along ``offset_axis`` from isocentre, and with the tissue off the physics is the bare
        diffusion on that machine. The layout plays square pulses: a machine's slew is not played here."""
        q = pools(cfg)
        u = B0_MODES[values["b0_mode"]] if values["b0_mode"] in B0_MODES else P.b0_direction(values["theta"], values["phi"])
        field_T = float(values["field_T"])
        offset = (0.0, 0.0, 0.0)
        if scanner is not None:
            L = P.limits(scanner)
            field_T, u = float(L.field_T), tuple(float(x) for x in (L.b0_axis or P.B0_ALONG_Z))
            if values["offset_axis"] not in OFFSET_AXES:
                raise ValueError(f"the phantom moves along one of {list(OFFSET_AXES)}, not {values['offset_axis']!r}")
            offset = tuple(float(values["offset_cm"]) * 1e-2 * a for a in OFFSET_AXES[values["offset_axis"]])
        if not values["on"]:
            return None if scanner is None else P.Physics.at(field_T, pools=q, b0_direction=u, relaxation=False, contact=False,
                                                             field=False, scanner=scanner, offset_m=offset)
        return P.Physics(field_T=field_T, b0_direction=u,
                         T2={p: float(values[f"T2_{p}"]) * 1e-3 for p in q}, T1={p: float(values[f"T1_{p}"]) * 1e-3 for p in q},
                         rho2=float(values["rho2"]) * 1e-6, chi_iso=float(values["chi_iso"]) * 1e-6, chi_aniso=float(values["chi_aniso"]) * 1e-6,
                         relaxation=bool(values["relaxation"]), contact=bool(values["contact"]), field=bool(values["field"]),
                         scanner=scanner, offset_m=offset)

    @classmethod
    def knobs(cls, cfg):
        """The one-knob changes B can make to A: the field (with the catalogue's tissue at it), the field's direction,
        a tier off, the tissue off, the noise, or every shell's pulse timing; ``{label: (kind, value)}``."""
        out = {P.NO_KNOB: None}
        for f in cfg["physics"]["fields"]:
            out[f"field → {float(f):g} T (catalogue tissue at that field)"] = ("field", float(f))
        for label in B0_MODES:
            out[f"B0 direction → {label}"] = ("b0", label)
        for tier in cls.TIERS:
            out[f"{tier} tier → off"] = ("tier", tier)
        out["tissue → off (bare diffusion)"] = ("bare", None)
        for v in (10, 100):
            out[f"SNR → {v}"] = ("snr", float(v))
        out["noise → off"] = ("snr", None)
        for name, sh in cfg["shapes"].items():
            if sh.get("kind") != "tensor":               # the b-tensor class is its own acquisition (encodings, not shells)
                out[f"every shell's pulse timing → {name} ({sh['label']})"] = ("shape", name)
        return out

    @classmethod
    def apply_knob(cls, cfg, change, protocol, snr_on, snr, values):
        """B's settings: A's with ``change`` (a value of :meth:`knobs`) applied; ``(protocol, snr_on, snr, values)``.
        A knob that changes the tissue panel needs A's panel on, so that B differs from A in that one thing."""
        kind, value = change
        v = dict(values)
        if kind in ("field", "b0", "tier") and not v["on"]:
            raise ValueError(f"the knob {kind!r} changes the tissue panel, which is off for A: switch it on, or choose another knob")
        if kind == "field":
            v["field_T"] = value; v.update(zip(tissue_numbers(cfg), cls.catalogue_numbers(cfg, value)))
        elif kind == "b0":
            v["b0_mode"] = value
        elif kind == "tier":
            v[value] = False
        elif kind == "bare":
            v["on"] = False
        elif kind == "snr":
            snr_on = value is not None; snr = value if value is not None else snr
        elif kind == "shape":
            protocol = P.retime(protocol, value)
        else:
            raise ValueError(f"unknown knob {kind!r}")
        return protocol, snr_on, snr, v

    @classmethod
    def tracking_controls(cls, cfg):
        t = cfg["tracking"]
        return dict(density=(1, 4, t["density"], 1, "seeds per region voxel (density³)"),
                    max_angle=(10, 60, t["max_angle"], 1, "max angle (°)"),
                    step=(0.25, 1.0, t["step_mm"], 0.05, "step (voxels; the grid is the mm frame)"))

    @classmethod
    def tracking(cls, cfg, *, density, max_angle, step, key):
        return P.Tracking(density=int(density), step_mm=float(step), max_angle=float(max_angle), max_steps=int(cfg["tracking"]["max_steps"]), key=int(key))

    @classmethod
    def estimated_seconds(cls, cfg, protocol, *, density, knob, n_keys, ladder, responses=(), scanner=None):
        """Measured on the pool (RTX PRO 6000 MIG 2g.48gb, the v2 layout streamed, every tier at 3 T, 2026-10-30): a
        replay costs per measurement per stored term of its class (a PGSE, stimulated-echo or OGSE class 2, the
        b-tensor class 6: :func:`space.classes.n_terms`), 0.05 s the first in a call (DiSCo 364: 32.4 s; the b-tensor
        preset: 23.4 s) and 0.045 s each further one (the ladder is three, B one); the worker's start and the
        payload's handoff 8 s, the stages after the replay 10 s (noise to scoring, or the b-tensor maps), B's 10 s
        more, 10 s per extra tracker key; on a machine every replay adds its delivery, ``[scanners]
        delivery_per_meas`` s per measurement; times 1.3, within 30 and 480 s. DiSCo prepares nothing, so
        ``responses`` is empty."""
        from .. import classes as C
        n = protocol.n_meas
        terms = sum(C.n_terms(cfg["shapes"][s.shape]) * s.n_dirs if s.shape in cfg["shapes"] else 2 * s.n_dirs for s in protocol.shells)
        terms += C.n_terms(cfg["shapes"][protocol.shells[0].shape]) * protocol.n_b0 if protocol.shells[0].shape in cfg["shapes"] else 2 * protocol.n_b0
        b = knob != P.NO_KNOB
        replays = 1 + (3 if ladder else 0) + (1 if b else 0)
        secs = 8 + 10 + 0.05 * terms + 0.045 * terms * (replays - 1) + (10 if b else 0) + 10 * (int(n_keys) - 1)
        if scanner is not None:
            secs += replays * float(cfg["scanners"]["delivery_per_meas"]) * n
        return int(min(480, max(30, 1.3 * secs)))

    # ---- the run's side ----
    def tracking_inputs(self, sh, density):
        """``(field, seeds)``: the FOD field on the mask and the ``density^3`` seeds per region voxel, built once for
        however many tracker keys run on them."""
        from dmipy_tract import FODField, seeds_from_mask
        return FODField(sh, self.affine, self.mask | (self.rois > 0)), seeds_from_mask(self.rois > 0, self.affine, density=density)

    def reference(self, tracking, seeds):
        """The ground-truth matrices, the same for every run."""
        return dict(count=self.gt_count, area=self.gt_area), 0.0

    def score(self, M, reference):
        """Pearson correlations over the 120 region pairs with the strand-count and area matrices, and the pair
        bookkeeping (connected, ground-truth, false, missed)."""
        return score(M, reference["count"], reference["area"])

    def compare(self, a, b):
        return compare(a, b)

    def truth_views(self):
        """The ground truth tab: a sample of the strands in 3-D with the region markers, and the two matrices."""
        from .. import lean, viewers as V
        read_tck, read_diameters = lean.strands().read_tck, lean.strands().read_diameters
        strands = read_tck(strands_path(self.cfg), coordinate_unit_m=VOXEL_M)
        diameters = read_diameters(os.path.join(P.DATA_DIR, "DiSCo_Strands_Diameters.txt"), diameter_unit_m=1e-3)
        return (V.strands3d([s / VOXEL_M for s in strands], diameters, V.region_markers(self.regions), self.mask.shape),
                V.ground_truth_matrix(self.gt_count, self.gt_area, P.connected_pairs(self.gt_count)))

    def score_text(self, tag, res):
        s = res.score; physics = res.physics
        snr = P.b0_snr(res)
        noise = "" if snr is None else f", SNR {res.snr:g} at M0 = {snr['median']:.1f} at b = 0 in the median voxel"
        return (f"**{tag}: Pearson vs strand count {s['pearson_count']:.3f}, vs area {s['pearson_area']:.3f}** "
                f"({res.protocol.n_meas} measurements, {physics.label() if physics else 'bare diffusion'}"
                f"{noise}, {len(res.tractogram):,} streamlines, {res.seconds['total']:.1f} s; "
                f"replay floor median {P.floor_stats(res)['median']:.4f})")

    def compare_text(self, c, knob):
        return (f"**A vs B: connectome Pearson {c['pearson_ab']:.3f}**, {c['only_a']} pairs in A only, {c['only_b']} in B only, "
                f"B − A {c['delta_count']:+.3f} vs count, {c['delta_area']:+.3f} vs area; B = A with {knob}.")

    def matrices(self, M, score, reference):
        """The connectome beside the strand-count ground truth."""
        from .. import viewers as V
        return V.matrices(M, score, reference["count"])

    def score_key(self):
        return "pearson_count"

    @staticmethod
    def ingredient_layers(ing):
        """The intra-axonal weight fraction, the walls' contact (the survival at the run's rho2 with the contact tier,
        else the boundary local time), the field's dephasing spread."""
        if not ing:
            return [None, None, None]
        pool = ("intra-axonal weight fraction (relaxation tier re-weights it)", ing["intra_fraction"], dict(vmin=0, vmax=1))
        if ing.get("contact_survival") is not None:
            contact = ("contact survival exp(−ρ₂ ℓ / D) at the run's ρ₂ (ℓ the walkers' wall contact)", ing["contact_survival"], dict(cmap="magma", vmax=1))
        elif ing.get("wall_contact_um") is not None:
            contact = ("walkers' wall contact ℓ (boundary local time, µm)", ing["wall_contact_um"], dict(cmap="magma", unit="µm"))
        else:
            contact = None
        fld = (("spread over the voxel's walkers of the sheath field's dephasing phase at the echo (rad)", ing["field_rad"], dict(cmap="inferno", unit="rad"))
               if ing.get("field_rad") is not None else None)
        return [pool, contact, fld]


def strands_path(cfg=None):
    """The DiSCo strand centrelines (``.tck``, voxel units; CC BY 4.0): ``[data] strands`` in the replay dataset
    (``[data] pack``'s repository) at ``[data] pack_revision``, fetched into the Hub cache once.

    ``cfg`` is a dict, so it cannot be a cache key: the cache is on the three strings that name the file."""
    d = (cfg or P.config())["data"]
    repo = "/".join(d["pack"][len("hf://"):].split("/")[:2])
    return _fetch_strands(repo, d["strands"], d["pack_revision"])


@functools.lru_cache(maxsize=2)
def _fetch_strands(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def strand_configuration(tck=None, shape=(40, 40, 40), *, angle_deg=30.0, share=0.10):
    """The ground truth's fibre configuration per voxel from the released strand trajectories (voxel units):
    ``(n_dirs, dispersion, length)`` -- the distinct strand directions crossing the voxel (the strands' length-weighted
    mean tangents in it, clustered at ``angle_deg``, a direction counted when it carries at least ``share`` of the voxel's
    strand length), ``1 - lambda_1 / trace`` of the length-weighted dyadic tensor of the tangents, and the strand length
    in the voxel (voxel units)."""
    from .. import lean
    strands = lean.strands().read_tck(tck or strands_path(), coordinate_unit_m=1.0)
    n_vox = int(np.prod(shape))
    Tm = np.zeros((n_vox, 3, 3)); per = {}
    for c in strands:
        c = np.asarray(c, float)
        if len(c) < 2:
            continue
        seg = np.diff(c, axis=0); mid = 0.5 * (c[1:] + c[:-1]); L = np.linalg.norm(seg, axis=1); ok = L > 0
        t = seg[ok] / L[ok, None]; ijk = np.floor(mid[ok]).astype(int); inside = np.all((ijk >= 0) & (ijk < np.asarray(shape)), axis=1)
        v = np.ravel_multi_index(ijk[inside].T, shape); w = L[ok][inside]; t = t[inside]
        np.add.at(Tm, v, (t[:, :, None] * t[:, None, :]) * w[:, None, None])
        for vox in np.unique(v):
            k = v == vox
            per.setdefault(int(vox), []).append((np.linalg.eigh(np.einsum("n,ni,nj->ij", w[k], t[k], t[k]))[1][:, -1], float(w[k].sum())))
    ev = np.linalg.eigvalsh(Tm); tr = ev.sum(-1)
    disp = np.where(tr > 0, 1.0 - ev[:, -1] / np.maximum(tr, 1e-30), np.nan)
    ndirs = np.zeros(n_vox, int); cos = np.cos(np.radians(angle_deg))
    for vox, items in per.items():
        items = sorted(items, key=lambda x: -x[1]); total = sum(w for _, w in items); clusters = []
        for d, w in items:
            for cl in clusters:
                if abs(d @ cl[0]) >= cos:
                    cl[1] += w; break
            else:
                clusters.append([d, w])
        ndirs[vox] = sum(1 for _, w in clusters if w >= share * total)
    return ndirs.reshape(shape), disp.reshape(shape), tr.reshape(shape)


PAIRS = np.triu_indices(N_REGIONS, 1)                # the 120 region pairs


def score(M, gt_count, gt_area):
    """Pearson correlations over the 120 region pairs with the strand-count and area matrices, and the pair
    bookkeeping (connected, ground-truth, false, missed)."""
    return dict(pearson_count=P.pearson(M[PAIRS], gt_count[PAIRS]), pearson_area=P.pearson(M[PAIRS], gt_area[PAIRS]),
                connected_pairs=P.connected_pairs(M), gt_pairs=P.connected_pairs(gt_count),
                false_pairs=int(((M[PAIRS] > 0) & (gt_count[PAIRS] == 0)).sum()), missed_pairs=int(((M[PAIRS] == 0) & (gt_count[PAIRS] > 0)).sum()))


def compare(a, b):
    """A against B over the 120 region pairs: the Pearson between the two streamline-count matrices, the pairs
    connected in one only, and B's score minus A's."""
    ma, mb = a.matrix[PAIRS], b.matrix[PAIRS]
    return dict(pearson_ab=P.pearson(ma, mb), only_a=int(((ma > 0) & (mb == 0)).sum()), only_b=int(((mb > 0) & (ma == 0)).sum()),
                delta_count=b.score["pearson_count"] - a.score["pearson_count"], delta_area=b.score["pearson_area"] - a.score["pearson_area"])


def hub_blobs(data):
    """The directory the Hub library's downloads of the config's layout dataset land in (its ``blobs``, where a file's
    bytes arrive, partial ones included): ``$HF_HOME/hub`` (else ``~/.cache/huggingface/hub``) / ``datasets--<owner>--<name>``."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name
    return os.path.join(constants.HF_HUB_CACHE, repo_folder_name(repo_id=data["repo"], repo_type="dataset"), "blobs")


def hub_layout_dir(data, partitions):
    """The layout's local directory, fetched by the Hub library (a large file in parallel pieces) at the config's pinned
    revision: the manifest, then exactly the files dmipy-replay's ``TimeSegmentLayout.files`` names for ``partitions``."""
    import json
    from huggingface_hub import hf_hub_download, snapshot_download
    from dmipy_replay.replay.time_segments import MANIFEST, TimeSegmentLayout
    repo, prefix, rev = data["repo"], data["layout"], data["revision"]
    with open(hf_hub_download(repo, f"{prefix}/{MANIFEST}", repo_type="dataset", revision=rev)) as f:
        files = TimeSegmentLayout.files(json.load(f), partitions=partitions)
    snapshot = snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=[f"{prefix}/{name}" for name in files])
    return os.path.join(snapshot, prefix)


class Layout(Disco):
    """Demo mode: dmipy-replay's time-segment layout (``dmipy_replay.replay.time_segments``) at the config's dataset revision
    (downloaded by the Hub library, then opened as a local directory), or a local copy. Every stored class is one waveform (:mod:`space.classes`), checked at load to be the layout's
    partition of that name; a shell plays it at its b-values and directions."""
    mode = "demo"

    @classmethod
    def load(cls, cfg, *, local=None):
        """The layout at ``local``, ``DISCO_LAYOUT``, or the config's dataset revision on the Hub."""
        return cls(cfg, local=local or os.environ.get("DISCO_LAYOUT"))

    def __init__(self, cfg, *, local=None):
        import hashlib
        from dmipy_replay.replay.time_segments import MANIFEST, TimeSegmentLayout
        from .. import classes as C
        super().__init__(cfg)
        d = cfg["data"]
        names = list(self.shapes)
        path = local or hub_layout_dir(d, names)
        self.layout = TimeSegmentLayout.open(path)
        self.resident = P.resident(cfg)
        want = d.get("manifest_sha256")
        with open(os.path.join(self.layout.path, MANIFEST), "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        if want and got != want:
            raise ValueError(f"the layout at {path} has manifest {got[:12]}, the config pins {want[:12]}")
        self.manifest_sha256 = got
        missing = [s for s in names if s not in self.layout.partitions]
        if missing:
            raise ValueError(f"the layout at {path} lacks the timing classes {missing}; it holds {list(self.layout.partitions)}")
        for name, sh in self.shapes.items():                 # each class's waveform is the stored partition's
            got_name, _ = self.layout.fit(C.template(sh), partition=name)
            if not self.layout.partitions[name].is_constant and C.kind(sh) not in ("ogse", "tensor"):
                raise ValueError(f"class {name}: the layout stores shaped terms, the config a square-pulse {C.kind(sh)}")
        m = self.layout.manifest
        self.tiers = bool(m.get("tiers"))
        self.M0 = self.layout.weights.sum(1).reshape(self.layout.grid.shape)   # every voxel's walker weight: the bare b = 0 signal
        if self.tiers:                                   # the pools with walkers: the pool ids of the rows that weigh something
            t = m["tiers"]
            spec_pools = sorted(t["substrate"]["pools"], key=lambda q: q["id"]) if t.get("substrate") else []
            ids = self.seeded_pool_ids()
            seeded = tuple(q["name"] for q in spec_pools if q["id"] in ids)
            if set(seeded) != set(self.pools):
                raise ValueError(f"the layout's seeded pools are {seeded}, the config's [physics] pools {self.pools}")
            self.unseeded = tuple(q["name"] for q in spec_pools if q["id"] not in ids)
        self.check_grid(self.layout.grid.shape, "the layout")

    def seeded_pool_ids(self, chunk=1 << 16):
        """The pool ids of the layout's rows with weight (a padding row weighs nothing), read once in chunks of tiles."""
        w = self.layout._column("w"); pool = self.layout._column("pool"); ids = set()
        for s in range(0, self.layout.n_tiles, chunk):
            q = np.asarray(pool[s:s + chunk]); ids |= set(np.unique(q[np.asarray(w[s:s + chunk]) > 0]).tolist())
        return ids

    def background(self, name):
        """Whether the class's sequence group carries the background vectors a magnet's own gradient needs."""
        return bool(self.layout.manifest["groups"][self.layout.manifest["partitions"][name]["group"]].get("background"))

    def validate(self, protocol, physics):
        from .. import classes as C
        meas = P.measurements(protocol, self.shapes)
        if physics and not physics.bare and not self.tiers:
            raise ValueError("this layout holds bare diffusion only: switch the tissue panel off")
        if physics and set(physics.pools) != set(self.pools):
            raise ValueError(f"the tissue names the pools {physics.pools}; this layout's are {self.pools}")
        if physics and physics.scanner is not None:
            L = P.limits(physics.scanner)
            shaped = [n for n in np.unique(meas.shape) if not self.layout.partitions[n].is_constant]
            if shaped:
                raise ValueError(f"a machine's delivered gradient is one vector per constant segment, and the classes {shaped} are "
                                 "shaped waveforms (an OGSE): choose the ideal scanner for them")
            if L.has_field_law and not all(self.background(n) for n in np.unique(meas.shape)):
                raise ValueError(f"the {physics.scanner}'s own gradient needs the layout's background vectors, and this layout "
                                 "lacks them for a class of this run")
        for name in np.unique(meas.shape):
            C.kind(self.shapes[name])
        return meas

    def sequence(self, name, bvals, dirs, encodings=None):
        """The rows on class ``name`` (b in s/mm^2) as the class's waveform at their amplitudes and directions; on a
        b-tensor class each row's ``encodings`` entry (``b0``, ``LTE``, ``STE``) about its direction."""
        from .. import classes as C
        sh = self.shapes[name]
        if C.kind(sh) == "tensor":
            if encodings is None:
                raise ValueError(f"class {name} is a b-tensor class: its rows name their encodings")
            return T._sequence(C.tensor_rows(sh, encodings, bvals, dirs))
        return C.play(sh, np.asarray(bvals, np.float64) * 1e6, dirs)

    def delivered(self, name, seq, physics):
        """What the run's machine delivers at every voxel with rows for the class ``name`` playing ``seq``: the layout's
        :meth:`~dmipy_replay.replay.time_segments.TimeSegmentLayout.delivery` with the grid's centre at the physics'
        offset; None on the ideal scanner."""
        if physics is None or physics.scanner is None:
            return None
        return self.layout.delivery(seq, P.limits(physics.scanner), self.layout.grid.centred_at(physics.offset_m), partition=name)

    def replay(self, meas, physics=None, prepared=None):
        t0 = time.perf_counter()
        S = np.full(self.mask.shape + (len(meas.bvals),), np.nan)
        floor = np.zeros(self.mask.shape)
        tissue, scanner = P.tissue_and_scanner(physics, self.unseeded)
        b0 = physics.b0_direction if physics else P.B0_ALONG_Z
        for name in np.unique(meas.shape):
            rows = meas.shape == name
            seq = self.sequence(name, meas.bvals[rows], meas.dirs[rows], None if meas.encoding is None else meas.encoding[rows])
            img, f = self.layout.image(seq, partition=str(name), backend=self.backend, resident=self.resident, tissue=tissue,
                                       scanner=scanner, b0_direction=b0, delivered=self.delivered(str(name), seq, physics))
            S[..., rows] = img * self.M0[..., None]       # the voxel's signal: its walkers' weight times the normalised one
            floor = np.fmax(floor, f)
        dwi, factor = P.s0_normalised(S, meas.b0, self.M0)
        return dwi, floor, factor, time.perf_counter() - t0

    def release(self):
        if not self.resident:
            self.layout.release()

    def ingredients(self, meas, physics=None, prepared=None):
        """What each tier multiplies into the sum, per voxel, for the run's first class (the layout's
        :meth:`~dmipy_replay.replay.time_segments.TimeSegmentLayout.tier_maps`): ``intra_fraction`` (the walker weight in
        the intra-axonal pool over the voxel's), ``wall_contact_um`` (the walkers' boundary local time l under the
        class's gate, a length; the layout stores it signed as the exponent's term, -l, so the contact tier's weight is
        exp(rho2 c / D) = exp(-rho2 l / D)), ``contact_survival`` (that factor at the run's rho2, None without the
        contact tier), ``field_rad`` (the spread over the voxel's walkers of the dephasing phase the sheath's field
        gives them by the echo at the run's field and direction, the exact per-walker phase the kernel applies, in
        radians; None without the field tier), and ``D_walk`` (m^2/s)."""
        if not self.tiers:
            return None
        tissue, scanner = P.tissue_and_scanner(physics, self.unseeded)
        b0 = physics.b0_direction if physics else P.B0_ALONG_Z
        maps = self.layout.tier_maps(str(meas.shape[0]), tissue, scanner, backend=self.backend, resident=self.resident, b0_direction=b0)
        contact = maps["contact"]
        return dict(D_walk=float(self.layout.manifest["tiers"]["D_walk"]), intra_fraction=maps["pool"]["intra"],
                    wall_contact_um=None if contact is None else -contact * 1e6,
                    contact_survival=maps["contact_weight"] if (physics and physics.contact) else None,
                    field_rad=maps["phase_std"] if (physics and physics.field) else None)

    def default_physics(self):
        """The tissue panel's default (``[physics]``), or None when it starts off or the layout has no tiers."""
        p = self.cfg["physics"]
        return P.Physics.at(float(p["default_field"]), pools=self.pools) if (p["default_on"] and self.tiers) else None

    def warm(self):
        """DiSCo's own protocol replayed once at the default physics (every class it plays compiled at the row
        counts the default run uses), then one direction on every other class (on a b-tensor class one row of each
        encoding). When the columns are not kept resident
        (a pool that drops the device between calls), the padded host arrays are loaded into this process instead, so
        a forked worker inherits them and pays the transfer alone."""
        if not self.resident and self.backend == "torch":
            self.layout.preload(list(self.shapes))
            return
        physics = self.default_physics()
        disco = disco_protocol(self.cfg)[0]
        self.replay(P.measurements(disco, self.shapes), physics)
        played = {s.shape for s in disco.shells}
        rest = [n for n, sh in self.shapes.items() if n not in played and sh.get("kind") != "tensor"]
        if rest:
            self.replay(P.measurements(P.Protocol(tuple(P.Shell(name, 1000.0, 1) for name in rest), n_b0=1, name="warm"), self.shapes), physics)
        for name in [n for n, sh in self.shapes.items() if sh.get("kind") == "tensor"]:     # a b-tensor class: one row per encoding
            shells = tuple(P.Shell(name, 1000.0, 1, encoding=e) for e in ("LTE", "STE"))
            self.replay(P.measurements(P.Protocol(shells, n_b0=1, name="warm"), self.shapes), physics)

    def accuracy(self, res=None):
        from .. import classes as C
        m = self.layout.manifest; src = m["source"]; cert = m["certificate"]; env = src["envelope"]
        rows = [["source", f"the {src['kind']}'s coefficients ({len(src.get('blocks') or [])} blocks); classes appended from the "
                           "quantised pack carry its quantisation in their own term" if any(p.get("source") for p in m["partitions"].values())
                           else f"the {src['kind']}'s coefficients ({len(src.get('blocks') or [])} blocks)"],
                ["floor target (the words' budget)", f"{float(src['floor_target']):.4g}"],
                ["layout's worst signal error over its classes and tiers (err_max)", f"{float(cert['err_max']):.2e}"],
                ["envelope: gradient per axis / B0 / ρ₂/D", f"{float(env['G_max']) * 1e3:.0f} mT/m ({env.get('scanner') or env.get('bound')}) / "
                                                            f"{float(env['B0_max_T']):g} T / {float(env['rho2_over_D_max']):g} 1/m"],
                ["layout manifest sha256", self.manifest_sha256[:16]],
                ["layout written by", f"{(m.get('code') or {}).get('commit') or '?'} on {m.get('created', '?')}"],
                ["pulses", "one waveform per class: square lobes (slew rate ∞) for the PGSE and stimulated-echo classes, "
                           "the cosine OGSE with its 200 T/m/s edges as built at b = 1000"],
                ["tiers stored", "pool, contact, field" if self.tiers else "none (bare diffusion only)"],
                ["background vectors (a magnet's own gradient)", "stored, certified to {:g} mT/m".format(float(src["background_amplitude"]) * 1e3)
                 if any(g.get("background") for g in m["groups"].values()) else "not stored: a machine with its own gradient is refused"]]
        if res is not None and res.physics is not None and res.physics.scanner is not None:
            rows.append(["scanner", f"{res.physics.scanner}, the phantom's centre at "
                                    f"({', '.join(f'{x * 100:.1f}' for x in res.physics.offset_m)}) cm from isocentre: every catalogued term "
                                    "per voxel, exact on the layout (docs/scanner.md)"])
        rows += super().accuracy(res)
        if res is not None:
            for name in np.unique(res.meas.shape):
                p = m["partitions"][str(name)]
                rows.append([f"class {name}", f"{C.describe(self.shapes[str(name)])}, TE {float(self.shapes[str(name)].get('TE', 0.0535)) * 1e3:g} ms; "
                                              f"{4 * int(p['n_words'])} B per walker, rounding variance {float(p['rounding']['variance']):.2e} rad²"])
        return rows


class Columns(Disco):
    """Full mode: the columnar replay pack (:class:`dmipy_replay.replay.columnar.ColumnarPack`) at
    :func:`space.pipeline.columns_uri`, read once per run: one ScannerSequence per run (one echo time, one RF schedule;
    the stored classes' waveforms, square pulses for a free timing), the tissue and field of the run, the field along
    the pack's z."""
    mode = "full"
    RATE = {True: 45e6, False: 500e6}                # bytes/s read from the Hub, from a local disk

    def __init__(self, cfg, *, uri=None):
        from dmipy_replay.replay.columnar import ColumnarPack
        super().__init__(cfg)
        self.uri = uri or P.columns_uri(cfg)
        self.pack = ColumnarPack(self.uri, revision=P.columns_revision(cfg), workers=int(cfg["mode"]["workers"]))
        self.check_grid(self.pack.grid.shape, "the pack")
        self.remote = self.uri.startswith("hf://")

    def kinds(self, meas):
        """The pulse kinds (``pgse`` / ``pgste`` / ``ogse``) of the classes the rows play; a free timing is PGSE."""
        from .. import classes as C
        return sorted({C.kind(self.shapes[n]) if n in self.shapes else "pgse" for n in np.unique(meas.shape)})

    def validate(self, protocol, physics):
        meas = P.measurements(protocol, self.shapes)
        if len(np.unique(np.round(meas.TE, 9))) != 1:
            raise ValueError("full mode replays one echo time per run")
        kinds = self.kinds(meas)
        if len(kinds) != 1 and not set(kinds) <= {"pgse", "ogse"}:
            raise ValueError("full mode replays one RF schedule per run (spin echoes, or a stimulated echo)")
        if physics and not physics.along_z:
            raise ValueError("full mode replays the field along z only")
        if physics and physics.scanner is not None:
            raise ValueError("full mode replays the commanded acquisition on the whole grid; a machine's per-voxel delivery is demo "
                             "mode's (the layout), so choose the ideal scanner here")
        return meas

    def sequence(self, meas):
        """The one ScannerSequence of the measurements, rows in order: a stored class's rows play its waveform
        (:mod:`space.classes`, the layout's own), a free shell square PGSE lobes at its delta / Delta, all at the rows'
        common TE on the layout's grid."""
        from dmipy_replay.acquisition.scanner_sequence import ScannerSequence
        from dmipy_replay.sequences import pgse
        from .. import classes as C
        TE = float(np.unique(np.round(meas.TE, 9))[0])
        G = np.zeros((len(meas.bvals), C.N_T, 3), np.float32); tmpl = None
        for name in np.unique(meas.shape):
            rows = meas.shape == name
            if name in self.shapes and C.kind(self.shapes[name]) == "tensor":
                seq = T._sequence(C.tensor_rows(self.shapes[name], meas.encoding[rows], meas.bvals[rows], meas.dirs[rows]))
            elif name in self.shapes:
                seq = C.play(self.shapes[name], meas.bvals[rows] * 1e6, meas.dirs[rows])
            else:
                seq = pgse(meas.dirs[rows].tolist(), meas.delta[rows], meas.Delta[rows], bvalues=meas.bvals[rows] * 1e6, TE=TE,
                           n_t=C.N_T, slew_rate=np.inf)
            if tmpl is not None and (seq.dt != tmpl.dt or seq.rf.to_dicts() != tmpl.rf.to_dicts()):
                raise ValueError("full mode replays one RF schedule and grid per run")
            tmpl = seq; G[rows] = np.asarray(seq.G, np.float32)
        return ScannerSequence(G=G, dt=tmpl.dt, rf=tmpl.rf, readout=tmpl.readout)

    def plan(self, meas, physics=None):
        """What the replay will read (the pack's plan: bands, modes, tiers, rows, bytes) and ``estimated_seconds``
        at the source's read rate."""
        tissue, scanner = P.tissue_and_scanner(physics, self.unseeded)
        plan = self.pack.plan(self.sequence(meas), tissue=tissue, scanner=scanner, tol=P.BAND_TOL)
        plan["estimated_seconds"] = plan["bytes"] / self.RATE[self.remote]
        return plan

    def replay(self, meas, physics=None, prepared=None, *, progress=None):
        from dmipy_replay.replay.study import Acquisition, Study, StudyProtocol
        t0 = time.perf_counter()
        tissue, scanner = P.tissue_and_scanner(physics, self.unseeded)
        study = Study(StudyProtocol([Acquisition(self.sequence(meas), name="run")]), tissues=[tissue], scanners=[scanner])
        S, floor, plan = self.pack.image_study(study, tol=P.BAND_TOL, chunk_rows=1_000_000, backend="jax", progress=progress)
        self.last_plan = plan
        dwi, factor = P.s0_normalised(S[0], meas.b0)      # the pack's bare weights are not read here: the factor is 1
        return dwi, floor[0], factor, time.perf_counter() - t0

    def accuracy(self, res=None):
        m = self.pack.meta
        rows = [["source pack", str(m.get("id"))], ["source pack's certified median floor", f"{self.pack.floor:.4g}"],
                ["bands kept", str(self.pack.K)], ["band tolerance (× the pack's floor)", f"{P.BAND_TOL:g}"],
                ["pulses", "the stored classes' waveforms, square (slew rate ∞) for a free timing; one TE and one RF schedule per run"]]
        plan = getattr(self, "last_plan", None)
        if plan:
            rows.append(["last replay read", f"{plan.get('rows', 0):,} rows, {plan.get('bytes', 0) / 1e9:.1f} GB, bands {plan.get('K')}, modes {plan.get('modes')}"])
        return rows + super().accuracy(res)
