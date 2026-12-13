"""The fixture layout of the CI smoke (tests/fixtures/disco_layout/): a MINIMAL layout of the Space's own format
(``time_segments/2``, read by ``dmipy_replay.replay.time_segments``), made by the writer's normal path, never published.

What it is: ONE timing class (the config's first, DiSCo's delta 10.2 / Delta 16.7 ms spin echo), bare diffusion (no tiers),
on the DiSCo 40^3 grid, with walkers in FEW voxels: SIX of the phantom's live voxels (evenly spaced along the mask's
index order), 32 walkers each, free diffusion at 2e-9 m^2/s walked for the 53.5 ms echo time. Each voxel's walkers are
a separate walk (seed = the voxel's rank) whose rows are placed in that voxel (the walk's own start is the origin; the
row's voxel is the one column this tool rewrites before the layout is written). It is NOT the phantom: a free-diffusion
fixture has no fibres, so the connectome it yields means nothing. It exists to run the Space's code path on a pinned
stack, fast, with the same file format and the same reader as the 55 GB layout.

Also written, from the same files, the stored answer the smoke compares (structure exact, floats within the tolerance derived in tools/smoke_pinned.py)
(tests/fixtures/expected_answer.txt, ``tools/smoke_pinned.py``'s :func:`answer`), and the sha256 of every layout file
(tests/fixtures/disco_layout.sha256). Those three are regenerated ONLY by this tool, with a note in the commit saying
why (a change of the writer's or reader's version, of the replay, or of the physics the Space shows).

    JAX_PLATFORMS=cpu python tools/build_fixture_layout.py     # on the zero stack (requirements-zero.lock)
"""
import hashlib
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
LAYOUT = os.path.join(FIXTURES, "disco_layout")
SHA256S = os.path.join(FIXTURES, "disco_layout.sha256")
CLASS = "d10.2-D16.7"        # the class of the smoke's shell (DiSCo's b = 0, 1000, 1925 shells)
N_VOXELS = 6
N_WALKERS = 32               # per voxel
D = 2e-9                     # m^2/s
TE = 0.0535                  # s, the layout's echo time


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def file_hashes(directory):
    """``{file name: sha256}`` of the layout directory, in name order."""
    return {n: sha256_of(os.path.join(directory, n)) for n in sorted(os.listdir(directory))}


def read_hashes(path=SHA256S):
    """``{file name: sha256}`` from a ``sha256sum``-format file."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                h, name = line.split(None, 1)
                out[os.path.basename(name.strip().lstrip("*"))] = h
    return out


def main():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, ROOT)
    import nibabel as nib
    import numpy as np
    import dmipy_sim as ds
    from dmipy_replay.phantom.grid import Grid
    from dmipy_replay.replay.envelope import Envelope
    from dmipy_replay.replay.time_segments import Partition
    from dmipy_sim.replay import time_segments as TS
    from space import classes as C, pipeline as P

    cfg = P.config()
    live = np.argwhere(nib.load(os.path.join(ROOT, "data", "DiSCo_mask.nii.gz")).get_fdata() > 0)
    voxels = live[np.linspace(0, len(live) - 1, N_VOXELS).astype(int)]
    grid = Grid(shape=(40, 40, 40), voxel_size_m=(1e-3,) * 3, origin_m=(0.0, 0.0, 0.0))
    part = Partition.of(CLASS, C.template(cfg["shapes"][CLASS]))
    env = Envelope(name="smoke fixture", band_hz=500.0, G_max=0.3, B0_list=(), chi_max=None, rho2_max=None, max_refocusing_pulses=None)
    with tempfile.TemporaryDirectory(prefix="disco-fixture-") as tmp:
        blocks = []
        for rank, ijk in enumerate(voxels):
            walk = ds.walk(ds.FreeDiffusion(), n_walkers=N_WALKERS, T_max=TE, envelope=env, diffusivity=D, seed=rank)
            pack = ds.build_replay_pack(walk, id="smoke-fixture", license="CC0-1.0", citation="CI smoke fixture, free diffusion")
            block = os.path.join(tmp, f"block{rank}")
            TS.segment_rows(walk, {CLASS: part}, block, grid=grid, pack=pack, floor_target=0.02)
            col = np.load(os.path.join(block, "voxel.npy"))        # the rows' voxel: this block's voxel
            np.save(os.path.join(block, "voxel.npy"), np.full_like(col, np.ravel_multi_index(tuple(int(i) for i in ijk), (40, 40, 40))))
            blocks.append(block)
        out = os.path.join(tmp, "layout")
        TS.write_time_segment_layout(blocks, out)
        if os.path.isdir(LAYOUT):
            for n in os.listdir(LAYOUT):
                os.remove(os.path.join(LAYOUT, n))
        else:
            os.makedirs(LAYOUT)
        for n in os.listdir(out):
            shutil.copy(os.path.join(out, n), os.path.join(LAYOUT, n))
    hashes = file_hashes(LAYOUT)
    with open(SHA256S, "w") as f:
        for n, h in hashes.items():
            f.write(f"{h}  disco_layout/{n}\n")
    size = sum(os.path.getsize(os.path.join(LAYOUT, n)) for n in hashes)
    print(f"layout: {len(hashes)} files, {size} bytes, {N_VOXELS} voxels x {N_WALKERS} walkers, class {CLASS}")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import smoke_pinned
    text = smoke_pinned.answer(LAYOUT, hashes["manifest.json"])
    with open(smoke_pinned.EXPECTED, "w") as f:
        f.write(text)
    print(f"stored answer: {smoke_pinned.EXPECTED} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
