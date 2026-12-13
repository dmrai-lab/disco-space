"""The page's process holds no JAX (ZeroGPU forks its GPU worker from it, and a fork of a process that imported JAX is the
multithreaded-fork hazard the Space's repeated queries hit), and the jax-free loads (space/lean.py) are the packages' own
code: each equals the package's function on the same inputs."""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_whole_request_runs_in_a_page_process_with_jax_blocked():
    """tools/check_page_no_jax.py: the page module imported, the layout loaded, the page built, one query through the run
    button (compute in a forked worker per call, where jax may load), its files written, a scheme and the strand file
    read, all with ``sys.modules["jax"] = None`` in the page's process (any import of it raises, naming the importer)."""
    env = dict(os.environ, JAX_PLATFORMS="cpu", DISCO_BACKEND="torch")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_page_no_jax.py"), "--zero"], env=env, capture_output=True, text=True, timeout=180)   # measured 16 s; ~11x, and under the 10 min step limit
    assert out.returncode == 0, out.stdout[-1500:] + out.stderr[-3000:]
    assert "jax is not in the page's process" in out.stdout


def test_the_hemisphere_and_the_sh_matrix_are_dmipy_tracts_own():
    from dmipy_tract import hemisphere, sh_matrix
    from space import lean
    for n in (1, 6, 30, 362):
        assert np.array_equal(lean.tract_sphere().hemisphere(n), hemisphere(n))
    V = hemisphere(60)
    assert np.array_equal(lean.tract_sphere().sh_matrix(8, V), sh_matrix(8, V))


def test_the_catalogue_is_dmipy_sims_own_at_every_catalogue_field():
    from dmipy_sim.substrate import biophysical_constants as B
    from space import lean, pipeline as P
    L = lean.biophysical_constants()
    for field in P.CATALOGUE_FIELDS:
        assert L.canonical_white_matter(field_T=field) == B.canonical_white_matter(field_T=field)
    assert L.get_value("D_csf") == B.get_value("D_csf")


def test_the_tck_writer_the_strand_reader_and_the_scheme_reader_are_dmipy_sims_own(tmp_path):
    from dmipy_sim.io import mcdc, strands
    from dmipy_tract import Tractogram
    from space import lean
    rng = np.random.default_rng(1)
    lengths = [5, 3, 8]
    tg = Tractogram(rng.normal(size=(sum(lengths), 3)), np.concatenate([[0], np.cumsum(lengths)]), np.arange(3), np.zeros((3, 2), np.int8))
    a, b = tmp_path / "a.tck", tmp_path / "b.tck"
    tg.to_tck(str(a)); lean.write_tck(str(b), tg)                  # the package's method, the page's writer: the same bytes
    assert a.read_bytes() == b.read_bytes()
    ours, theirs = lean.strands().read_tck(str(a), coordinate_unit_m=1e-3), strands.read_tck(str(a), coordinate_unit_m=1e-3)
    assert len(ours) == len(theirs) == 3 and all(np.array_equal(x, y) for x, y in zip(ours, theirs))
    scheme = tmp_path / "t.scheme"
    scheme.write_text("VERSION: STEJSKALTANNER\n0 0 0 0 0.03 0.01 0.08\n1 0 0 0.04 0.03 0.01 0.08\n")
    assert np.array_equal(lean.mcdc().read_scheme(str(scheme)).encoding.bvalues, mcdc.read_scheme(str(scheme)).encoding.bvalues)


def test_the_payload_crosses_as_plain_arrays_and_arrives_as_a_tractogram():
    """compute's handoff carries no dmipy_tract object (unpickling one would import it, and JAX with it); the page rebuilds it."""
    import pickle
    from dmipy_tract import Tractogram
    from space import app as A
    tg = Tractogram(np.zeros((4, 3)) + np.arange(4)[:, None], np.array([0, 2, 4]), np.array([0, 1]), np.zeros((2, 2), np.int8))
    from space import pipeline as P
    r = P.Result(protocol=None, meas=None, dwi=np.ones((1, 1, 1, 2)), floor=None, s0_factor=None, sh=None, tractogram=tg, seeds=None,
                 matrix=None, score={}, clean=None)
    light = A._light(r)
    assert isinstance(light.tractogram, dict)
    assert b"dmipy_tract" not in pickle.dumps(light.tractogram)
    back = A._arrive({"results": {"A": light}})["results"]["A"].tractogram
    assert len(back) == 2 and np.array_equal(back.points, tg.points) and np.array_equal(back.offsets, tg.offsets)
