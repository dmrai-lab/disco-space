"""Numpy-only modules of the dmipy packages, loaded from their files without running the package's ``__init__``.

Importing a dmipy package (``dmipy_tract``, ``dmipy_sim``) starts JAX, and JAX registers a fork warning: ZeroGPU forks
the GPU worker from the page's process, and a fork of a process that holds JAX is multithreaded-fork unsafe (the
worker's GPU handoff then fails at random). The page's process therefore never imports those packages; the few
numpy-only helpers it needs (a direction set, a ``.tck`` writer, the tractogram container) are loaded here, from the
installed package's own files: the package's code, not a copy. ``tests/test_no_jax_in_page.py`` pins each of them to
the package's own function and checks that ``jax`` is not in ``sys.modules`` after a whole request."""
import functools
import importlib.util
import os


@functools.lru_cache(maxsize=None)
def load(package, *relpath):
    """The module at ``<package dir>/<relpath>`` (for example ``load("dmipy_tract", "sphere.py")``) under a private name."""
    spec = importlib.util.find_spec(package)                              # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"{package} is not installed")
    path = os.path.join(list(spec.submodule_search_locations)[0], *relpath)
    name = "_disco_lean_" + package + "_" + "_".join(os.path.splitext(p)[0] for p in relpath)
    mod_spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


def tract_sphere():
    """dmipy-tract's ``sphere`` (``hemisphere``, ``sh_matrix``: numpy and dmipy-analytic only)."""
    return load("dmipy_tract", "sphere.py")


def tractogram_class():
    """dmipy-tract's ``Tractogram`` container (numpy only; its ``to_tck`` imports dmipy-sim, so the page writes
    through :func:`write_tck`)."""
    return load("dmipy_tract", "tractogram.py").Tractogram


def biophysical_constants():
    """dmipy-sim's cited constant catalogue (``canonical_white_matter``, ``get_value``: dmipy-analytic only)."""
    return load("dmipy_sim", "substrate", "biophysical_constants.py")


def strands():
    """dmipy-sim's strand file readers and writer (``read_tck``, ``read_diameters``, ``write_tck``: numpy only)."""
    return load("dmipy_sim", "io", "strands.py")


def mcdc():
    """dmipy-sim's Camino scheme reader (``read_scheme``: numpy only)."""
    return load("dmipy_sim", "io", "mcdc.py")


def write_tck(path, tractogram):
    """``tractogram`` as an MRtrix ``.tck``: what ``Tractogram.to_tck`` does, through dmipy-sim's own writer file."""
    import numpy as np
    strands().write_tck(path, tractogram.points.astype(np.float64) * 1e-3, tractogram.offsets, coordinate_unit_m=1e-3)
