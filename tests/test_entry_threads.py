"""The Space's entry (app.py) leaves the page's process with one math thread: the OMP / MKL / OpenBLAS variables are set to 1 by
its first statements, before anything imports numpy, torch or the page stack, and ``torch.set_num_threads(1)`` follows the
torch import, so that ZeroGPU's fork of the GPU worker finds no intra-op pool in the parent."""
import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def _entry():
    with open(os.path.join(ROOT, "app.py")) as f:
        return ast.parse(f.read()).body


def _imports(node):
    return [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else \
           [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) else []


def _env_loop(node):
    """True for ``for v in (<the three variables>): os.environ[v] = "1"``."""
    if not (isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple)):
        return False
    names = tuple(e.value for e in node.iter.elts if isinstance(e, ast.Constant))
    (stmt,) = node.body
    ok = isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and stmt.value.value == "1"
    return names == VARS and ok


def test_the_entrys_first_statements_set_the_thread_variables_before_any_other_import():
    body = _entry()
    body = body[1:] if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else body     # the docstring
    first = next(i for i, n in enumerate(body) if _env_loop(n))
    before = [m for n in body[:first] for m in _imports(n)]
    assert before == ["os"], f"imports ahead of the thread variables: {before} (line {body[first].lineno})"
    assert not any(not isinstance(n, (ast.Import, ast.Expr)) for n in body[:first]), "code ahead of the thread variables"


def test_the_entry_sets_torch_to_one_thread_right_after_importing_it():
    body = _entry()
    at = next(i for i, n in enumerate(body) if _imports(n) == ["torch"])
    call = body[at + 1]
    assert isinstance(call, ast.Expr) and ast.unparse(call.value) == "torch.set_num_threads(1)"


def test_importing_the_entry_leaves_one_torch_thread_and_the_variables_at_one():
    env = {k: v for k, v in os.environ.items() if k not in VARS}
    env.update(JAX_PLATFORMS="cpu", DISCO_BACKEND="torch")
    code = "import sys; sys.path.insert(0, %r); import app, os, torch; print(torch.get_num_threads(), *(os.environ[v] for v in %r))" % (ROOT, VARS)
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["1", "1", "1", "1"], out.stdout
