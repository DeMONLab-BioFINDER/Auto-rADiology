"""Run the repo's entry scripts the way the workflow does, inside a throw-away test project.

A test project has the same layout as the project folder on Berzelius:

    <project>/Auto-rADiology/   a copy of this repo's code (archive/, .git/, .venv/ left out)
    <project>/data/             fake data (tests/fake_data.py)
    <project>/results/          every output

Scripts find data/ and results/ relative to their own location, so with this layout they run unmodified and
cannot write anywhere near the real results. Two things differ from a real run, so the numbers repeat exactly:
the GPU (CUDA / Apple MPS) is never used, and PyTorch is asked for deterministic algorithms.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.fake_data import make_fake_project

REPO = Path(__file__).resolve().parent.parent
_SKIP = shutil.ignore_patterns(".git", ".venv", "archive", "__pycache__", ".pytest_cache", "data", "results",
                               "figures", "*.pt", "*.pkl", "*.nii*")

# Python scripts start through this, so the CPU-only switch is in place before the script imports anything
_BOOTSTRAP = r"""
import runpy, sys, torch
torch.use_deterministic_algorithms(True, warn_only=True)
script = sys.argv[1]
here = str(__import__('pathlib').Path(script).resolve().parent)
sys.path[:0] = [here] if here.endswith('results_plotting') else []
import src.utils as utils
utils.get_device = lambda *a, **k: torch.device('cpu')
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
"""


def make_test_project(root):
    """Lay out <root> like the real project folder; return (code folder, data folder)."""
    root = Path(root)
    code = root / "Auto-rADiology"
    shutil.copytree(REPO, code, ignore=_SKIP)
    data = make_fake_project(root)
    (root / "results").mkdir(exist_ok=True)
    return code, data


def _env(code):
    return {**os.environ,
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",  # `python` = this one
            "PYTHONPATH": str(code), "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def _run(cmd, code, env, timeout):
    res = subprocess.run(cmd, cwd=code, env=env, capture_output=True, text=True, timeout=timeout)
    out = res.stdout + res.stderr
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:4]))} ... failed (exit {res.returncode}):\n{out[-4000:]}")
    return out


def run_python(code, script, *args, timeout=900):
    """`python <script> <args>` from the code folder, CPU only. Returns the printed output."""
    return _run([sys.executable, "-c", _BOOTSTRAP, script, *map(str, args)], code, _env(code), timeout)


def run_bash(code, script, *args, env=None, timeout=1800):
    """`bash <script> <args>` from the code folder (its `python` calls use this interpreter)."""
    return _run(["bash", script, *map(str, args)], code, {**_env(code), **(env or {})}, timeout)
