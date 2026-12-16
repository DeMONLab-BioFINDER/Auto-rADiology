"""Same results: the whole experiment on fake data must give exactly the numbers saved in tests/golden/.

Any refactor that changes a split, a prediction, a statistic or a table shows up here. If a change is
*meant* to change results, rerun with `pytest -m slow --update-golden` and say why in the commit message.
"""
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GOLDEN = Path(__file__).parent / "golden"
FILE_LIST = GOLDEN / "all_output_files.txt"   # every file the run writes (figures, maps, viewers too)
TIMING = {"minutes"}                          # how long a step took (voxelwise summary.csv): not a result
DATED = re.compile(r"\d{8}_\d{4,6}")           # names with the date/time of the run in them
pytestmark = pytest.mark.slow


def _csvs(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.csv"))


def _all_files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                  if p.is_file() and not DATED.search(p.name))


def _compare(new, old):
    """'' if the two tables match (numbers to ~6 significant digits), else what differs."""
    tables = []
    for f in (new, old):
        try:
            tables.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:      # a script wrote an empty file (nothing to list)
            tables.append(None)
    a, b = tables
    if a is None or b is None:
        return "" if a is None and b is None else "empty in one run, not in the other"
    if list(a.columns) != list(b.columns):
        return f"columns {list(b.columns)} -> {list(a.columns)}"
    if a.shape != b.shape:
        return f"shape {b.shape} -> {a.shape}"
    for c in a.columns.difference(TIMING, sort=False):
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=1e-6, atol=1e-9, equal_nan=True)
        else:
            same = ((x.astype(object).where(x.notna(), "<blank>").astype(str)
                     == y.astype(object).where(y.notna(), "<blank>").astype(str))).to_numpy()
        if not same.all():
            i = int(np.flatnonzero(~same)[0])
            return f"column {c!r}, row {i}: {y.iloc[i]!r} -> {x.iloc[i]!r} ({(~same).sum()} rows differ)"
    return ""


def test_every_analysis_step_runs(pipeline):
    """run_visual-read-analysis.sh lists failed steps at the end instead of stopping; there must be none."""
    failed = [line for line in pipeline["analysis_log"].splitlines() if line.startswith("FAILED steps")]
    assert not failed, failed[0]


def test_every_followup_step_runs(pipeline):
    """Same for run_discordant-followup.sh, which ends with 'All steps ran.' or 'FAILED / skipped: ...'."""
    log = pipeline["followup_log"]
    assert "All steps ran." in log, next((l for l in log.splitlines() if l.startswith("FAILED")), log[-2000:])


def test_same_output_files(pipeline, request):
    """Every figure, map and viewer is still written, under the same name (contents: CSVs only, below)."""
    files = _all_files(pipeline["results"])
    if request.config.getoption("--update-golden"):
        GOLDEN.mkdir(exist_ok=True)
        FILE_LIST.write_text("\n".join(files) + "\n")
        pytest.skip(f"Saved the list of {len(files)} output files")
    old = FILE_LIST.read_text().split()
    missing, new = sorted(set(old) - set(files)), sorted(set(files) - set(old))
    assert not (missing or new), (f"{len(missing)} file(s) no longer written, {len(new)} new:\n"
                                  + "\n".join([f"missing: {f}" for f in missing] + [f"new: {f}" for f in new]))


def test_results_match_golden(pipeline, request):
    results = pipeline["results"]
    if request.config.getoption("--update-golden"):
        for old in _csvs(GOLDEN) if GOLDEN.exists() else []:
            (GOLDEN / old).unlink()
        for rel in _csvs(results):
            (GOLDEN / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(results / rel, GOLDEN / rel)
        pytest.skip(f"Saved {len(_csvs(GOLDEN))} expected-result files to {GOLDEN}")
    assert GOLDEN.exists(), "No tests/golden/ yet: run `pytest -m slow --update-golden` once on the current code"

    new, old = set(_csvs(results)), set(_csvs(GOLDEN))
    problems = [f"missing (no longer written): {f}" for f in sorted(old - new)]
    problems += [f"new file (not in golden): {f}" for f in sorted(new - old)]
    for rel in sorted(new & old):
        diff = _compare(results / rel, GOLDEN / rel)
        if diff:
            problems.append(f"{rel}: {diff}")
    assert not problems, f"{len(problems)} result file(s) changed:\n" + "\n".join(problems)
