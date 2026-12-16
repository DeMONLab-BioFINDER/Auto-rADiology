"""Fixed places, relative to this repository (no matter where a script sits in it).

On Berzelius: <proj>/Auto-rADiology (REPO), <proj>/data, <proj>/results (outside the repository, on purpose:
no data or results inside the code folder).
"""
from pathlib import Path

from analysis.common.style import external_name

REPO = Path(__file__).resolve().parents[2]
PROJ = REPO.parent


def find_demo_csv() -> Path | None:
    demo_candidates = [
        REPO / "data" / "demo.csv",
        PROJ / "data" / "demo.csv",
    ]
    return next((p for p in demo_candidates if p.exists()), None)


def resolve_path(path_value: str | None, fallback_fn) -> Path | None:
    """A CLI-supplied path wins; otherwise fall back to auto-detection (e.g. find_demo_csv).
    Used for demographics CSVs that don't live at the default data/demo.csv (e.g. a
    dataset-specific file like demo_test_subset_tau_raw.csv on the cluster)."""
    if path_value:
        return Path(path_value).expanduser().resolve()
    return fallback_fn()


def resolve_existing_path(candidates, label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    searched = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {label}. Checked:\n{searched}")


def external_figures_dir(run_dir: Path, dataset: str) -> Path:
    """Figure folder of an external set: <run_dir>/validation/figures_<set>, e.g. figures_avid for AVID_unseen
    (each external set its own folder, so several external sets never overwrite each other)."""
    return Path(run_dir) / "validation" / f"figures_{external_name(dataset).lower()}"


def resolve_predictions_csv(run_dir: Path, dataset: str) -> tuple[Path, Path]:
    """(predictions csv, figure output dir) for a run, with the same priority as the other
    analysis scripts: a run_val.py zero-shot external validation result first (figures to
    <run_dir>/validation/figures_<set>), then the run's own held-out test result (figures to
    <run_dir>/figures)."""
    zeroshot = sorted((run_dir / "validation").glob(f"External_validation_{dataset}__*_zeroshot_results.csv"))
    if zeroshot:
        return zeroshot[0], external_figures_dir(run_dir, dataset)
    preds_path = resolve_existing_path(
        [
            run_dir / "validation" / dataset / f"Test_{dataset}_results.csv",
            run_dir / "evaluation" / dataset / f"Eval_{dataset}_results.csv",
        ],
        "predictions csv",
    )
    return preds_path, run_dir / "figures"
