"""Fixed places, relative to this repository (no matter where a script sits in it).

On Berzelius: <proj>/Auto-rADiology (REPO), <proj>/data, <proj>/results (outside the repository, on purpose:
no data or results inside the code folder).
"""
import re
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


def set_folder(dataset: str | None) -> str:
    """Folder name of a set: 'test' for the run's own held-out test set (dataset Gothenburg or none), else the
    external set's short name in lower case (AVID_unseen -> avid, OASIS_unseen -> oasis)."""
    if not dataset or dataset == "Gothenburg":
        return "test"
    return external_name(dataset).lower()


def analysis_dir(run_dir: Path, set_name: str, topic: str) -> Path:
    """Where an analysis of one set of one run goes: <run_dir>/analysis/<set>/<topic>.

    One rule for every script: a script in analysis/<topic>/ writes to <run>/analysis/<set>/<topic>/, so each set
    of each model has its own folder and nothing is shared between models or sets (test and external sets are
    never pooled). <set> = set_folder(): test, avid, oasis, ..."""
    return Path(run_dir) / "analysis" / set_name / topic


def external_figures_dir(run_dir: Path, dataset: str, topic: str) -> Path:
    """Output folder of an external set for one topic: <run_dir>/analysis/<set>/<topic>, e.g. analysis/avid/performance."""
    return analysis_dir(run_dir, set_folder(dataset), topic)


def test_figures_dir(run_dir: Path, topic: str) -> Path:
    """Output folder of the run's held-out test set for one topic: <run_dir>/analysis/test/<topic>."""
    return analysis_dir(run_dir, "test", topic)


def occlusion_group_dir(occlusion_folder: Path) -> Path:
    """Where the group maps of a per-scan occlusion folder go.

    The per-scan maps stay in <run>/validation/visualization/occlusion_all_[<dataset>_]logit_..., written by run_vis.py;
    their group maps (occlusion_group_maps.py) go to <run>/analysis/<set>/occlusion. A folder elsewhere (e.g. a few
    chosen cases) keeps them inside itself, in group_maps/."""
    occ = Path(occlusion_folder)
    m = re.match(r"occlusion_all_(?:(.+?_unseen)_)?logit_", occ.name)
    if m and occ.parent.name == "visualization" and occ.parent.parent.name == "validation":
        return analysis_dir(occ.parent.parent.parent, set_folder(m.group(1)), "occlusion")
    return occ / "group_maps"


def resolve_predictions_csv(run_dir: Path, dataset: str, topic: str = "performance") -> tuple[Path, Path]:
    """(predictions csv, output dir) for a run, with the same priority as the other analysis scripts: a run_val.py
    zero-shot external validation result first (output to <run_dir>/analysis/<set>/<topic>), then the run's own
    held-out test result (output to <run_dir>/analysis/test/<topic>)."""
    zeroshot = sorted((run_dir / "validation").glob(f"External_validation_{dataset}__*_zeroshot_results.csv"))
    if zeroshot:
        return zeroshot[0], external_figures_dir(run_dir, dataset, topic)
    preds_path = resolve_existing_path(
        [
            run_dir / "validation" / dataset / f"Test_{dataset}_results.csv",
            run_dir / "evaluation" / dataset / f"Eval_{dataset}_results.csv",
        ],
        "predictions csv",
    )
    return preds_path, test_figures_dir(run_dir, topic)
