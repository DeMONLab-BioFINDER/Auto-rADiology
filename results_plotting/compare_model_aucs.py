#!/usr/bin/env python3
"""Do two models order the scans differently well? Paired AUC comparison on the same scans.

For every pair of runs and each set (held-out test, external set): AUC of each model, the AUC difference with a
paired bootstrap 95% CI (the same scans resampled for both models, so per-scan difficulty is shared), and a
bootstrap p-value (two-sided: twice the share of resamples on the other side of zero). Same resampling convention
as the other AUC CIs in the repo (plot_utils.bootstrap_auc_ci; e.g. the model vs meta-temporal SUVR difference).
Only scans scored by both models are used (inner join on ID); the counts are printed so a mismatch is visible.

Usage:
    python results_plotting/compare_model_aucs.py --runs "MNI attention=<run>" "Template attention=<run>" \\
        "2 mm average=<run>" [--ext_dataset AVID_unseen] [--n_boot 5000]
Outputs (no IDs; default <proj_path>/results/model_auc_comparison/, outside the repo): auc_pairs.csv
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from plot_utils import resolve_predictions_csv


def load(run: Path, dataset: str) -> pd.DataFrame:
    path, _ = resolve_predictions_csv(run, dataset)
    d = pd.read_csv(path).rename(columns={"ID_ind": "ID"})
    return d[["ID", "y", "prob"]]


def paired(y, a, b, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    diffs = []
    for idx in rng.integers(0, len(y), size=(n_boot, len(y))):
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return lo, hi, max(p, 1 / len(diffs))


def main(args):
    runs = {}
    for item in args.runs:
        label, path = item.split("=", 1)
        runs[label.strip()] = Path(path).expanduser().resolve()
    sets = {"Held-out test": "Gothenburg", args.ext_dataset.removesuffix("_unseen"): args.ext_dataset}
    rows = []
    for set_name, dataset in sets.items():
        preds = {k: load(v, dataset) for k, v in runs.items()}
        for (la, da), (lb, db) in itertools.combinations(preds.items(), 2):
            m = da.merge(db, on="ID", suffixes=("_a", "_b"))
            if not (m["y_a"] == m["y_b"]).all():
                raise SystemExit(f"{set_name}: {la} and {lb} disagree on the visual read of some scans")
            y, a, b = m["y_a"].to_numpy(), m["prob_a"].to_numpy(), m["prob_b"].to_numpy()
            lo, hi, p = paired(y, a, b, args.n_boot)
            rows.append({"set": set_name, "model A": la, "model B": lb, "n": len(m),
                         "n only A / only B": f"{len(da) - len(m)} / {len(db) - len(m)}",
                         "AUC A": round(roc_auc_score(y, a), 3), "AUC B": round(roc_auc_score(y, b), 3),
                         "A - B": round(roc_auc_score(y, a) - roc_auc_score(y, b), 3),
                         "CI low": round(lo, 3), "CI high": round(hi, 3), "p (bootstrap)": round(p, 4)})
    out = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "auc_pairs.csv", index=False)
    print(out.to_string(index=False))
    print(f"\n{args.n_boot} paired bootstrap resamples per comparison. Saved {out_dir / 'auc_pairs.csv'}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help='"label=<final run folder>" per model')
    p.add_argument("--ext_dataset", default="AVID_unseen")
    p.add_argument("--n_boot", type=int, default=5000)
    p.add_argument("--out_dir", default=str(repo.parent / "results" / "model_auc_comparison"))
    main(p.parse_args())
