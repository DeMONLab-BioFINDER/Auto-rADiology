#!/usr/bin/env python3
"""Does possible cross-cohort duplication inflate the held-out test results?

Some people may be in more than one ADRC-linked cohort (NACC/SCAN, OASIS-3, ADNI) under different IDs.
The split keeps one ID on one side, but cannot see that two IDs are the same person, so one copy could be
in training and the other in the test set. Data use agreements do not allow linking records to find them,
so instead this recomputes the test results on subsets where such a "twin" in training is impossible or
less likely, with the already trained model (no retraining):

    all             the full held-out test set (= performance_summary.csv, row test)
    no NACC/OASIS   test scans from NACC and OASIS-3 removed (the most likely overlap: the Knight ADRC,
                    source of OASIS-3, also sends scans to NACC/SCAN)
    no ADRC-linked  only test scans from the other cohorts (A4, Geneva, HABS): ADNI also removed

If the numbers stay close to "all", duplicates were not inflating them. Subsets have a different mix of people
(A4 and HABS are mostly cognitively unimpaired, few read +), so compare agreement within read + and within
read - and look at the CIs, not only AUC. This is a check, not a different result: the paper still reports "all".

Usage:
    python analysis/performance/performance_without_adrc_cohorts_visual_read.py <final_run_dir> [--demo_csv data/demo.csv]
Outputs (<run_dir>/analysis/test/performance/performance_without_adrc/; no IDs):
    performance_without_adrc.csv   one row per subset, same columns as performance_summary.csv
    sites_per_subset.csv           which cohorts (and how many test scans) are in each subset
"""
import argparse
from pathlib import Path

import pandas as pd

from analysis.performance.performance_summary_visual_read import load_set, summarise
from analysis.common.paths import analysis_dir

# Matched on the start of the site name, case ignored (so "OASIS", "OASIS3", "OASIS-3" all count).
NACC_OASIS = ("NACC", "OASIS")
ADRC_LINKED = ("NACC", "OASIS", "ADNI")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="Final visual-read run directory.")
    p.add_argument("--dataset", default="Gothenburg")
    p.add_argument("--demo_csv", default=None, help="Demographics of the test set (default data/demo.csv).")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def starts_with_any(site: pd.Series, prefixes) -> pd.Series:
    s = site.astype(str).str.upper()
    return s.apply(lambda x: x.startswith(tuple(p.upper() for p in prefixes)))


def main():
    args = parse_args()
    run = Path(args.run_dir).resolve()
    out = Path(args.out_dir) if args.out_dir else analysis_dir(run, "test", "performance") / "performance_without_adrc"
    out.mkdir(parents=True, exist_ok=True)

    args.ext_dataset, args.ext_demo_csv = None, None  # load_set reads these only for the external set
    test = load_set(run, "test", args)
    if test["site"].isna().any():
        raise SystemExit("Some test scans have no site - fix the demographics csv first.")

    subsets = {
        "all": test,
        "no NACC/OASIS": test[~starts_with_any(test["site"], NACC_OASIS)],
        "no ADRC-linked": test[~starts_with_any(test["site"], ADRC_LINKED)],
    }

    rows, site_rows = {}, []
    for name, d in subsets.items():
        for site, n in d["site"].value_counts().sort_index().items():
            site_rows.append({"subset": name, "site": site, "n_test_scans": int(n)})
        if d["y"].nunique() < 2:
            print(f"[skip] {name}: only one read class left (n = {len(d)})")
            continue
        rows[name] = summarise(d, args.n_boot)
    summary = pd.DataFrame(rows).T
    summary.index.name = "subset"
    summary.to_csv(out / "performance_without_adrc.csv")
    pd.DataFrame(site_rows).to_csv(out / "sites_per_subset.csv", index=False)

    print("Cohorts in each subset (test scans):")
    for name in subsets:
        sites = [f"{r['site']} {r['n_test_scans']}" for r in site_rows if r["subset"] == name]
        print(f"  {name:15s} {', '.join(sites)}")
    print()
    for name, r in summary.iterrows():
        print(f"{name} (n = {int(r['n'])}: {int(r['read +'])} read +, {int(r['read -'])} read -)")
        print(f"  AUC {r['auc']:.3f} [{r['auc_lo']:.3f}-{r['auc_hi']:.3f}]   "
              f"kappa {r['kappa']:.3f} [{r['kappa_lo']:.3f}-{r['kappa_hi']:.3f}]")
        for m in ["agreement read +", "agreement read -", "ppv"]:
            print(f"  {m:17s} {100 * r[m]:5.1f}% [{100 * r[f'{m}_lo']:.1f}-{100 * r[f'{m}_hi']:.1f}]")
        print(f"  Model + / Read - {int(r['Model + / Read -'])}   Model - / Read + {int(r['Model - / Read +'])}\n")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
