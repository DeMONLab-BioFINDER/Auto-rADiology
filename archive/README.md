# archive/

Code that is no longer part of the active workflow (the Snakemake pipeline in `workflow/` and the scripts in
`sbatch_scripts/`), kept for reference. Folders mirror where each file used to live.

Archived files are **not maintained** and may not run from here: many import `plot_utils.py`, which has since been
split into `analysis/common/` (style, paths, stats, centaur, subgroups, panels). To use one again, move it into the
matching `analysis/<topic>/` folder, change its imports to `from analysis.common.<module> import ...`, and check it
still works.

| Folder | What | Why archived |
| --- | --- | --- |
| `run_ensemble_eval.py`, `run_predict_split.py` | 5-fold ensemble / test-time augmentation evaluation; predictions for one split | Ensemble dropped (too expensive for occlusion); not called by any workflow |
| `results_plotting/` | One-off analyses: threshold, seed, CV-run and AUC comparisons, SUVR cut-offs, early OHBM agreement figure, SUVR / visual-read distribution plots, focal tau, occlusion vs tau | Not in the thesis analysis plan, superseded, or exploratory checks with null results |
| `scripts/` | Image QC checks (geometry, intensity units, sharpness, head mask, T1 rotation, template alignment), occlusion PNG redraw | One-off data checks, finished Oct–Nov 2026 |
| `src/distrib.py` | Multi-GPU (DDP) helpers | Never imported |
| `sbatch_scripts/` | Training variants not adopted (subset, class/site-balanced, weighted, single-split, final with validation set, ensemble), occlusion benchmarks, QC and data-conversion jobs | Superseded by the Snakemake pipeline and the final recipe |
| `sbatch_scripts/pre_2026-09/` | Scripts from before the current pipeline (different model and datasets) | Previously `sbatch_scripts/archive/` |
