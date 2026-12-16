# performance: how well does the visual-read model work?

These scripts measure how often the model agrees with the visual read, overall and in subgroups (site, diagnosis, age, sex, APOE). The model calls a scan positive when its output is 0.5 or higher.

You usually don't run them one by one. [run_visual-read-analysis.sh](../../sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh) runs most of them on a finished model, and Snakemake runs it for you (see the main [README](../../README.md)).

| Script | What it answers | Run by |
|---|---|---|
| [performance_summary_visual_read.py](performance_summary_visual_read.py) | The headline numbers: AUC, agreement, Model − / Read + and Model + / Read − counts. | run_visual-read-analysis.sh |
| [plot_visual_read_results.py](plot_visual_read_results.py) | Class balance, and how the model's calls line up with the visual read, for one set. | Snakemake (evaluation) |
| [plot_cv_summary.py](plot_cv_summary.py) | Results across the cross-validation folds. | Snakemake (training) |
| [site_breakdown_visual_read.py](site_breakdown_visual_read.py) | Results per site. | run_visual-read-analysis.sh |
| [analyze_subgroup_performance_visual_read.py](analyze_subgroup_performance_visual_read.py) | Does the model work equally well across diagnosis, age, sex and APOE groups? | run_visual-read-analysis.sh |
| [regress_model_output_visual_read.py](regress_model_output_visual_read.py) | At the same visual read and the same amount of tau, do other things (Centiloid, APOE, diagnosis) still push the model output up or down? | run_visual-read-analysis.sh |
| [performance_without_adrc_cohorts_visual_read.py](performance_without_adrc_cohorts_visual_read.py) | Could the same person under two IDs (NACC/SCAN, OASIS-3, ADNI share ADRC volunteers) inflate the test results? Recomputes them without NACC/OASIS-3, and without all three. | by hand |
| [compare_model_vs_suvr_threshold.py](compare_model_vs_suvr_threshold.py) | Does the model do better than a simple SUVR cut-off (the published CenTauR cut-off, or one fitted on the training scans)? | run_visual-read-analysis.sh |

**Outputs** go into the run folder: `<run>/analysis/test/performance/` for the held-out test set, `<run>/analysis/<set>/performance/` for each external set (e.g. `avid`, `oasis`). Outputs that compare test and an external set side by side go in the external set's folder.
