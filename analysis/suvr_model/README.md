# suvr_model: figures for the regional SUVR model

The regional SUVR model predicts tau SUVR in four regions (meta-temporal, mesial temporal, temporoparietal, frontal) straight from the scan. These scripts plot how close the predictions are to the measured SUVR.

| Script | What it shows | Run by |
|---|---|---|
| [plot_heldout_test_results.py](plot_heldout_test_results.py) | Predicted vs measured SUVR on the held-out test set: scatter plots with correlations, and Bland-Altman plots (the difference against the mean). | [submit_suvr-final.sh](../../sbatch_scripts/suvr/train/submit_suvr-final.sh) |
| [plot_unseen_validation_results.py](plot_unseen_validation_results.py) | The same on an external set the model never saw (AVID). | [submit_suvr-val-AVID.sh](../../sbatch_scripts/suvr/train/submit_suvr-val-AVID.sh) |
| [analyze_bias_significance.py](analyze_bias_significance.py) | Is the prediction error larger in some groups (age, site, diagnosis, sex, APOE)? | by hand: `python analysis/suvr_model/analyze_bias_significance.py --run_dir <run>` |

The sbatch scripts call the two plotting scripts at the end, so you normally don't run those yourself.

**Outputs** go into the run folder of the model.
