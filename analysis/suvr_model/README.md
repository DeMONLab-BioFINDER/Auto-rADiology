# suvr_model: figures for the regional SUVR model

The regional SUVR model predicts tau SUVR in four regions (meta-temporal, mesial temporal, temporoparietal, frontal) straight from the scan. These scripts plot how close the predictions are to the measured SUVR.

| Script | What it shows | Run by |
|---|---|---|
| [plot_heldout_test_results.py](plot_heldout_test_results.py) | Predicted vs measured SUVR on the held-out test set: scatter plots with correlations, and Bland-Altman plots (the difference against the mean). | [submit_mse-final-47.sh](../../sbatch_scripts/submit_mse-final-47.sh) |
| [plot_unseen_validation_results.py](plot_unseen_validation_results.py) | The same on an external set the model never saw (AVID). | [submit_val_AVID_unseen.sh](../../sbatch_scripts/submit_val_AVID_unseen.sh) |

The sbatch scripts call these at the end, so you normally don't run them yourself.

**Outputs** go into the run folder of the model.

To check whether the error is larger in some groups (age, site, diagnosis, sex, APOE), see `analyze_bias_significance.py` in [performance/](../performance/README.md).
