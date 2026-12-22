# OHBM 2027 abstract

"Automating tau-PET visual reads with deep learning", submitted 14 Dec 2026 (abstract #1204).
The submitted text is in Notion ("OHBM 2027 abstract final").

**Code version:** git tag `ohbm2027-abstract` (commit 5977c7d, 14 Dec 2026). Since then the scripts have moved
from `results_plotting/` to `analysis/<topic>/`. The tests in `tests/` show that the moved code gives the same
numbers.

**Model and data:** the noOASIS run, `<proj>/results/visual_read/snakemake/tau_T1MNI_pts-attention-noOASIS-final` on Berzelius.
- Training cohorts: ADNI, A4, NACC, HABS and Geneva, split 80/20 into training and held-out test.
- External set: OASIS-3, left out entirely.
- Input: MNI images (`tau_T1MNI_pts`); attention pooling; a scan is called positive when the probability is above 0.5.

## How to make everything again

From the repository root on Berzelius (`pip install -e .` done once in `ai-pet`):

```bash
# 1. Model, evaluation on the test set and OASIS-3, all analyses, occlusion group maps
#    (workflow/config.yaml as committed: exclude OASIS). Snakemake has its own environment; its jobs use ai-pet.
module load Miniforge3/25.3.1-0 && mamba activate snakemake
snakemake --profile workflow/profiles/berzelius

# steps 2-3 in ai-pet
mamba activate ai-pet

# 2. Figure 2's top row: SUVR difference, read-positive minus read-negative
python analysis/voxelwise/voxelwise_visual_read.py --pkl_dir /proj/berzelius-2024-156/dataset/tau-PET/tau_T1MNI \
    --ref_mask <data>/masks/voi_CerebGry_tau_2mm.nii

# 3. Figure 2 (the command used for the submitted figure, from the shell history)
python analysis/ohbm2027/ohbm_figure_occlusion.py <run> --with_shares --centaur_dir <data>/masks \
    --outlines universal --tau_min 0.25 \
    --tau_mean <proj>/results/checks/voxelwise/suvr_voi_CerebGry_tau_2mm/difference_read_pos_minus_neg.nii.gz
```

Figure 1 comes out of step 1: the analysis driver runs `ohbm_figure1.py --sets avid` for each external set, which
gives `figure1_oasis.png`.

## Where each part of the abstract comes from

`<run>` = the run folder above.
- **Test-set** files: `<run>/analysis/test/<topic>/` (topic = the script's folder, e.g. `performance`, `discordant`).
- **OASIS-3** files: `<run>/analysis/oasis/<topic>/`. Files that show test and OASIS-3 side by side (e.g. Figure 1) are there too.
- `--sets avid` and the row `avid` in the tables mean "the external set" (here OASIS-3): the scripts use the name
  `avid` for any external set.
- **Occlusion** files: `<run>/analysis/test/occlusion/` and `<run>/analysis/oasis/occlusion/` (the per-scan maps stay in `<run>/validation/visualization/occlusion_all_*/`).

| In the abstract | Script | File, columns |
| --- | --- | --- |
| **Figure 1** | `ohbm2027/ohbm_figure1.py <run> --sets avid --ext_dataset OASIS_unseen --ext_demo_csv ../data/demo_OASIS_unseen.csv` | `<run>/analysis/oasis/ohbm2027/figure1_oasis.png`; panel C's numbers in `figure1_oasis_numbers.csv` |
| **Figure 2** | `ohbm2027/ohbm_figure_occlusion.py --with_shares --outlines universal --tau_min 0.25` | `<run>/analysis/oasis/ohbm2027/figure_occlusion.png` |
| n per cohort (1,865 training cohorts; OASIS-3 414) | `dataset/describe_dataset.py` | `<run>/analysis/<set>/dataset/dataset_description/` (before 16 Dec 2026: `<proj>/results/dataset_description*/`) |
| AUC with 95% CI, κ (test 0.96, κ 0.81; OASIS-3 0.99, κ 0.87) | `performance/performance_summary_visual_read.py` | `performance_summary.csv`: `auc`, `auc_lo`, `auc_hi`, `kappa` (in `performance/performance_summary/`; OASIS-3: row `avid` in the oasis folder's copy) |
| AUC difference, model minus Meta Temporal SUVR (0.05; 0.06) | `performance/performance_summary_visual_read.py` | `performance_summary.csv`: `auc_model_minus_suvr`, `auc_diff_lo`, `auc_diff_hi`. `visual_read_model_vs_suvr_threshold.csv` (`auc_diff`) has the same difference from its own bootstrap; both round to the abstract's values |
| Positive agreement, model vs threshold (76% vs 73%, p=0.66; 84% vs 75%, p=0.18) | `performance/compare_model_vs_suvr_threshold.py` | `visual_read_model_vs_suvr_threshold.csv`, region MetaTemporal, group All, rules `Model` and `CTRz 2`: `sensitivity`, `mcnemar_p_sensitivity` |
| Read-negative scans called positive (2 vs 8, p=0.07; 3 vs 23, p<0.001) | same | same rows: (1 − `specificity`) × the number of read-negative scans (test 268, OASIS-3 363), `mcnemar_p_specificity` |
| Borderline scans, CenTauRz 1–3 (95% vs 72%, p<0.001; test 85% vs 78%, p=0.18) | `ohbm2027/ohbm_figure1.py` | `<run>/analysis/oasis/ohbm2027/figure1_oasis_borderline_test.csv` and `<run>/analysis/test/ohbm2027/figure1_borderline_test.csv`, band `primary: CenTauRz 1-3`: `model`, `cutoff`, `mcnemar_p` |
| Discordant counts (25/27 Model − / Read +; 8/11) | `performance/performance_summary_visual_read.py` | `performance_summary.csv`: `Model - / Read +`, `Model + / Read -` |
| Regional SUVR of discordant scans (Fig. 1D) | `ohbm2027/ohbm_figure1.py` (numbers also from `discordant/regional_suvr_by_group.py`) | `regional_suvr_by_group.csv` |
| Odds ratios: amyloid, APOE ε4, cognitively impaired (test 0.06, 0.23, 0.18; OASIS-3 0.09, 0.12, 0.11) | `discordant/plot_discordant_findings.py` | `visual_read_discordant_effect_sizes.csv`, comparison `Model − / Read + vs Model + / Read +`, characteristics `Amyloid positive`, `APOE ε4 carrier`, `MCI or dementia (vs CU)` (= "cognitively impaired"): `odds_ratio`, `ci_lo`, `ci_hi`, `fisher_p` |
| Amyloid-negative read-positive scans (Fig. 1E) | `ohbm2027/ohbm_figure1.py` (details: `discordant/amyloid_negative_read_positive.py`) | `<run>/analysis/<set>/discordant/amyloid_negative_read_positive/` |
| Evidence share per CenTauR ROI, concordant positive vs negative (p<0.001; Fig. 2B) | `occlusion/occlusion_group_maps.py` | `occlusion/centaur_shares_by_group.csv` (medians per group; `volume share` row = the ROI's share of the cortex), `centaur_share_tests.csv`, comparison `TP vs TN` (TP = Model + / Read +, TN = Model − / Read −) |

### Checked against the real results

16 Dec 2026: every number in the table above was compared with the files in the noOASIS run on Berzelius and
matches the submitted abstract (after rounding). The Figure 2 command is the one in the shell history.
