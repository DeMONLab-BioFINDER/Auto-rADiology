# Auto-rADiology

Deep learning on tau-PET scans ([18F]flortaucipir), straight from the PET image, without MRI. Two models share
one training pipeline (`run.py` and a 3D CNN, `CNN3D`); only the targets differ:

1. **Visual-read classifier** (main model): reproduces the expert visual read of a tau-PET scan (positive /
   negative) as done for clinical trials, with the FDA/EMA-approved reading method. A scan is called positive when
   the model's probability is above 0.5. Submitted as an OHBM 2027 abstract; see
   [analysis/ohbm2027/README.md](analysis/ohbm2027/README.md).
2. **Regional SUVR regressor**: predicts tau-PET SUVR in four CenTauR regions (Meta Temporal, Mesial Temporal,
   Temporo-Parietal, Frontal). The first version is finished (see [The regional SUVR model](#the-regional-suvr-model));
   more is planned.

The repository holds code only: no images, demographics or results.

## Setup

The code was developed on NSC's Berzelius cluster (SLURM, GPU) and runs anywhere with the conda environment:

```bash
conda env create -f environment_Berzelius.yml
conda activate ai-pet
pip install -e .        # once, from the repository root: makes src/ and analysis/ importable from any script
```

Python 3.10, PyTorch, MONAI, pandas, scikit-learn, statsmodels, SciPy, nibabel, nilearn, matplotlib / seaborn.

## Folders

The code expects a project folder with the data and results next to the repository, never inside it:

```text
<proj>/
├── Auto-rADiology/   this repository
├── data/             images and tables (see Data)
└── results/          one folder per run, written by the code
```

| In this repository | What |
| --- | --- |
| [run.py](run.py) | Train a model: train/test split, k-fold cross-validation (`--run_kfold_cv`), hyperparameter tuning (`--tune`, not used so far) |
| [run_val.py](run_val.py) | Evaluate a trained model on an external set, as it is (zero-shot) |
| [run_vis.py](run_vis.py) | Occlusion maps: which parts of a scan drive the model's output |
| [src/](src/) | The pipeline: arguments (`params.py`), data loading (`data.py`), splits with leakage checks (`splits.py`), model (`models.py`), training (`train.py`), cross-validation (`cv.py`), checkpoints, occlusion (`vis.py`) |
| [workflow/](workflow/) | Snakemake: the whole visual-read experiment, from training to figures |
| [sbatch_scripts/](sbatch_scripts/) | SLURM jobs on Berzelius (single steps, and the analysis drivers) |
| [analysis/](analysis/) | Analyses and figures, one folder per topic: `performance`, `confidence`, `discordant`, `occlusion`, `voxelwise`, `dataset`, `viewers`, `suvr_model`, `ohbm2027`; shared helpers in `common`. Each folder has a README saying what its scripts answer and how they are run |
| [scripts/](scripts/) | One-off data preparation (raw images to cached tensors) |
| [tests/](tests/) | Tests on fake data (see Tests) |
| [archive/](archive/) | Code no longer in use, kept for reference ([archive/README.md](archive/README.md)) |

## Data

Not included. `--input_path` (default `<proj>/data`) points to a folder with:

- `demo.csv`: one row per scan of the training cohorts, with `ID`, `sID` (participant), `site` (cohort),
  `visual_read` (0/1), `CL` (Centiloid), `age`, `gender`, `dx`, `apoe`, `amyloid_status`, and the regional SUVRs
  `Universal`, `MesialTemporal`, `MetaTemporal`, `TemporoParietal`, `Frontal`.
- `demo_<set>.csv`: the same for each external set, e.g. `demo_AVID_unseen.csv`.
- `<data_type>/tau_batch_*.pt` and `tau_pt_manifest.json`: the images as preprocessed tensors, in batches indexed
  by `ID`. `<data_type>` is the input version, e.g. `tau_T1MNI_pts` (MNI space, used for the main models) or
  `tau_raw_2mm_pts` (native space). Made from the original images with
  [scripts/convert_tau_pkl_to_pt.py](scripts/convert_tau_pkl_to_pt.py), so that the MONAI preprocessing runs once on
  the CPU, not during training. Without these files the loader preprocesses raw images on the fly.
- For the analyses: the reader-vote tables (`IDs_reads.csv`, `AVIDIDs_reads.csv`), `masks/` (cerebellar
  reference region and CenTauR region masks) and `atlases/` (Desikan-Killiany atlas on the MNI template).

Splits are made per participant (all scans of one person on the same side), stratified by cohort and visual read,
with a leakage check saved in each run folder (`splits/`).

## Running the visual-read experiment

The whole experiment is one Snakemake workflow ([workflow/Snakefile](workflow/Snakefile), settings in
[workflow/config.yaml](workflow/config.yaml)):

5-fold cross-validation → final model (trained for the CV's median best epoch) → zero-shot evaluation on each
external set → occlusion maps of every scan → voxelwise statistics → all analyses and figures.

```bash
# on Berzelius, from the repository root, inside tmux (Snakemake submits the jobs and waits)
module load Miniforge3/25.3.1-0 && mamba activate snakemake
snakemake --profile workflow/profiles/berzelius -n        # dry run: lists what would run
snakemake --profile workflow/profiles/berzelius           # run it
```

Two set-ups:

| | Command | Training | External sets | Run folder |
| --- | --- | --- | --- | --- |
| One cohort held out (default, OHBM abstract) | as above (`exclude: OASIS`) | all cohorts but OASIS-3 | OASIS-3, AVID | `<data_type>-attention-noOASIS-final` |
| Regular split | add `--config exclude=""` | all cohorts | AVID | `<data_type>-attention-main-final` |

After a failure, run the same command again: only what is missing reruns. The commands of every step are in
`workflow/rules/` and its logs in `<proj>/results/workflow_logs/`.

### Analyses on an existing model

To (re)make the analyses for a trained model without retraining, run from the repository root:

```bash
bash sbatch_scripts/run_visual-read-analysis.sh <run folder>     # performance, confidence, discordant cases,
                                                                 # subgroups, regressions, asymmetry, Figure 1, ...
sbatch sbatch_scripts/run_discordant-followup.sh <run folder>    # reader votes, occlusion summaries, discordant tables
sbatch sbatch_scripts/submit_case-viewers.sh <run folder>        # interactive viewers of the discordant scans
```

The test set and each external set are analysed separately, never pooled. Figures go to `<run>/figures/`
(test set) and `<run>/validation/figures_<set>/` (external sets). The analysis drivers list failed steps at the end
instead of stopping.

## The regional SUVR model

The first version predicts the four regional SUVRs from native-space images (`tau_raw`), trained with an MSE loss:

```bash
sbatch sbatch_scripts/submit_mse-cv5.sh            # 5-fold cross-validation
sbatch sbatch_scripts/submit_mse-final-47.sh       # final model (47 epochs) + held-out test figures
sbatch sbatch_scripts/submit_val_AVID_unseen.sh    # zero-shot evaluation on AVID + figures
```

Figures: [analysis/suvr_model/](analysis/suvr_model/) (true vs predicted, Bland-Altman, error by subgroup).

Planned next: the same model for [18F]MK-6240 scans (towards one model for both tracers), a comparison with
existing MRI-free quantification methods, and one attention map per region (attention pooling, as in the
visual-read model, but with a map for each target).

Both models come from the same code: `--targets visual_read` gives the classifier (cross-entropy loss), regional
targets give the regressor (SmoothL1 / MSE), and both together would give one model for both.

## Tests

Needs `pytest` (`pip install pytest`; not in the conda environment file).

```bash
pytest -m "not slow"   # rules that must always hold (splits, losses, the 0.5 decision rule, data loading): ~5 s
pytest                 # also the whole workflow on fake data, compared with saved results: ~12 min
```

The slow test runs the Snakemake experiment, the analysis drivers, the viewers and the SUVR model on a small fake
dataset, and checks that every result table matches [tests/golden/](tests/golden/). See
[tests/README.md](tests/README.md), also for what to do when a test fails.

## Reproducing a result

- Each run folder starts with `RUN_INFO.txt` (data, targets, split) and keeps its train/test lists in `splits/`.
- Code versions used for a submission are tagged in git, e.g. `ohbm2027-abstract`.
- [analysis/ohbm2027/README.md](analysis/ohbm2027/README.md) lists, for every number and figure in the OHBM
  abstract, the script and the output file it comes from.
