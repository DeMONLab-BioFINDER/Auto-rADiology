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

The Snakemake workflow runs in a small environment of its own, which submits the jobs (they then use `ai-pet`):

```bash
mamba create -n snakemake -c conda-forge -c bioconda snakemake snakemake-executor-plugin-slurm
```

Python 3.10, PyTorch, MONAI, pandas, scikit-learn, statsmodels, SciPy, nibabel, nilearn, matplotlib / seaborn.

## Folders

The code expects a project folder with the data and results next to the repository, never inside it:

```text
<proj>/
├── Auto-rADiology/   this repository
├── data/             images and tables (see Data)
└── results/          written by the code (outside the repository on purpose)
    ├── visual_read/
    │   ├── thesis_models/              the models in the thesis, each with its CV
    │   ├── snakemake/                  runs made by the workflow (+ workflow_logs/)
    │   └── experiments/<data_type>/    every other run: <tag>_<date>_<time>
    ├── suvr/thesis_models/, suvr/experiments/
    ├── checks/                         dataset and image checks
    ├── comparisons/                    comparisons between runs
    └── fda_regions/                    FDA reading regions (plot_fda_regions.py)
```

`run.py` names a run `<visual_read|suvr>/experiments/<data_type>/<tag>_<date>_<time>` (tag = `--model_name_extra`),
or `--run_name` if given. Each run's full settings are in its `RUN_INFO.txt`. Runs made before 22 Dec 2026 had long
names; `results/RUN_NAMES.csv` lists old name → new place (`scripts/reorganize_results.py`).

| In this repository | What |
| --- | --- |
| [run.py](run.py) | Train a model: train/test split, k-fold cross-validation (`--run_kfold_cv`), hyperparameter tuning (`--tune`, not used so far) |
| [run_val.py](run_val.py) | Evaluate a trained model on an external set, as it is (zero-shot) |
| [run_vis.py](run_vis.py) | Occlusion maps: which parts of a scan drive the model's output |
| [src/](src/) | The pipeline: arguments (`params.py`), data loading (`data.py`), splits with leakage checks (`splits.py`), model (`models.py`), training (`train.py`), cross-validation (`cv.py`), checkpoints, occlusion (`vis.py`) |
| [workflow/](workflow/) | Snakemake: the whole visual-read experiment, from training to figures |
| [sbatch_scripts/](sbatch_scripts/) | SLURM jobs on Berzelius, by model and purpose: `visual_read/{train,analysis,occlusion,voxelwise}`, `suvr/train` ([sbatch_scripts/README.md](sbatch_scripts/README.md)) |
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

| | Command | Training | External sets | Run folder (in `results/visual_read/snakemake/`) |
| --- | --- | --- | --- | --- |
| One cohort held out (default, OHBM abstract) | as above (`exclude: OASIS`) | all cohorts but OASIS-3 | OASIS-3, AVID | `<data_type>-attention-noOASIS-final` |
| Regular split | add `--config exclude=""` | all cohorts | AVID | `<data_type>-attention-main-final` |

Once, before the first run:

```bash
mkdir -p ../logs                                # SLURM logs of every job go to <proj>/logs
python analysis/dataset/plot_fda_regions.py     # FDA reading regions + atlases, used by the occlusion step
```

After a failure, run the same command again: only what is missing reruns. On Berzelius, Snakemake decides by file dates
only (`rerun-triggers: mtime` in the profile): editing a rule's text never reruns finished steps. To rerun a step on
purpose after changing it, add `--forcerun <rule>`. The commands of every step are in
`workflow/rules/` and its logs in `<proj>/results/visual_read/snakemake/workflow_logs/`.

The scripts in [sbatch_scripts/visual_read/train/](sbatch_scripts/visual_read/train/) run single steps (CV, final
model, AVID evaluation) by hand. They are for one-off variants (other inputs, pooling, augmentation); their defaults
differ from the workflow's, so use the workflow for the main models.

### Analyses on an existing model

To (re)make the analyses for a trained model without retraining, run from the repository root
(Snakemake does this for you at the end of a run):

```bash
bash sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh <run folder>     # performance, confidence, discordant cases,
                                                                 # subgroups, regressions, asymmetry, Figure 1, ...
sbatch sbatch_scripts/visual_read/analysis/run_discordant-followup.sh <run folder>    # reader votes, occlusion summaries, discordant tables
sbatch sbatch_scripts/visual_read/analysis/submit_case-viewers.sh <run folder>        # interactive viewers of the discordant scans
```

For a run with a cohort held out, give the same settings Snakemake used, or the dataset description will include
the held-out cohort and the follow-up will only look at AVID:

```bash
DEMO=../data/demo_noOASIS.csv EXTS="OASIS_unseen AVID_unseen" bash sbatch_scripts/visual_read/analysis/run_visual-read-analysis.sh <run folder>
EXT=OASIS_unseen sbatch sbatch_scripts/visual_read/analysis/run_discordant-followup.sh <run folder>   # once per external set
```

The test set and each external set are analysed separately, never pooled. The analysis drivers list failed steps at
the end instead of stopping.

### What's in a run folder

```
<run>/
  RUN_INFO.txt, splits/, final_model/, evaluation/   training and held-out test predictions (run.py)
  validation/External_validation_<set>_*.csv         external-set predictions (run_val.py)
  validation/visualization/occlusion_all_*/          per-scan occlusion maps (stay on Berzelius)
  analysis/
    test/<topic>/       held-out test set; <topic> = the analysis/ folder of the script (performance, confidence,
                        discordant, occlusion, voxelwise, dataset, viewers, ohbm2027)
    avid/<topic>/       each external set by its short name (avid, oasis); outputs that put test and that set
    oasis/<topic>/      side by side go here too
    oof/discordant/     out-of-fold reader-vote analysis
    case_review.html, split_review.html
```

Runs made before 16 Dec 2026 used `figures/` and `validation/figures_<set>/` instead; move them once with
`python scripts/migrate_run_layout.py <run>` (dry run; add `--apply` to move).

## The regional SUVR model

The first version predicts the four regional SUVRs from native-space images (`tau_raw`),
trained with an MSE loss. Its run folders are named `..._mse-cv5_...` and `..._mse-final-<epochs>_...`:

```bash
sbatch sbatch_scripts/suvr/train/submit_suvr-cv5.sh                    # 5-fold cross-validation
sbatch sbatch_scripts/suvr/train/submit_suvr-final.sh [epochs]          # final model (default 47 epochs) + held-out test figures
sbatch sbatch_scripts/suvr/train/submit_suvr-val-AVID.sh <run folder>   # zero-shot evaluation on AVID + figures
```

Figures: [analysis/suvr_model/](analysis/suvr_model/) (true vs predicted, Bland-Altman, error by subgroup).

Planned next: the same model for [18F]MK-6240 scans (towards one model for both tracers), a comparison with
existing MRI-free quantification methods, and one attention map per region (attention pooling, as in the
visual-read model, but with a map for each target).

Both models come from the same code: `--targets visual_read` gives the classifier (cross-entropy loss), regional
targets give the regressor (SmoothL1 / MSE), and both together would give one model for both.

## Tests

Needs `pytest` (in the conda environment file; otherwise `pip install pytest`).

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
